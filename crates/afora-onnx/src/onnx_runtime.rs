use std::collections::HashMap;
use std::string::String;
use ort::execution_providers::{CPUExecutionProvider, ExecutionProviderDispatch};
use ort::io_binding::IoBinding;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::tensor::{PrimitiveTensorElementType, TensorElementType};
use ort::value::{Tensor, TensorRef, TensorRefMut, ValueType};
use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig, RuntimeOptions};
use afora_core::features::detector::ports::tensor_base::{TensorDType, TensorData, TensorLayout, TensorSpec};
use afora_core::features::detector::ports::tensor_input::TensorInput;
use afora_core::features::detector::ports::tensor_output::TensorOutput;
use afora_core::shared::utilities::f32_pool;
use afora_core::stacktrace;

pub struct OnnxRuntime {
    session: Session,
    /// Entrada de la imagen: la de rango 4 (NCHW en f32, NHWC en u8).
    image_name: String,
    input_names: Vec<String>,
    output_names: Vec<String>,
    input_spec: TensorSpec,
    output_spec: TensorSpec,
    /// Solo con CUDA: entradas y salidas en memoria fijada.
    pinned: Option<PinnedIo>,
}

/// Entradas y salidas en memoria fijada (pinned) para CUDA. La copia a la GPU va por DMA
/// en vez de pasar por un búfer intermedio, y las entradas se reservan una sola vez.
/// Medido en una RTX 3090 con lote 16: la copia desde memoria normal costaba ~30 ms.
///
/// shortcut: el preprocesado aún escribe en su propio Vec y aquí se copia (~7 ms por lote
/// en f32, ~2 ms en u8); que escriba directo en el búfer fijado exige que el runtime se lo
/// preste.
struct PinnedIo {
    binding: IoBinding,
    /// Por nombre de entrada; se rehace si cambia la forma (el último lote, más corto).
    inputs_f32: HashMap<String, Tensor<f32>>,
    inputs_u8: HashMap<String, Tensor<u8>>,
    output_info: MemoryInfo,
    /// Lote para el que las salidas están enlazadas a búferes propios. Sin ellos ORT
    /// reserva y libera ~44 MB de memoria fijada en cada lote (~25 ms en una RTX 3090).
    outputs_for_batch: Option<i64>,
    /// Va al final: los tensores que reservó se sueltan antes que él.
    allocator: Allocator,
}

// SAFETY: ORT no ata el binding, el allocator ni los valores al hilo que los creó; solo
// se usan desde `OnnxRuntime::run(&mut self)`, así que nunca hay dos accesos a la vez.
unsafe impl Send for PinnedIo {}
unsafe impl Sync for PinnedIo {}

impl PinnedIo {
    fn new(session: &Session, output_names: &[String], device_id: i32) -> ort::Result<Self> {
        let pinned = |kind| MemoryInfo::new(AllocationDevice::CUDA_PINNED, device_id, AllocatorType::Device, kind);
        let allocator = Allocator::new(session, pinned(MemoryType::CPUInput)?)?;
        let mut binding = session.create_binding()?;
        let output_info = pinned(MemoryType::CPUOutput)?;
        for name in output_names {
            binding.bind_output_to_device(name.as_str(), &output_info)?;
        }
        Ok(Self {
            binding,
            inputs_f32: HashMap::new(),
            inputs_u8: HashMap::new(),
            output_info,
            outputs_for_batch: None,
            allocator,
        })
    }

    /// Antes de correr un lote: si las salidas no están hechas para este tamaño de lote,
    /// deja que ORT las reserve esta vez (la forma de salida aún no se conoce).
    fn prepare_outputs(&mut self, batch: i64, names: &[String]) -> ort::Result<()> {
        if self.outputs_for_batch != Some(batch) {
            self.outputs_for_batch = None;
            for name in names {
                self.binding.bind_output_to_device(name.as_str(), &self.output_info)?;
            }
        }
        Ok(())
    }

    /// Tras el primer lote de un tamaño, enlaza búferes propios con las formas observadas.
    fn keep_outputs(&mut self, batch: i64, output: &TensorOutput) -> ort::Result<()> {
        if self.outputs_for_batch == Some(batch) {
            return Ok(());
        }
        for (name, _, spec) in &output.tensors {
            let tensor = Tensor::<f32>::new(&self.allocator, spec.shape.clone())?;
            self.binding.bind_output(name.as_str(), tensor)?;
        }
        self.outputs_for_batch = Some(batch);
        Ok(())
    }

    /// Copia la entrada a su búfer fijado y la enlaza; si ya está en la GPU, la enlaza sin copiar.
    fn bind(&mut self, name: &str, input: &TensorInput) -> ort::Result<()> {
        let shape = &input.spec.shape;
        if let TensorData::Device(buffer) = &input.data {
            let info = MemoryInfo::new(AllocationDevice::CUDA, buffer.device_id(), AllocatorType::Device, MemoryType::Default)?;
            // SAFETY: el búfer es f32 de la forma del spec (lo arma el preprocesador CUDA) y
            // vive en `input` hasta después de `run_binding`; el binding guarda su propia
            // referencia al valor, que se reemplaza al enlazar el lote siguiente.
            let tensor = unsafe {
                TensorRefMut::<f32>::from_raw(info, buffer.device_ptr() as *mut _, ort::tensor::Shape::new(shape.iter().copied()))
            }?;
            return self.binding.bind_input(name, &tensor);
        }
        match input.spec.dtype {
            TensorDType::U8 => bind_pinned(&self.allocator, &mut self.binding, &mut self.inputs_u8, name, shape, &input.data.as_bytes()),
            _ => bind_pinned(&self.allocator, &mut self.binding, &mut self.inputs_f32, name, shape, &input.data.as_f32()),
        }
    }
}

fn bind_pinned<T: PrimitiveTensorElementType + Copy + std::fmt::Debug>(
    allocator: &Allocator,
    binding: &mut IoBinding,
    inputs: &mut HashMap<String, Tensor<T>>,
    name: &str,
    shape: &[i64],
    data: &[T],
) -> ort::Result<()> {
    if inputs.get(name).is_none_or(|t| &t.shape()[..] != shape) {
        inputs.insert(name.to_string(), Tensor::<T>::new(allocator, shape.to_vec())?);
    }
    let tensor = inputs.get_mut(name).expect("recién insertado");
    tensor.extract_tensor_mut().1.copy_from_slice(data);
    binding.bind_input(name, tensor)
}

impl OnnxRuntime {
    /// Carga el modelo ONNX y captura el spec real de entrada/salida directamente
    /// del grafo (no asumido), para que `Detector::new` pueda validar shapes
    /// contra lo que el `ModelPipeline` espera.
    pub fn load(config: InferenceRuntimeConfig) -> Result<Self, AforaError> {

        let session = Session::builder()
            .map_err(|e| AforaError::RuntimeLoadError(e.to_string()))?
            .with_execution_providers(Self::execution_providers(&config)?)
            .map_err(|e| AforaError::RuntimeLoadError(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| AforaError::RuntimeLoadError(e.to_string()))?
            .with_intra_threads(config.options.cpu.num_threads)
            .map_err(|e| AforaError::RuntimeLoadError(e.to_string()))?
            .commit_from_file(&config.model_path)
            .map_err(|e| AforaError::RuntimeLoadError(format!(
                "{}: {e}", config.model_path.display()
            )))?;

        let input_meta = session
            .inputs
            .iter()
            .find(|i| matches!(&i.input_type, ValueType::Tensor { shape, .. } if shape.len() == 4))
            .ok_or_else(|| AforaError::RuntimeLoadError("el modelo no declara una entrada de imagen de rango 4".into()))?;
        let output_meta = session
            .outputs
            .first()
            .ok_or_else(|| AforaError::RuntimeLoadError("el modelo no declara outputs".into()))?;

        let input_spec = Self::tensor_spec_from_ort_type(&input_meta.input_type)?;
        let output_spec = Self::tensor_spec_from_ort_type(&output_meta.output_type)?;
        let image_name = input_meta.name.clone();
        let input_names = session.inputs.iter().map(|i| i.name.clone()).collect();
        let output_names: Vec<String> = session.outputs.iter().map(|o| o.name.clone()).collect();

        let pinned = match &config.options.cuda {
            Some(cuda) => Some(
                PinnedIo::new(&session, &output_names, cuda.device_id)
                    .map_err(|e| AforaError::RuntimeLoadError(format!("memoria fijada CUDA: {e}")))?,
            ),
            None => None,
        };

        Ok(Self {
            session,
            pinned,
            image_name,
            input_names,
            output_names,
            input_spec,
            output_spec,
        })
    }

    /// Proveedores en orden de prioridad. Si se pide CUDA, va primero y, salvo que la
    /// configuración permita el respaldo, falla al cargar si no está disponible en vez de
    /// pasar a CPU sin avisar.
    fn execution_providers(config: &InferenceRuntimeConfig) -> Result<Vec<ExecutionProviderDispatch>, AforaError> {
        let options: &RuntimeOptions = &config.options;
        let mut providers = Vec::with_capacity(3);

        if let Some(cuda) = &options.cuda {
            #[cfg(feature = "cuda")]
            {
                if let Some(trt) = &cuda.tensorrt {
                    let provider = Self::tensorrt_provider(config, cuda.device_id, trt)?;
                    providers.push(if cuda.allow_cpu_fallback { provider } else { provider.error_on_failure() });
                }
                let provider = ort::execution_providers::CUDAExecutionProvider::default()
                    .with_device_id(cuda.device_id)
                    .build();
                providers.push(if cuda.allow_cpu_fallback { provider } else { provider.error_on_failure() });
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cuda;
                return Err(AforaError::RuntimeNotCompiled("cuda"));
            }
        }

        providers.push(CPUExecutionProvider::default().build());
        Ok(providers)
    }

    /// TensorRT con un perfil de formas de lote 1 a `max_batch`: sin él, ORT recompila el motor
    /// (minutos) cada vez que aparece un lote de otro tamaño, como el último del video.
    #[cfg(feature = "cuda")]
    fn tensorrt_provider(
        config: &InferenceRuntimeConfig,
        device_id: i32,
        trt: &afora_core::features::detector::ports::inference_runtime::TensorRtOptions,
    ) -> Result<ExecutionProviderDispatch, AforaError> {
        let load_err = |e: ort::Error| AforaError::RuntimeLoadError(format!("TensorRT: {e}"));
        // Sesión solo para leer las entradas del modelo, sin optimizar.
        let probe = Session::builder()
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Disable))
            .and_then(|b| b.commit_from_file(&config.model_path))
            .map_err(load_err)?;
        let mut shapes = Vec::new();
        for input in &probe.inputs {
            let ValueType::Tensor { shape, .. } = &input.input_type else { continue };
            if shape.iter().skip(1).any(|&d| d < 0) {
                return Err(AforaError::RuntimeLoadError(format!(
                    "TensorRT: la entrada '{}' tiene dimensiones dinámicas además del lote ({shape:?})",
                    input.name
                )));
            }
            let rest: String = shape.iter().skip(1).map(|d| format!("x{d}")).collect();
            shapes.push((input.name.clone(), rest));
        }
        let profile = |batch: u32| {
            shapes.iter().map(|(name, rest)| format!("{name}:{batch}{rest}")).collect::<Vec<_>>().join(",")
        };
        std::fs::create_dir_all(&trt.cache_dir).map_err(|e| {
            AforaError::RuntimeLoadError(format!("TensorRT: no se pudo crear {}: {e}", trt.cache_dir.display()))
        })?;
        let cache = trt.cache_dir.display().to_string();
        Ok(ort::execution_providers::TensorRTExecutionProvider::default()
            .with_device_id(device_id)
            .with_fp16(trt.fp16)
            .with_engine_cache(true)
            .with_engine_cache_path(&cache)
            .with_timing_cache(true)
            .with_timing_cache_path(&cache)
            .with_profile_min_shapes(profile(1))
            .with_profile_opt_shapes(profile(trt.max_batch))
            .with_profile_max_shapes(profile(trt.max_batch))
            .build())
    }

    /// Convierte el tipo de valor reportado por `ort` a nuestro `TensorSpec` de dominio.
    /// f32 en NCHW es lo que exportan PaddleDetection (PP-YOLOE+) y Ultralytics (YOLO11);
    /// u8 en NHWC es la imagen sin normalizar de los modelos de `scripts/models/u8_input.py`.
    fn tensor_spec_from_ort_type(value_type: &ValueType) -> Result<TensorSpec, AforaError> {
        match value_type {
            ValueType::Tensor { ty: TensorElementType::Uint8, shape, .. } => Ok(TensorSpec::new(
                shape.to_vec(),
                TensorDType::U8,
                TensorLayout::Nhwc,
            )),
            ValueType::Tensor { shape, .. } => Ok(TensorSpec::new(
                shape.to_vec(),
                TensorDType::F32,
                TensorLayout::Nchw,
            )),
            _ => Err(AforaError::RuntimeLoadError(
                "solo se soportan modelos con entradas/salidas de tipo tensor simple".into(),
            )),
        }
    }
}




impl InferenceRuntime for OnnxRuntime {
    fn run(&mut self, image: &TensorInput, extra: &[(&'static str, TensorInput)]) -> Result<TensorOutput, AforaError> {
        let given: Vec<(&str, &TensorInput)> =
            std::iter::once((self.image_name.as_str(), image)).chain(extra.iter().map(|(n, t)| (*n, t))).collect();
        let mut given_names: Vec<&str> = given.iter().map(|(n, _)| *n).collect();
        let mut expected: Vec<&str> = self.input_names.iter().map(String::as_str).collect();
        given_names.sort_unstable();
        expected.sort_unstable();
        if given_names != expected {
            return Err(AforaError::InferenceError(format!(
                "el modelo pide las entradas {expected:?} y la familia compilada entrega {given_names:?}"
            )));
        }
        let input_err = |name: &str, e: ort::Error| AforaError::InferenceError(format!("entrada '{name}': {e}"));

        if let Some(pinned) = &mut self.pinned {
            stacktrace!("ort_bind_inputs", "runtime_inference", {
                for (name, input) in &given {
                    pinned.bind(name, input).map_err(|e| input_err(name, e))?;
                }
                Ok::<_, AforaError>(())
            })?;
            let batch = image.spec.shape[0];
            let run_err = |e: ort::Error| AforaError::InferenceError(e.to_string());
            pinned.prepare_outputs(batch, &self.output_names).map_err(run_err)?;
            let output = {
                let outputs = stacktrace!("ort_run", "runtime_inference",
                    self.session.run_binding(&pinned.binding).map_err(run_err))?;
                stacktrace!("ort_collect_outputs", "runtime_inference", collect_outputs(&self.output_names, &outputs))?
            };
            pinned.keep_outputs(batch, &output).map_err(run_err)?;
            return Ok(output);
        }

        // Vistas sobre los datos del preprocesado: ORT los lee sin copiarlos antes.
        // as_f32 solo para las entradas f32: en las u8 convertiría 20 MB para nada.
        let f32_views: Vec<_> = given
            .iter()
            .map(|(_, input)| (input.spec.dtype != TensorDType::U8).then(|| input.data.as_f32()))
            .collect();
        let mut values: Vec<(&str, ort::value::ValueRef<'_, ort::value::DynValueTypeMarker>)> = Vec::with_capacity(given.len());
        for ((name, input), f32_data) in given.iter().zip(&f32_views) {
            let shape = input.spec.shape.clone();
            let value = match (input.spec.dtype, &input.data) {
                (TensorDType::U8, TensorData::Bytes(bytes)) => {
                    TensorRef::from_array_view((shape, &bytes[..])).map(|t| t.into_dyn())
                }
                _ => {
                    let data = f32_data.as_deref().unwrap_or_default();
                    TensorRef::from_array_view((shape, data)).map(|t| t.into_dyn())
                }
            }
            .map_err(|e| input_err(name, e))?;
            values.push((*name, value));
        }
        let outputs = self
            .session
            .run(values)
            .map_err(|e| AforaError::InferenceError(e.to_string()))?;
        collect_outputs(&self.output_names, &outputs)
    }


    fn input_spec(&self) -> &TensorSpec {
        &self.input_spec
    }

    fn output_spec(&self) -> &TensorSpec {
        &self.output_spec
    }

    fn runtime_name(&self) -> &'static str {
        "onnx"
    }
}

/// Copia las salidas f32 del modelo, en el orden de `names`.
fn collect_outputs(names: &[String], outputs: &SessionOutputs<'_>) -> Result<TensorOutput, AforaError> {
    let mut tensors = Vec::with_capacity(names.len());
    for name in names {
        let value = outputs.get(name.as_str()).ok_or_else(|| {
            AforaError::InferenceError(format!("el modelo no devolvió la salida '{name}'"))
        })?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| AforaError::InferenceError(format!("salida '{name}': {e}")))?;
        tensors.push((
            name.clone(),
            TensorData::F32({
                let mut v = f32_pool::take(data.len());
                v.copy_from_slice(data);
                v
            }),
            TensorSpec::new(shape.to_vec(), TensorDType::F32, TensorLayout::Nchw),
        ));
    }
    Ok(TensorOutput::new(tensors))
}
