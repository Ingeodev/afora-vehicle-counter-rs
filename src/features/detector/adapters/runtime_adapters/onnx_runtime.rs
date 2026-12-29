use std::collections::HashMap;
use std::string::String;
use ort::execution_providers::{CPUExecutionProvider, ExecutionProviderDispatch};
use ort::io_binding::IoBinding;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::value::{Tensor, TensorRef, ValueType};
use crate::core::afora_error::AforaError;
use crate::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig, RuntimeOptions};
use crate::features::detector::ports::tensor_base::{TensorDType, TensorData, TensorLayout, TensorSpec};
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::features::detector::ports::tensor_output::TensorOutput;
use crate::shared::utilities::f32_pool;
use crate::stacktrace;

pub struct OnnxRuntime {
    session: Session,
    /// Entrada de la imagen: la de rango 4 (NCHW).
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
/// shortcut: el preprocesado aún escribe en su propio Vec y aquí se copia (~7 ms por
/// lote); que escriba directo en el búfer fijado exige que el runtime se lo preste.
struct PinnedIo {
    binding: IoBinding,
    /// Por nombre de entrada; se rehace si cambia la forma (el último lote, más corto).
    inputs: HashMap<String, Tensor<f32>>,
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
        Ok(Self { binding, inputs: HashMap::new(), output_info, outputs_for_batch: None, allocator })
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

    /// Copia la entrada a su búfer fijado y la enlaza.
    fn bind(&mut self, name: &str, shape: &[i64], data: &[f32]) -> ort::Result<()> {
        if self.inputs.get(name).is_none_or(|t| &t.shape()[..] != shape) {
            self.inputs.insert(name.to_string(), Tensor::<f32>::new(&self.allocator, shape.to_vec())?);
        }
        let tensor = self.inputs.get_mut(name).expect("recién insertado");
        tensor.extract_tensor_mut().1.copy_from_slice(data);
        self.binding.bind_input(name, tensor)
    }
}

impl OnnxRuntime {
    /// Carga el modelo ONNX y captura el spec real de entrada/salida directamente
    /// del grafo (no asumido), para que `Detector::new` pueda validar shapes
    /// contra lo que el `ModelPipeline` espera.
    pub fn load(config: InferenceRuntimeConfig) -> Result<Self, AforaError> {

        let session = Session::builder()
            .map_err(|e| AforaError::RuntimeLoadError(e.to_string()))?
            .with_execution_providers(Self::execution_providers(&config.options)?)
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
            .ok_or_else(|| AforaError::RuntimeLoadError("el modelo no declara una entrada de imagen [N, C, H, W]".into()))?;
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
    fn execution_providers(options: &RuntimeOptions) -> Result<Vec<ExecutionProviderDispatch>, AforaError> {
        let mut providers = Vec::with_capacity(2);

        if let Some(cuda) = &options.cuda {
            #[cfg(feature = "cuda")]
            {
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

    /// Convierte el tipo de valor reportado por `ort` a nuestro `TensorSpec` de dominio.
    /// Asume tensores simples f32 en layout NCHW — que es lo que exportan por defecto
    /// tanto PaddleDetection (PP-YOLOE+) como Ultralytics (YOLO11) a ONNX.
    fn tensor_spec_from_ort_type(value_type: &ValueType) -> Result<TensorSpec, AforaError> {
        match value_type {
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
        let views: Vec<_> = given.iter().map(|(_, input)| input.data.as_f32()).collect();
        let input_err = |name: &str, e: ort::Error| AforaError::InferenceError(format!("entrada '{name}': {e}"));

        if let Some(pinned) = &mut self.pinned {
            stacktrace!("ort_bind_inputs", "runtime_inference", {
                for ((name, input), data) in given.iter().zip(&views) {
                    pinned.bind(name, &input.spec.shape, data).map_err(|e| input_err(name, e))?;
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

        // Vistas f32 sobre los datos del preprocesado: ORT los lee sin copiarlos antes.
        let mut values = Vec::with_capacity(given.len());
        for ((name, input), data) in given.iter().zip(&views) {
            let tensor = TensorRef::from_array_view((input.spec.shape.clone(), &data[..]))
                .map_err(|e| input_err(name, e))?;
            values.push((*name, tensor));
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
