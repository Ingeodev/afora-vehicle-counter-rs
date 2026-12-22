use std::string::String;
use ort::execution_providers::{CPUExecutionProvider, ExecutionProviderDispatch};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use crate::core::afora_error::AforaError;
use crate::features::detector::application::helpers::{bytes_to_f32, f32_slice_to_bytes};
use crate::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig, RuntimeOptions};
use crate::features::detector::ports::tensor_base::{TensorDType, TensorLayout, TensorSpec};
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::features::detector::ports::tensor_output::TensorOutput;

pub struct OnnxRuntime {
    session: Session,
    /// Entrada de la imagen: la de rango 4 (NCHW).
    image_name: String,
    input_names: Vec<String>,
    output_names: Vec<String>,
    input_spec: TensorSpec,
    output_spec: TensorSpec,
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
        let output_names = session.outputs.iter().map(|o| o.name.clone()).collect();

        Ok(Self {
            session,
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
        let given = std::iter::once((self.image_name.as_str(), image)).chain(extra.iter().map(|(n, t)| (*n, t)));
        let mut values = Vec::with_capacity(1 + extra.len());
        for (name, input) in given {
            let tensor = Tensor::from_array((input.spec.shape.clone(), bytes_to_f32(&input.data)))
                .map_err(|e| AforaError::InferenceError(format!("entrada '{name}': {e}")))?;
            values.push((name, tensor));
        }
        let mut given_names: Vec<&str> = values.iter().map(|(n, _)| *n).collect();
        let mut expected: Vec<&str> = self.input_names.iter().map(String::as_str).collect();
        given_names.sort_unstable();
        expected.sort_unstable();
        if given_names != expected {
            return Err(AforaError::InferenceError(format!(
                "el modelo pide las entradas {expected:?} y la familia compilada entrega {given_names:?}"
            )));
        }

        let outputs = self
            .session
            .run(values)
            .map_err(|e| AforaError::InferenceError(e.to_string()))?;

        let mut tensors = Vec::with_capacity(self.output_names.len());
        for name in &self.output_names {
            let value = outputs.get(name.as_str()).ok_or_else(|| {
                AforaError::InferenceError(format!("el modelo no devolvió la salida '{name}'"))
            })?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| AforaError::InferenceError(format!("salida '{name}': {e}")))?;
            tensors.push((
                name.clone(),
                f32_slice_to_bytes(data),
                TensorSpec::new(shape.to_vec(), TensorDType::F32, TensorLayout::Nchw),
            ));
        }
        Ok(TensorOutput::new(tensors))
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