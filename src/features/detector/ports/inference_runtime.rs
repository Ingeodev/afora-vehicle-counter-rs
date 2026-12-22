use std::path::PathBuf;
use crate::core::afora_error::AforaError;
use crate::features::detector::ports::tensor_base::TensorSpec;
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::features::detector::ports::tensor_output::TensorOutput;

/// Abstrae el backend de ejecución (ONNX Runtime, RKNN, TensorRT...).
/// Responsabilidad única: cargar el modelo serializado y ejecutar tensores.
/// NO sabe qué arquitectura de modelo es, ni interpreta la salida semánticamente.
pub trait InferenceRuntime: Send + Sync {
    /// Ejecuta inferencia sobre un tensor ya preprocesado por el ModelPipeline.
    fn run(&mut self, input: &TensorInput) -> Result<TensorOutput, AforaError>;

    /// Spec real de entrada tal como quedó fijado al cargar el modelo.
    fn input_spec(&self) -> &TensorSpec;

    /// Spec real de salida tal como quedó fijado al cargar el modelo.
    fn output_spec(&self) -> &TensorSpec;

    fn runtime_name(&self) -> &'static str;

    /// Warmup opcional — corre N inferencias dummy para estabilizar latencia.
    /// Default no-op; cada runtime puede hacer override si lo necesita
    /// (relevante en RKNN/TensorRT donde el primer forward suele ser más lento).
    fn warmup(&mut self, iterations: u32) -> Result<(), AforaError> {
        let dummy = TensorInput::zeros(self.input_spec());
        for _ in 0..iterations {
            self.run(&dummy)?;
        }
        Ok(())
    }
}

pub struct InferenceRuntimeConfig {
    pub model_path: PathBuf,
    pub options: RuntimeOptions,
}

/// Opciones por backend, siempre presentes sin importar la feature compilada:
/// cada runtime lee su sección e ignora las demás.
#[derive(Debug, Clone, Default)]
pub struct RuntimeOptions {
    pub cpu: CpuOptions,
    /// `Some` para ejecutar en CUDA; `None` para CPU.
    pub cuda: Option<CudaOptions>,
}

#[derive(Debug, Clone)]
pub struct CpuOptions {
    /// Hilos intra-op de ONNX Runtime; también aplica a las operaciones que CUDA deja en CPU.
    pub num_threads: usize,
}

impl Default for CpuOptions {
    fn default() -> Self {
        Self { num_threads: 4 }
    }
}

#[derive(Debug, Clone)]
pub struct CudaOptions {
    pub device_id: i32,
    /// Si CUDA no carga: `false` (por defecto) falla al cargar; `true` sigue en CPU.
    pub allow_cpu_fallback: bool,
}
 