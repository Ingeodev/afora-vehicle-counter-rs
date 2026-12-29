use crate::core::afora_error::AforaError;
use crate::features::detector::adapters::preprocessor_adapters::cpu::CPUPreprocessor;
use crate::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig};
use crate::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};

/// Lo que aporta cada crate de backend (afora-onnx, afora-rknn...): carga el runtime,
/// crea el preprocesador y declara qué soporta, para que la validación rechace lo demás.
pub trait Backend: Send + Sync {
    fn info(&self) -> &BackendInfo;

    fn load_runtime(&self, config: InferenceRuntimeConfig) -> Result<Box<dyn InferenceRuntime>, AforaError>;

    /// Por defecto el preprocesador CPU, que es la referencia de todos los backends.
    fn preprocessor(&self, config: PreprocessorConfig) -> Box<dyn Preprocessor> {
        Box::new(<CPUPreprocessor as Preprocessor>::create(config))
    }
}

/// Motor de inferencia, para validar `detection.runtime.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeEngine {
    Onnx,
    Rknn,
}

/// Capacidades de un backend. Una opción de la configuración que el backend no soporta
/// es un error de validación, no algo que se ignora en silencio.
#[derive(Debug, Clone)]
pub struct BackendInfo {
    /// Nombre de la feature del binario (onnx, cuda, rk3588); va al profiling.
    pub name: &'static str,
    pub engine: RuntimeEngine,
    /// `detection.runtime.device: cuda`.
    pub cuda: bool,
    /// `detection.runtime.tensorrt`.
    pub tensorrt: bool,
    /// `input.nvdec`: decodificación con NVDEC si FFmpeg la tiene.
    pub nvdec: bool,
    /// `detection.resize_filter`: el preprocesador respeta el filtro pedido.
    pub resize_filter: bool,
}
