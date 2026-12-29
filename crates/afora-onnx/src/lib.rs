//! Backend ONNX Runtime de afora: CPU y, con la feature `cuda`, CUDA y TensorRT.

mod onnx_runtime;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::ports::backend::{Backend, BackendInfo, RuntimeEngine};
use afora_core::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig};

pub use onnx_runtime::OnnxRuntime;

/// Usa el preprocesador CPU del núcleo; el runtime registra CUDA y TensorRT si se piden.
pub struct OnnxBackend {
    info: BackendInfo,
}

impl Default for OnnxBackend {
    fn default() -> Self {
        let cuda = cfg!(feature = "cuda");
        Self {
            info: BackendInfo {
                name: if cuda { "cuda" } else { "onnx" },
                engine: RuntimeEngine::Onnx,
                cuda,
                tensorrt: cuda,
                nvdec: cuda,
                resize_filter: true,
                gpu_preprocess: false,
            },
        }
    }
}

impl Backend for OnnxBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn load_runtime(&self, config: InferenceRuntimeConfig) -> Result<Box<dyn InferenceRuntime>, AforaError> {
        Ok(Box::new(OnnxRuntime::load(config)?))
    }
}
