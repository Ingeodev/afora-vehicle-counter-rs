//! Backend RK3588 de afora: NPU con RKNPU2 y preprocesamiento con RGA.

mod rknn_preprocessor;
mod rknn_runtime;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::ports::backend::{Backend, BackendInfo, RuntimeEngine};
use afora_core::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig};
use afora_core::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};

pub use rknn_preprocessor::RknnPreprocessor;
pub use rknn_runtime::RknnRuntime;

pub struct RknnBackend {
    info: BackendInfo,
}

impl Default for RknnBackend {
    fn default() -> Self {
        Self {
            info: BackendInfo {
                name: "rk3588",
                engine: RuntimeEngine::Rknn,
                cuda: false,
                tensorrt: false,
                nvdec: false,
                // RGA redimensiona con su propio filtro.
                resize_filter: false,
                gpu_preprocess: false,
            },
        }
    }
}

impl Backend for RknnBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn load_runtime(&self, config: InferenceRuntimeConfig) -> Result<Box<dyn InferenceRuntime>, AforaError> {
        Ok(Box::new(RknnRuntime::load(config)?))
    }

    fn preprocessor(&self, config: PreprocessorConfig) -> Result<Box<dyn Preprocessor>, AforaError> {
        Ok(Box::new(RknnPreprocessor::create(config)))
    }
}
