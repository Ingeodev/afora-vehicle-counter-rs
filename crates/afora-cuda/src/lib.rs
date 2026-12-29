//! Backend CUDA de afora: ONNX Runtime con CUDA y TensorRT (de `afora-onnx`) y, con
//! `detection.gpu_preprocess`, frames de NVDEC que se preprocesan en la GPU sin pasar por la CPU.

mod gpu;
mod preprocess;

use std::sync::{Arc, Mutex};

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::adapters::preprocessor_adapters::cpu::CPUPreprocessor;
use afora_core::features::detector::ports::backend::{Backend, BackendInfo};
use afora_core::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig};
use afora_core::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};
use afora_core::features::media_source::domain::device_frames::DeviceFrameMapper;
use afora_onnx::OnnxBackend;

pub use gpu::{GpuNv12, GpuTensor, NvdecMapper};
pub use preprocess::CudaPreprocessor;

/// shortcut: el preprocesado en GPU usa el dispositivo 0 (la validación exige device_id 0);
/// pasarle el device_id de la configuración cuando haya hosts con varias GPU.
const DEVICE: usize = 0;

pub struct CudaBackend {
    onnx: OnnxBackend,
    info: BackendInfo,
    /// Se crea al primer uso: validar una configuración no debe exigir una GPU.
    gpu: Mutex<Option<Arc<gpu::Gpu>>>,
}

impl Default for CudaBackend {
    fn default() -> Self {
        let onnx = OnnxBackend::default();
        let info = BackendInfo { gpu_preprocess: true, ..onnx.info().clone() };
        Self { onnx, info, gpu: Mutex::new(None) }
    }
}

impl CudaBackend {
    fn gpu(&self) -> Result<Arc<gpu::Gpu>, AforaError> {
        let mut slot = self.gpu.lock().unwrap_or_else(|p| p.into_inner());
        if slot.is_none() {
            *slot = Some(gpu::Gpu::new(DEVICE)?);
        }
        Ok(slot.as_ref().expect("recién creado").clone())
    }
}

impl Backend for CudaBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn load_runtime(&self, config: InferenceRuntimeConfig) -> Result<Box<dyn InferenceRuntime>, AforaError> {
        self.onnx.load_runtime(config)
    }

    fn preprocessor(&self, config: PreprocessorConfig) -> Result<Box<dyn Preprocessor>, AforaError> {
        if config.on_device {
            Ok(Box::new(CudaPreprocessor::new(self.gpu()?, config)?))
        } else {
            Ok(Box::new(CPUPreprocessor::create(config)))
        }
    }

    fn device_frames(&self) -> Result<Arc<dyn DeviceFrameMapper>, AforaError> {
        Ok(Arc::new(NvdecMapper { gpu: self.gpu()? }))
    }
}
