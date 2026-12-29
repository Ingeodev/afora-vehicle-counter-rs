use std::sync::Arc;
use crate::core::afora_error::AforaError;
use crate::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
use crate::features::detector::domain::preprocess_spec::{PreprocessSpec, ResizeFilter};
use crate::features::detector::ports::tensor_base::{TensorDType, TensorLayout, TensorSpec};
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::shared::domain::frame::Frame;

pub trait Preprocessor: Send + Sync {
    fn preprocess(&self, frame: Vec<Arc<Frame>>) -> Result<TensorInput, AforaError>;
    
    fn name() -> &'static str
    where
        Self: Sized;

    fn batch_size(&self) -> i64;
    
    
}

pub struct PreprocessorConfig {
    pub fallback: PreprocessFallbackPolicy,
    pub target_spec: Arc<TensorSpec>,
    /// Redimensionado y normalización de la familia del modelo.
    pub family: PreprocessSpec,
    /// Reemplaza el filtro de redimensionado de la familia (`detection.resize_filter`).
    pub filter: Option<ResizeFilter>,
    /// Los frames llegan en el dispositivo (`Frame::device`), no en `Frame::data`.
    pub on_device: bool,
}

impl PreprocessorConfig {
    pub fn new(fallback: PreprocessFallbackPolicy) -> Self {
        Self {
            fallback,
            target_spec: Arc::new(TensorSpec::new(
                vec![],
                TensorDType::F32,
                TensorLayout::Nchw,
            )),
            family: PreprocessSpec::YOLO,
            filter: None,
            on_device: false,
        }
    }
}