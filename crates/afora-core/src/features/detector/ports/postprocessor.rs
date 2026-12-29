use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::Detection;
use crate::features::detector::ports::tensor_output::TensorOutput;

pub trait Postprocessor: Send + Sync {
    fn create(cfg: PostprocessorConfig) -> Self
    where
        Self: Sized;
    fn postprocess(
        &self,
        output: &TensorOutput,
        original_size: (u32, u32),
    ) -> Result<Vec<Vec<Detection>>, AforaError>;

    fn name() -> &'static str
    where
        Self: Sized;

}

pub struct PostprocessorConfig {
    pub input_side: u32,
    pub batch_size: u32,

    pub conf_threshold: f32,
    pub nms_iou_threshold: f32,
    
}