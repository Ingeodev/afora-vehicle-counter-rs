use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::detector::application::helpers::postprocess_boxes_and_class_scores;
use crate::features::detector::domain::detection::Detection;
use crate::features::detector::domain::preprocess_spec::{PreprocessSpec, ResizeFilter, ResizeMode};
use crate::features::detector::ports::model_family::ModelFamily;
use crate::features::detector::ports::postprocessor::{Postprocessor, PostprocessorConfig};
use crate::features::detector::ports::tensor_base::{TensorDType, TensorLayout, TensorSpec};
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::features::detector::ports::tensor_output::TensorOutput;
use crate::shared::domain::frame::Frame;

/// PP-YOLOE+ exportado de PaddleDetection sin NMS (contrato en assets/models/ppyoloe_plus_s/README.md).
/// Las cajas ya salen en píxeles del video gracias a la entrada `scale_factor`.
pub struct PpyoloePostprocessor {
    conf_threshold: f32,
    nms_iou_threshold: f32,
}

/// Familia PP-YOLOE+ de PaddleDetection.
pub struct PpyoloeFamily;

impl ModelFamily for PpyoloeFamily {
    fn name(&self) -> &'static str {
        "ppyoloe"
    }

    fn postprocessor(&self, cfg: PostprocessorConfig) -> Box<dyn Postprocessor> {
        Box::new(PpyoloePostprocessor::create(cfg))
    }

    fn preprocess_spec(&self) -> PreprocessSpec {
        PreprocessSpec { resize: ResizeMode::Stretch, filter: ResizeFilter::Cubic, mean: [0.0; 3], std: [1.0; 3] }
    }

    /// `scale_factor` `[N, 2]` en orden `[escala_y, escala_x]`.
    fn extra_inputs(&self, frames: &[Arc<Frame>], input_side: u32) -> Vec<(&'static str, TensorInput)> {
        let side = input_side as f32;
        let data: Vec<f32> =
            frames.iter().flat_map(|f| [side / f.height as f32, side / f.width as f32]).collect();
        let spec = TensorSpec::new(vec![frames.len() as i64, 2], TensorDType::F32, TensorLayout::Nchw);
        vec![("scale_factor", TensorInput::from_f32(data, spec))]
    }
}

impl Postprocessor for PpyoloePostprocessor {
    fn create(cfg: PostprocessorConfig) -> Self {
        Self { conf_threshold: cfg.conf_threshold, nms_iou_threshold: cfg.nms_iou_threshold }
    }

    fn postprocess(&self, output: &TensorOutput, original_size: (u32, u32)) -> Result<Vec<Vec<Detection>>, AforaError> {
        postprocess_boxes_and_class_scores(output, self.conf_threshold, self.nms_iou_threshold, (1.0, 1.0), original_size)
    }

    fn name() -> &'static str {
        "PP-YOLOE+ postprocessor"
    }
}
