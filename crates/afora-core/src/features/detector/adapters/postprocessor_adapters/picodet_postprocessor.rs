use crate::core::afora_error::AforaError;
use crate::features::detector::application::helpers::postprocess_boxes_and_class_scores;
use crate::features::detector::domain::detection::Detection;
use crate::features::detector::domain::preprocess_spec::{PreprocessSpec, ResizeFilter, ResizeMode};
use crate::features::detector::ports::model_family::ModelFamily;
use crate::features::detector::ports::postprocessor::{Postprocessor, PostprocessorConfig};
use crate::features::detector::ports::tensor_output::TensorOutput;

/// PP-PicoDet exportado de PaddleDetection sin NMS (contrato en assets/models/picodet_l_320/README.md).
/// Una sola entrada; las cajas salen en píxeles del tensor y aquí se llevan al video.
pub struct PicodetPostprocessor {
    input_side: u32,
    conf_threshold: f32,
    nms_iou_threshold: f32,
}

/// Familia PP-PicoDet de PaddleDetection.
pub struct PicodetFamily;

impl ModelFamily for PicodetFamily {
    fn name(&self) -> &'static str {
        "picodet"
    }

    fn postprocessor(&self, cfg: PostprocessorConfig) -> Box<dyn Postprocessor> {
        Box::new(PicodetPostprocessor::create(cfg))
    }

    fn preprocess_spec(&self) -> PreprocessSpec {
        PreprocessSpec {
            resize: ResizeMode::Stretch,
            filter: ResizeFilter::Cubic,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }
}

impl Postprocessor for PicodetPostprocessor {
    fn create(cfg: PostprocessorConfig) -> Self {
        Self {
            input_side: cfg.input_side,
            conf_threshold: cfg.conf_threshold,
            nms_iou_threshold: cfg.nms_iou_threshold,
        }
    }

    fn postprocess(&self, output: &TensorOutput, original_size: (u32, u32)) -> Result<Vec<Vec<Detection>>, AforaError> {
        let side = self.input_side as f32;
        let scale = (original_size.0 as f32 / side, original_size.1 as f32 / side);
        postprocess_boxes_and_class_scores(output, self.conf_threshold, self.nms_iou_threshold, scale, original_size)
    }

    fn name() -> &'static str {
        "PicoDet postprocessor"
    }
}
