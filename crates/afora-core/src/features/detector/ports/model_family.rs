use std::sync::Arc;

use crate::features::detector::domain::preprocess_spec::PreprocessSpec;
use crate::features::detector::ports::postprocessor::{Postprocessor, PostprocessorConfig};
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::shared::domain::frame::Frame;

/// Lo que cada familia de modelos (YOLO11, PP-YOLOE+, PicoDet...) fija: cómo preprocesar,
/// qué entradas extra lleva el modelo y cómo se decodifica su salida.
pub trait ModelFamily: Send + Sync {
    /// Nombre de la familia, igual al de su feature y al de `detection.family`.
    fn name(&self) -> &'static str;

    fn preprocess_spec(&self) -> PreprocessSpec;

    /// Entradas del modelo además de la imagen, con su nombre (p. ej. `scale_factor`).
    /// `frames` es el lote ya completo (con relleno si el modelo es de lote fijo).
    fn extra_inputs(&self, _frames: &[Arc<Frame>], _input_side: u32) -> Vec<(&'static str, TensorInput)> {
        Vec::new()
    }

    fn postprocessor(&self, cfg: PostprocessorConfig) -> Box<dyn Postprocessor>;
}
