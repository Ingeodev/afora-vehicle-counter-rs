use std::sync::Arc;

use crate::features::detector::domain::preprocess_spec::PreprocessSpec;
use crate::features::detector::ports::tensor_input::TensorInput;
use crate::shared::domain::frame::Frame;

/// Lo que cada familia de modelos (YOLO11, PP-YOLOE+, PicoDet...) fija además de su
/// postprocesador: cómo preprocesar y qué entradas extra lleva el modelo.
pub trait ModelFamily {
    fn preprocess_spec() -> PreprocessSpec;

    /// Entradas del modelo además de la imagen, con su nombre (p. ej. `scale_factor`).
    /// `frames` es el lote ya completo (con relleno si el modelo es de lote fijo).
    fn extra_inputs(_frames: &[Arc<Frame>], _input_side: u32) -> Vec<(&'static str, TensorInput)> {
        Vec::new()
    }
}
