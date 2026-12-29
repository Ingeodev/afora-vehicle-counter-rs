use std::sync::Arc;

use crate::features::detector::ports::backend::Backend;
use crate::features::detector::ports::model_family::ModelFamily;

/// Lo que el binario aporta al núcleo: el backend y la familia de modelo compilados.
#[derive(Clone)]
pub struct Platform {
    pub backend: Arc<dyn Backend>,
    pub family: Arc<dyn ModelFamily>,
}
