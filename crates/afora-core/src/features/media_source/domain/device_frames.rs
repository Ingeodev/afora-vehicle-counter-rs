use std::fmt::Debug;
use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::shared::domain::frame::DeviceImage;

/// Planos NV12 de un frame que NVDEC dejó en la GPU, tal como los entrega FFmpeg.
#[derive(Debug, Clone, Copy)]
pub struct Nv12Planes {
    /// Punteros de dispositivo (CUdeviceptr) de la luma y de la croma intercalada.
    pub y: u64,
    pub uv: u64,
    pub pitch_y: usize,
    pub pitch_uv: usize,
    pub width: u32,
    pub height: u32,
    /// Rango completo (JPEG) en vez del limitado de video.
    pub full_range: bool,
}

/// Copia un frame de la GPU a memoria propia del backend, para devolver la superficie al
/// decodificador: NVDEC tiene pocas y el pipeline retiene varios lotes de frames.
pub trait DeviceFrameMapper: Send + Sync + Debug {
    fn map(&self, planes: &Nv12Planes) -> Result<Arc<dyn DeviceImage>, AforaError>;
}
