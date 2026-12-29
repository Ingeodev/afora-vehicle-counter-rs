use std::fmt::Debug;
use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::shared::domain::frame::DeviceImage;

/// Un frame YUV 4:2:0 de 8 bits recién decodificado, para llevarlo al dispositivo.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420<'a> {
    pub planes: Yuv420Planes<'a>,
    pub width: u32,
    pub height: u32,
    /// Rango completo (JPEG) en vez del limitado de video.
    pub full_range: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum Yuv420Planes<'a> {
    /// NV12 que NVDEC dejó en la GPU: punteros de dispositivo (CUdeviceptr) y pitch.
    Nv12Device { y: u64, uv: u64, pitch_y: usize, pitch_uv: usize },
    /// I420 del decodificador por software, en la CPU: se sube al dispositivo.
    I420Host { y: (&'a [u8], usize), u: (&'a [u8], usize), v: (&'a [u8], usize) },
}

/// Lleva cada frame decodificado a memoria propia del backend en el dispositivo. Con NVDEC
/// además devuelve la superficie al decodificador, que tiene pocas.
pub trait DeviceFrameMapper: Send + Sync + Debug {
    fn map(&self, frame: &Yuv420<'_>) -> Result<Arc<dyn DeviceImage>, AforaError>;
}
