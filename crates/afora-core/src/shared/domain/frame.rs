use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;

/// Imagen que quedó en la memoria de un dispositivo (por ejemplo NV12 en la GPU). El núcleo
/// no la interpreta: la lee el preprocesador del backend que la creó, con `as_any`.
pub trait DeviceImage: Send + Sync + Debug {
    fn as_any(&self) -> &dyn Any;
}

/// Un frame decodificado, con su posición en el video. El tiempo sale siempre del
/// decodificador (PTS), nunca del reloj del sistema.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Orden de decodificación, desde 0.
    pub index: u64,
    /// PTS en unidades del `time_base` del stream.
    pub pts: i64,
    /// PTS en microsegundos desde el inicio del video; estrictamente creciente.
    pub pts_us: i64,
    pub width: u32,
    pub height: u32,
    /// RGB24 empaquetado, `width * height * 3` bytes; vacío si la imagen está en `device`.
    pub data: Vec<u8>,
    /// Imagen en el dispositivo, cuando el backend preprocesa sin bajarla a la CPU.
    pub device: Option<Arc<dyn DeviceImage>>,
}

impl Frame {
    pub fn original_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}
