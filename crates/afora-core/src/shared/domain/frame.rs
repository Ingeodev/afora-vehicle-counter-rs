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
    /// RGB24 empaquetado, `width * height * 3` bytes.
    pub data: Vec<u8>,
}

impl Frame {
    pub fn original_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}
