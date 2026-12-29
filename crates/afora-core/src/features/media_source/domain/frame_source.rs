use crate::core::afora_error::AforaError;
use crate::shared::domain::frame::Frame;

/// Entrega los frames de un video en orden, con su índice y PTS.
/// NO decide qué hacer con ellos ni conoce el resto del pipeline.
///
/// No exige `Send` (el contexto de swscale no lo es): cada pipeline construye la fuente,
/// desde `MediaSourceChoice`, en el hilo que la lee.
pub trait FrameSource: Iterator<Item = Result<Frame, AforaError>> {
    /// Anomalías encontradas al leer (por ejemplo, PTS reparados), para el reporte del job.
    fn warnings(&self) -> Vec<String> {
        Vec::new()
    }
}
