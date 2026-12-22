use serde::Serialize;

/// Metadatos de un video tal como los reporta el contenedor, sin redondear.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VideoInfo {
    /// Unidad de los PTS del stream, como fracción (num, den).
    pub time_base: (i32, i32),
    /// fps promedio como fracción (num, den); (0, 1) si el contenedor no lo declara.
    pub fps: (i32, i32),
    /// Duración en microsegundos; 0 si el contenedor no la declara.
    pub duration_us: i64,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
}

impl VideoInfo {
    /// fps entero para el codificador del video etiquetado; 30 si no se conoce.
    pub fn fps_rounded(&self) -> u32 {
        match self.fps {
            (num, den) if num > 0 && den > 0 => (num as f64 / den as f64).round() as u32,
            _ => 30,
        }
    }
}
