/// Cómo lleva una familia de modelos el frame al tensor de entrada.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessSpec {
    pub resize: ResizeMode,
    pub filter: ResizeFilter,
    /// Por canal RGB, sobre el valor ya dividido por 255: `(v / 255 - mean) / std`.
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeMode {
    /// Conserva la proporción y rellena con gris 114 (YOLO).
    Letterbox,
    /// Estira al cuadrado del tensor sin conservar la proporción (PaddleDetection `keep_ratio: false`).
    Stretch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeFilter {
    Bilinear,
    Cubic,
}

impl PreprocessSpec {
    /// Letterbox bilineal y solo división por 255: lo que esperan los YOLO de Ultralytics.
    pub const YOLO: Self = Self {
        resize: ResizeMode::Letterbox,
        filter: ResizeFilter::Bilinear,
        mean: [0.0; 3],
        std: [1.0; 3],
    };

    /// Tabla por canal de u8 al valor normalizado.
    pub fn lut(&self) -> [[f32; 256]; 3] {
        let mut lut = [[0.0f32; 256]; 3];
        for (c, table) in lut.iter_mut().enumerate() {
            for (v, out) in table.iter_mut().enumerate() {
                *out = (v as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        lut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_applies_mean_and_std_per_channel() {
        let spec = PreprocessSpec { mean: [0.5, 0.0, 0.0], std: [0.5, 2.0, 1.0], ..PreprocessSpec::YOLO };
        let lut = spec.lut();
        assert_eq!(lut[0][255], 1.0);
        assert_eq!(lut[0][0], -1.0);
        assert_eq!(lut[1][255], 0.5);
        assert_eq!(lut[2][51], 0.2);
    }
}
