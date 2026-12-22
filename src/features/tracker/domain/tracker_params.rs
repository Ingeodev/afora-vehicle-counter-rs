use serde::{Deserialize, Serialize};

/// Parámetros de cada algoritmo de tracking, tal como llegan en `tracking.params`.
/// Los valores por defecto son los de los artículos y repositorios oficiales.
#[derive(Debug, Clone, PartialEq)]
pub enum TrackerParams {
    FastTracker(FastTrackerParams),
    OcSort(OcSortParams),
    ByteTrack(ByteTrackParams),
    BoostTrack(BoostTrackParams),
    BotSort(BotSortParams),
    /// OC-SORT de trackforge; se conserva para comparar con el de jamtrack-rs.
    OcSortTrackforge(OcSortParams),
}

impl TrackerParams {
    /// Frames que el tracker conserva un track sin verlo antes de eliminarlo.
    pub fn max_lost_frames(&self, frame_rate: u32) -> u64 {
        // ByteTrack, FastTracker y BoT-SORT escalan el buffer a 30 fps.
        let buffer = |b: usize| (b as f64 * frame_rate as f64 / 30.0) as u64;
        match self {
            Self::FastTracker(p) => buffer(p.track_buffer),
            Self::ByteTrack(p) => buffer(p.track_buffer),
            Self::BotSort(p) => buffer(p.track_buffer),
            Self::OcSort(p) | Self::OcSortTrackforge(p) => p.max_age as u64,
            Self::BoostTrack(p) => p.max_age as u64,
        }
    }

    /// Errores de rango, con la ruta del parámetro.
    pub fn validate(&self) -> Vec<String> {
        let mut e = Vec::new();
        let mut unit = |name: &str, v: f32| {
            if !(0.0..=1.0).contains(&v) {
                e.push(format!("tracking.params.{name}: {v} fuera de rango [0, 1]"));
            }
        };
        match self {
            Self::FastTracker(p) => {
                unit("track_thresh", p.track_thresh);
                unit("match_thresh", p.match_thresh);
            }
            Self::OcSort(p) | Self::OcSortTrackforge(p) => {
                unit("det_thresh", p.det_thresh);
                unit("iou_threshold", p.iou_threshold);
                unit("inertia", p.inertia);
            }
            Self::ByteTrack(p) => {
                unit("track_thresh", p.track_thresh);
                unit("high_thresh", p.high_thresh);
                unit("match_thresh", p.match_thresh);
            }
            Self::BoostTrack(p) => {
                unit("det_thresh", p.det_thresh);
                unit("iou_threshold", p.iou_threshold);
            }
            Self::BotSort(p) => {
                unit("track_high_thresh", p.track_high_thresh);
                unit("track_low_thresh", p.track_low_thresh);
                unit("new_track_thresh", p.new_track_thresh);
                unit("match_thresh", p.match_thresh);
            }
        }
        if self.max_lost_frames(30) == 0 {
            e.push("tracking.params: el track debe sobrevivir al menos 1 frame sin verse (max_age / track_buffer)".into());
        }
        e
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct FastTrackerParams {
    pub track_thresh: f32,
    pub match_thresh: f32,
    pub track_buffer: usize,
}

impl Default for FastTrackerParams {
    fn default() -> Self {
        Self { track_thresh: 0.6, match_thresh: 0.7, track_buffer: 30 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OcSortParams {
    /// Separa detecciones altas y bajas (las bajas solo con `use_byte`). No lo usa trackforge.
    pub det_thresh: f32,
    pub max_age: usize,
    pub min_hits: usize,
    pub iou_threshold: f32,
    pub delta_t: usize,
    pub inertia: f32,
    /// Asociación BYTE de detecciones bajas. No lo usa trackforge.
    pub use_byte: bool,
}

impl Default for OcSortParams {
    fn default() -> Self {
        Self { det_thresh: 0.6, max_age: 30, min_hits: 1, iou_threshold: 0.3, delta_t: 3, inertia: 0.2, use_byte: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ByteTrackParams {
    pub track_thresh: f32,
    pub high_thresh: f32,
    pub match_thresh: f32,
    pub track_buffer: usize,
}

impl Default for ByteTrackParams {
    fn default() -> Self {
        Self { track_thresh: 0.5, high_thresh: 0.6, match_thresh: 0.8, track_buffer: 30 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoostVariant {
    /// BoostTrack: realce de confianza DLO/DUO.
    Boost,
    /// BoostTrack+: similitud rica (Mahalanobis, forma, BIoU suave).
    Plus,
    /// BoostTrack++: además realce suave y umbral variable.
    #[default]
    PlusPlus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BoostTrackParams {
    pub det_thresh: f32,
    pub iou_threshold: f32,
    pub max_age: usize,
    pub min_hits: usize,
    pub variant: BoostVariant,
}

impl Default for BoostTrackParams {
    fn default() -> Self {
        Self { det_thresh: 0.6, iou_threshold: 0.3, max_age: 30, min_hits: 3, variant: BoostVariant::PlusPlus }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BotSortParams {
    pub track_high_thresh: f32,
    pub track_low_thresh: f32,
    pub new_track_thresh: f32,
    pub match_thresh: f32,
    pub track_buffer: usize,
}

impl Default for BotSortParams {
    fn default() -> Self {
        Self { track_high_thresh: 0.5, track_low_thresh: 0.1, new_track_thresh: 0.6, match_thresh: 0.8, track_buffer: 30 }
    }
}
