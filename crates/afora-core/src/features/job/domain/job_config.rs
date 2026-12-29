use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::shared::domain::overlay::VisualizationConfig;
use crate::features::detector::domain::preprocess_spec::ResizeFilter;

/// Descripción completa de un procesamiento. YAML, JSON y la línea de comandos son tres
/// formas de llenarla; el resto de la librería solo ve la estructura ya validada.
///
/// Algunos campos se leen y validan pero todavía no cambian el procesamiento; cada uno
/// indica la fase del PLAN en que empieza a usarse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobConfig {
    #[serde(default = "default_version")]
    pub version: u32,
    pub input: InputConfig,
    pub output: OutputConfig,
    pub detection: DetectionConfig,
    #[serde(default)]
    pub tracking: TrackingConfig,
    #[serde(default)]
    pub pipeline: PipelineConfig,
    #[serde(default)]
    pub profiling: ProfilingConfig,
    /// Qué hacer si falla un video de una carpeta (fase 3).
    #[serde(default)]
    pub on_error: OnError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputConfig {
    /// Un video o una carpeta (las carpetas llegan en la fase 3).
    pub path: PathBuf,
    #[serde(default)]
    pub recursive: bool,
    #[serde(default = "default_extensions")]
    pub extensions: Vec<String>,
    #[serde(default)]
    pub order: InputOrder,
    /// Decodificar con NVDEC si el binario tiene la feature cuda y la GPU lo expone.
    /// `false` fuerza la CPU (p. ej. para comparar o si NVDEC está ocupado).
    #[serde(default = "default_true")]
    pub nvdec: bool,
    /// Procesa 1 de cada `frame_step` frames (1 = todos). Los demás se decodifican, porque
    /// HEVC los necesita como referencia, pero no se convierten ni se detectan.
    #[serde(default = "default_frame_step")]
    pub frame_step: u32,
    /// Hilos del decodificador por video; 0 = uno por núcleo. Con varios videos en
    /// paralelo conviene núcleos / videos: si no, los hilos compiten y se pierde CPU.
    #[serde(default)]
    pub decode_threads: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputOrder {
    #[default]
    Name,
    Mtime,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    pub dir: PathBuf,
    #[serde(default)]
    pub overwrite: bool,
    #[serde(default)]
    pub video: VideoOutputConfig,
    /// Qué se dibuja en el video etiquetado y cómo (fase 10).
    #[serde(default)]
    pub visualization: VisualizationConfig,
    /// Guardado parcial del `.aftrk` (fase 4).
    #[serde(default)]
    pub partial: PartialSaveConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoOutputConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_crf")]
    pub crf: u32,
}

impl Default for VideoOutputConfig {
    fn default() -> Self {
        Self { enabled: false, crf: default_crf() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialSaveConfig {
    #[serde(default = "default_every_video_s")]
    pub every_video_s: f64,
    #[serde(default = "default_max_points")]
    pub max_points: u64,
}

impl Default for PartialSaveConfig {
    fn default() -> Self {
        Self { every_video_s: default_every_video_s(), max_points: default_max_points() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectionConfig {
    pub model: PathBuf,
    /// Si falta, se asume la familia compilada en el binario.
    #[serde(default)]
    pub family: Option<ModelFamily>,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_input_size")]
    pub input_size: u32,
    #[serde(default = "default_conf_threshold")]
    pub conf_threshold: f32,
    #[serde(default = "default_nms_iou")]
    pub nms_iou: f32,
    /// Nombres de las clases del modelo, en el orden de sus ids. Por defecto, COCO-80.
    #[serde(default = "default_labels")]
    pub labels: Vec<String>,
    /// Clases que se conservan (por nombre, de `labels`); si falta, todas. Llenan la
    /// tabla `classes` del `.aftrk`.
    #[serde(default)]
    pub classes: Option<Vec<String>>,
    /// Reemplaza el filtro de redimensionado de la familia del modelo.
    #[serde(default)]
    pub resize_filter: Option<ResizeFilter>,
    /// Preprocesa en la GPU: con NVDEC el frame no pasa por la CPU; sin él se sube en YUV.
    #[serde(default)]
    pub gpu_preprocess: bool,
}

impl DetectionConfig {
    /// Clases que se conservan como `(id del modelo, nombre)`, en orden de id. Devuelve
    /// los nombres de `classes` que no están en `labels`.
    pub fn kept_classes(&self) -> Result<Vec<(u32, &str)>, Vec<&str>> {
        let all = self.labels.iter().enumerate().map(|(i, l)| (i as u32, l.as_str()));
        let Some(wanted) = &self.classes else {
            return Ok(all.collect());
        };
        let unknown: Vec<&str> =
            wanted.iter().filter(|w| !self.labels.contains(w)).map(String::as_str).collect();
        if !unknown.is_empty() {
            return Err(unknown);
        }
        Ok(all.filter(|(_, l)| wanted.iter().any(|w| w == l)).collect())
    }
}

/// Las 80 clases de COCO, en el orden de los ids de los modelos entrenados en COCO.
pub const COCO_LABELS: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
];

fn default_labels() -> Vec<String> {
    COCO_LABELS.iter().map(|s| s.to_string()).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Yolo11,
    Ppyoloe,
    Picodet,
    Rtdetr,
    Rfdetr,
}

impl ModelFamily {
    /// Mismo nombre que la feature de Cargo de la familia.
    pub fn feature_name(self) -> &'static str {
        match self {
            ModelFamily::Yolo11 => "yolo11",
            ModelFamily::Ppyoloe => "ppyoloe",
            ModelFamily::Picodet => "picodet",
            ModelFamily::Rtdetr => "rtdetr",
            ModelFamily::Rfdetr => "rfdetr",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    /// Si falta, se asume el runtime del backend compilado.
    #[serde(default)]
    pub kind: Option<RuntimeKind>,
    #[serde(default)]
    pub device: Device,
    #[serde(default)]
    pub device_id: i32,
    #[serde(default = "default_threads")]
    pub threads: usize,
    /// Con `device: cuda`, permite seguir en CPU si CUDA no carga. Por defecto falla.
    #[serde(default)]
    pub allow_cpu_fallback: bool,
    /// Con `device: cuda`, ejecuta con TensorRT (necesita las bibliotecas de TensorRT 10).
    #[serde(default)]
    pub tensorrt: Option<TensorRtConfig>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRtConfig {
    /// Cálculo en FP16: más rápido, pero las detecciones ya no son idénticas a las de f32.
    #[serde(default)]
    pub fp16: bool,
    /// Motores compilados; compilar uno tarda minutos. Por defecto `trt_cache/` junto al modelo.
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            kind: None,
            device: Device::default(),
            device_id: 0,
            threads: default_threads(),
            allow_cpu_fallback: false,
            tensorrt: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    Onnx,
    Rknn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    #[default]
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackingConfig {
    #[serde(default)]
    pub algorithm: TrackerAlgorithm,
    /// Parámetros propios del algoritmo; se validan contra su estructura al validar el job.
    #[serde(default = "empty_object")]
    pub params: serde_json::Value,
    /// Regiones de vía de FastTracker: polígonos de 4 puntos (E1, E2, O2, O1) en píxeles
    /// del video. Solo con `fast_tracker`.
    #[serde(default)]
    pub rois: Option<Vec<[[f32; 2]; 4]>>,
}

impl Default for TrackingConfig {
    fn default() -> Self {
        Self { algorithm: TrackerAlgorithm::default(), params: empty_object(), rois: None }
    }
}

/// Algoritmos de tracking. Todos de jamtrack-rs salvo `oc_sort_trackforge`, que se
/// conserva para comparar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackerAlgorithm {
    #[default]
    FastTracker,
    OcSort,
    ByteTrack,
    BoostTrack,
    BotSort,
    OcSortTrackforge,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineConfig {
    #[serde(default)]
    pub mode: PipelineMode,
    /// Capacidad de los canales hacia los suscriptores (fase 4).
    #[serde(default = "default_channel_capacity")]
    pub channel_capacity: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self { mode: PipelineMode::default(), channel_capacity: default_channel_capacity() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineMode {
    #[default]
    Sequential,
    /// Pipeline por etapas (fase 8).
    Staged,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfilingConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Descripción del cambio medido; sin ella no se agrega fila al histórico (fase 7).
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_profiling_dir")]
    pub output_dir: PathBuf,
    /// Primer frame de la muestra; por defecto, después de 2 lotes de calentamiento.
    #[serde(default)]
    pub start_frame: Option<u64>,
    /// Columnas del histórico a renombrar, como "viejo=nuevo" (nombres de proceso).
    #[serde(default)]
    pub renames: Vec<String>,
}

impl ProfilingConfig {
    /// Primer frame de la muestra con el lote dado.
    pub fn sample_start(&self, batch_size: u32) -> u64 {
        self.start_frame.unwrap_or(2 * batch_size as u64)
    }

    /// Renombres como pares (viejo, nuevo); los mal escritos se omiten (los reporta la validación).
    pub fn rename_pairs(&self) -> Vec<(String, String)> {
        self.renames
            .iter()
            .filter_map(|r| r.split_once('='))
            .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
            .filter(|(a, b)| !a.is_empty() && !b.is_empty())
            .collect()
    }
}

impl Default for ProfilingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            description: None,
            output_dir: default_profiling_dir(),
            start_frame: None,
            renames: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnError {
    #[default]
    Continue,
    Stop,
}

fn default_version() -> u32 { 1 }
fn default_true() -> bool { true }
fn default_frame_step() -> u32 { 1 }
fn default_extensions() -> Vec<String> {
    ["mp4", "mkv", "avi", "mov", "dav"].iter().map(|e| e.to_string()).collect()
}
fn default_crf() -> u32 { 30 }
fn default_every_video_s() -> f64 { 120.0 }
fn default_max_points() -> u64 { 200_000 }
fn default_batch_size() -> u32 { 1 }
fn default_input_size() -> u32 { 640 }
fn default_conf_threshold() -> f32 { 0.25 }
fn default_nms_iou() -> f32 { 0.45 }
fn default_threads() -> usize { 4 }
fn default_channel_capacity() -> usize { 32 }
fn default_profiling_dir() -> PathBuf { PathBuf::from("./profiling") }
fn empty_object() -> serde_json::Value { serde_json::Value::Object(Default::default()) }
