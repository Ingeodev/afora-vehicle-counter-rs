use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::core::afora_error::AforaError;
use crate::features::detector::ports::backend::{BackendInfo, RuntimeEngine};
use crate::features::tracker::domain::tracker_params::TrackerParams;
use crate::features::job::domain::job_config::{
    Device, InputOrder, JobConfig, RuntimeKind, TrackerAlgorithm,
};
use crate::features::job::domain::platform::Platform;
use crate::features::media_source::video_listing::{VideoOrder, list_videos};

/// Revisa la configuración completa y devuelve todos los problemas juntos, para que
/// un error de escritura no se descubra recién después de procesar el primer video.
/// Las opciones que el backend o la familia del binario no soportan también son errores.
pub fn validate_job_config(cfg: &JobConfig, platform: &Platform) -> Result<(), AforaError> {
    let mut errors = Vec::new();

    if cfg.version != 1 {
        errors.push(format!("version: {} no soportada (solo 1)", cfg.version));
    }

    // input y salidas por video
    let videos = if cfg.input.path.exists() {
        match job_videos(cfg) {
            Ok(v) if v.is_empty() => {
                errors.push(format!(
                    "input.path: {} no contiene videos con extensión {:?}",
                    cfg.input.path.display(),
                    cfg.input.extensions
                ));
                v
            }
            Ok(v) => v,
            Err(e) => {
                errors.push(format!("input.path: {e}"));
                vec![]
            }
        }
    } else {
        errors.push(format!("input.path: {} no existe", cfg.input.path.display()));
        vec![]
    };

    if cfg.output.dir.is_file() {
        errors.push(format!("output.dir: {} es un archivo, no una carpeta", cfg.output.dir.display()));
    }
    if cfg.output.video.enabled {
        if cfg.output.video.crf > 51 {
            errors.push(format!("output.video.crf: {} fuera de rango (0 a 51)", cfg.output.video.crf));
        }
        check_outputs(cfg, &videos, VIDEO_EXT, &mut errors);
        errors.extend(cfg.output.visualization.validate(&cfg.detection.labels));
    }
    #[cfg(feature = "aftrk")]
    check_outputs(cfg, &videos, AFTRK_EXT, &mut errors);
    if cfg.output.partial.every_video_s <= 0.0 {
        errors.push("output.partial.every_video_s: debe ser mayor que 0".into());
    }
    if cfg.output.partial.max_points == 0 {
        errors.push("output.partial.max_points: debe ser mayor que 0".into());
    }

    // detection
    let det = &cfg.detection;
    if !det.model.is_file() {
        errors.push(format!("detection.model: {} no existe", det.model.display()));
    }
    let compiled = platform.family.name();
    if let Some(family) = det.family
        && family.feature_name() != compiled
    {
        errors.push(format!(
            "detection.family: '{}' no es la familia compilada en este binario ('{compiled}')",
            family.feature_name()
        ));
    }
    let info = platform.backend.info();
    validate_runtime(cfg, info, &mut errors);
    if det.resize_filter.is_some() && !info.resize_filter {
        errors.push(format!("detection.resize_filter: el backend {} no permite elegir el filtro", info.name));
    }
    if det.gpu_preprocess {
        errors.extend(gpu_preprocess_errors(cfg, info));
    }
    if det.batch_size == 0 {
        errors.push("detection.batch_size: debe ser al menos 1".into());
    }
    if det.input_size == 0 || !det.input_size.is_multiple_of(32) {
        errors.push(format!("detection.input_size: {} debe ser múltiplo de 32", det.input_size));
    }
    if !(det.conf_threshold > 0.0 && det.conf_threshold <= 1.0) {
        errors.push(format!("detection.conf_threshold: {} fuera de rango (0, 1]", det.conf_threshold));
    }
    if !(det.nms_iou > 0.0 && det.nms_iou <= 1.0) {
        errors.push(format!("detection.nms_iou: {} fuera de rango (0, 1]", det.nms_iou));
    }
    if det.labels.is_empty() || det.labels.len() > 256 {
        errors.push(format!("detection.labels: {} clases; deben ser entre 1 y 256", det.labels.len()));
    }
    let mut unique = std::collections::BTreeSet::new();
    for l in det.labels.iter().filter(|l| !unique.insert(*l)) {
        errors.push(format!("detection.labels: '{l}' está repetida"));
    }
    if let Err(unknown) = det.kept_classes() {
        errors.push(format!("detection.classes: clases que no están en detection.labels: {}", unknown.join(", ")));
    }
    if det.classes.as_ref().is_some_and(|c| c.is_empty()) {
        errors.push("detection.classes: la lista está vacía; omítela para conservar todas".into());
    }

    // tracking
    match tracker_params(cfg) {
        Ok(params) => errors.extend(params.validate()),
        Err(e) => errors.push(e),
    }
    if cfg.tracking.rois.is_some() && cfg.tracking.algorithm != TrackerAlgorithm::FastTracker {
        errors.push("tracking.rois: solo se usan con tracking.algorithm: fast_tracker".into());
    }

    // profiling
    let prof = &cfg.profiling;
    if prof.enabled {
        if !cfg!(feature = "profiling") {
            errors.push("profiling.enabled: este binario no se compiló con la feature profiling".into());
        }
        if cfg.input.path.is_dir() {
            errors.push("profiling.enabled: la muestra se toma de un solo video; input.path es una carpeta".into());
        }
    }
    if prof.renames.len() != prof.rename_pairs().len() {
        errors.push("profiling.renames: cada renombre se escribe como \"viejo=nuevo\"".into());
    }

    if cfg.input.frame_step == 0 {
        errors.push("input.frame_step: debe ser al menos 1".into());
    }

    // pipeline
    if cfg.pipeline.channel_capacity == 0 {
        errors.push("pipeline.channel_capacity: debe ser al menos 1".into());
    }

    if errors.is_empty() { Ok(()) } else { Err(AforaError::InvalidConfig(errors)) }
}

/// El preprocesado en la GPU necesita CUDA y no deja imágenes en la CPU. Con NVDEC el frame
/// no pasa nunca por la CPU; sin él se decodifica en CPU y se sube en YUV.
fn gpu_preprocess_errors(cfg: &JobConfig, info: &BackendInfo) -> Vec<String> {
    let mut errors = Vec::new();
    let mut need = |ok: bool, msg: &str| if !ok { errors.push(format!("detection.gpu_preprocess: {msg}")) };
    need(info.gpu_preprocess, &format!("el backend {} no preprocesa en la GPU", info.name));
    need(cfg.detection.runtime.device == Device::Cuda, "requiere detection.runtime.device: cuda");
    // shortcut: afora-cuda preprocesa en el dispositivo 0; pasarle device_id con varias GPU.
    need(cfg.detection.runtime.device_id == 0, "por ahora solo con detection.runtime.device_id: 0");
    need(cfg.detection.resize_filter.is_none(), "el kernel promedia el área; quita detection.resize_filter");
    need(!cfg.output.video.enabled, "el video etiquetado necesita los frames en la CPU");
    errors
}

fn validate_runtime(cfg: &JobConfig, info: &BackendInfo, errors: &mut Vec<String>) {
    let rt = &cfg.detection.runtime;
    let backend = info.name;
    match rt.kind {
        Some(RuntimeKind::Onnx) if info.engine != RuntimeEngine::Onnx => errors.push(format!(
            "detection.runtime.kind: 'onnx' no está compilado en este binario (backend {backend})"
        )),
        Some(RuntimeKind::Rknn) if info.engine != RuntimeEngine::Rknn => errors.push(format!(
            "detection.runtime.kind: 'rknn' requiere compilar con la feature rk3588 (backend actual: {backend})"
        )),
        _ => {}
    }
    if rt.device == Device::Cuda && !info.cuda {
        errors.push(format!(
            "detection.runtime.device: 'cuda' requiere compilar con la feature cuda (backend actual: {backend})"
        ));
    }
    if rt.tensorrt.is_some() && rt.device != Device::Cuda {
        errors.push("detection.runtime.tensorrt: requiere device: cuda".into());
    } else if rt.tensorrt.is_some() && !info.tensorrt {
        errors.push(format!("detection.runtime.tensorrt: el backend {backend} no tiene TensorRT"));
    }
    if rt.threads == 0 {
        errors.push("detection.runtime.threads: debe ser al menos 1".into());
    }
    if rt.device_id < 0 {
        errors.push("detection.runtime.device_id: no puede ser negativo".into());
    }
}

/// Parámetros del algoritmo elegido, leídos de `tracking.params` con sus valores por defecto.
pub fn tracker_params(cfg: &JobConfig) -> Result<TrackerParams, String> {
    fn parse<T: serde::de::DeserializeOwned>(v: &serde_json::Value) -> Result<T, String> {
        serde_path_to_error::deserialize::<_, T>(v.clone())
            .map_err(|e| format!("tracking.params ({}): {}", e.path(), e.inner()))
    }
    let v = &cfg.tracking.params;
    Ok(match cfg.tracking.algorithm {
        TrackerAlgorithm::FastTracker => TrackerParams::FastTracker(parse(v)?),
        TrackerAlgorithm::OcSort => TrackerParams::OcSort(parse(v)?),
        TrackerAlgorithm::ByteTrack => TrackerParams::ByteTrack(parse(v)?),
        TrackerAlgorithm::BoostTrack => TrackerParams::BoostTrack(parse(v)?),
        TrackerAlgorithm::BotSort => TrackerParams::BotSort(parse(v)?),
        TrackerAlgorithm::OcSortTrackforge => TrackerParams::OcSortTrackforge(parse(v)?),
    })
}

/// Videos del job, en el orden de procesamiento.
pub fn job_videos(cfg: &JobConfig) -> Result<Vec<PathBuf>, AforaError> {
    let order = match cfg.input.order {
        InputOrder::Name => VideoOrder::Name,
        InputOrder::Mtime => VideoOrder::Mtime,
    };
    list_videos(&cfg.input.path, cfg.input.recursive, &cfg.input.extensions, order)
}

/// Dos videos no pueden escribir la misma salida, y una salida existente solo se
/// reemplaza con `output.overwrite`.
fn check_outputs(cfg: &JobConfig, videos: &[PathBuf], ext: &str, errors: &mut Vec<String>) {
    let mut seen: BTreeMap<PathBuf, &Path> = BTreeMap::new();
    for video in videos {
        let Some(out) = output_path(cfg, video, ext) else {
            errors.push(format!("input: {} no tiene nombre de archivo", video.display()));
            continue;
        };
        if let Some(first) = seen.insert(out.clone(), video) {
            errors.push(format!(
                "output: {} y {} generarían la misma salida {}",
                first.display(),
                video.display(),
                out.display()
            ));
        } else if out.exists() && !cfg.output.overwrite {
            errors.push(format!(
                "output: {} ya existe; usa output.overwrite: true para reemplazarlo",
                out.display()
            ));
        }
    }
}

/// Ruta del video etiquetado: misma base que el video de entrada, dentro de `output.dir`.
pub const VIDEO_EXT: &str = "mp4";
pub const AFTRK_EXT: &str = "aftrk";

/// Salida de un video en `output.dir`: mismo nombre, otra extensión.
pub fn output_path(cfg: &JobConfig, video: &Path, ext: &str) -> Option<PathBuf> {
    let stem = video.file_stem()?;
    let mut name = stem.to_os_string();
    name.push(".");
    name.push(ext);
    Some(cfg.output.dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::job::application::job_config_loader::{load_job_config, parse_override};

    /// Configuración válida con un "modelo" y un "video" reales en disco (archivos vacíos).
    fn valid_config(tag: &str) -> JobConfig {
        let dir = std::env::temp_dir().join(format!("afora_vc_val_{}_{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("video.mp4");
        let model = dir.join("model.onnx");
        std::fs::write(&video, b"").unwrap();
        std::fs::write(&model, b"").unwrap();
        let sets = [
            format!("input.path={}", video.display()),
            format!("output.dir={}", dir.join("out").display()),
            format!("detection.model={}", model.display()),
        ];
        let overrides: Vec<_> = sets.iter().map(|s| parse_override(s).unwrap()).collect();
        load_job_config(None, &overrides).unwrap()
    }

    /// Backend de prueba sin runtime: solo declara capacidades.
    struct TestBackend(BackendInfo);

    impl crate::features::detector::ports::backend::Backend for TestBackend {
        fn info(&self) -> &BackendInfo {
            &self.0
        }

        fn load_runtime(
            &self,
            _: crate::features::detector::ports::inference_runtime::InferenceRuntimeConfig,
        ) -> Result<Box<dyn crate::features::detector::ports::inference_runtime::InferenceRuntime>, AforaError> {
            Err(AforaError::RuntimeNotCompiled("test"))
        }
    }

    fn platform(cuda: bool) -> Platform {
        let info = BackendInfo {
            name: if cuda { "cuda" } else { "onnx" },
            engine: RuntimeEngine::Onnx,
            cuda,
            tensorrt: cuda,
            nvdec: cuda,
            resize_filter: true,
            gpu_preprocess: cuda,
        };
        Platform {
            backend: std::sync::Arc::new(TestBackend(info)),
            family: std::sync::Arc::new(crate::features::detector::adapters::postprocessor_adapters::Yolo11Family),
        }
    }

    fn errors_of(cfg: &JobConfig) -> Vec<String> {
        errors_on(cfg, &platform(false))
    }

    fn errors_on(cfg: &JobConfig, platform: &Platform) -> Vec<String> {
        match validate_job_config(cfg, platform) {
            Err(AforaError::InvalidConfig(errors)) => errors,
            Ok(()) => vec![],
            Err(other) => panic!("error inesperado: {other}"),
        }
    }

    #[test]
    fn valid_config_passes() {
        assert_eq!(errors_of(&valid_config("ok")), Vec::<String>::new());
    }

    #[test]
    fn all_errors_are_reported_together() {
        let mut cfg = valid_config("many");
        cfg.detection.batch_size = 0;
        cfg.detection.conf_threshold = 2.0;
        cfg.detection.input_size = 650;
        cfg.detection.model = "no/existe.onnx".into();
        cfg.pipeline.channel_capacity = 0;
        let errors = errors_of(&cfg);
        assert_eq!(errors.len(), 5, "{errors:#?}");
    }

    #[test]
    fn unknown_tracking_param_is_an_error() {
        let mut cfg = valid_config("params");
        cfg.tracking.params = serde_json::json!({ "max_age": 30 });
        let errors = errors_of(&cfg);
        assert!(errors.iter().any(|e| e.contains("max_age")), "{errors:#?}");
    }

    #[test]
    fn classes_resolve_to_model_ids_and_unknown_names_are_errors() {
        let mut cfg = valid_config("classes");
        assert_eq!(cfg.detection.kept_classes().unwrap().len(), 80);

        cfg.detection.classes = Some(vec!["truck".into(), "car".into()]);
        assert_eq!(cfg.detection.kept_classes().unwrap(), vec![(2, "car"), (7, "truck")]);

        cfg.detection.classes = Some(vec!["car".into(), "camion".into()]);
        cfg.detection.labels.push("car".into());
        let errors = errors_of(&cfg);
        assert!(errors.iter().any(|e| e.contains("camion")), "{errors:?}");
        assert!(errors.iter().any(|e| e.contains("'car' está repetida")), "{errors:?}");
    }

    #[test]
    fn family_must_match_the_compiled_one() {
        let mut cfg = valid_config("family");
        cfg.detection.family = Some(crate::features::job::domain::job_config::ModelFamily::Rfdetr);
        assert_eq!(errors_of(&cfg).len(), 1);
        cfg.detection.family = Some(crate::features::job::domain::job_config::ModelFamily::Yolo11);
        assert!(errors_of(&cfg).is_empty());
    }

    #[test]
    fn cuda_device_requires_cuda_build() {
        let mut cfg = valid_config("cuda");
        cfg.detection.runtime.device = Device::Cuda;
        assert_eq!(errors_on(&cfg, &platform(false)).len(), 1);
        assert!(errors_on(&cfg, &platform(true)).is_empty());
    }

    #[test]
    fn gpu_preprocess_needs_a_gpu_backend_and_no_host_outputs() {
        let mut cfg = valid_config("gpu");
        cfg.detection.gpu_preprocess = true;
        cfg.detection.runtime.device = Device::Cuda;
        assert!(errors_on(&cfg, &platform(true)).is_empty());
        assert_eq!(errors_on(&cfg, &platform(false)).len(), 2, "sin GPU ni CUDA");
        cfg.output.video.enabled = true;
        cfg.detection.runtime.device_id = 1;
        assert_eq!(errors_on(&cfg, &platform(true)).len(), 2, "video etiquetado y otro dispositivo");
    }

    #[test]
    fn existing_video_output_requires_overwrite() {
        let mut cfg = valid_config("overwrite");
        cfg.output.video.enabled = true;
        let out = output_path(&cfg, &cfg.input.path, VIDEO_EXT).unwrap();
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(&out, b"").unwrap();
        assert_eq!(errors_of(&cfg).len(), 1);
        cfg.output.overwrite = true;
        assert!(errors_of(&cfg).is_empty());
    }

    #[test]
    fn folder_with_videos_is_valid_and_empty_folder_is_not() {
        let mut cfg = valid_config("folder");
        let dir = cfg.input.path.parent().unwrap().join("videos");
        std::fs::create_dir_all(&dir).unwrap();
        cfg.input.path = dir.clone();
        assert_eq!(errors_of(&cfg).len(), 1, "carpeta vacía");
        std::fs::write(dir.join("uno.mp4"), b"").unwrap();
        assert!(errors_of(&cfg).is_empty());
    }

    #[test]
    fn duplicated_output_names_are_rejected() {
        let mut cfg = valid_config("dup");
        let dir = cfg.input.path.parent().unwrap().join("dup_videos");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("cam.mp4"), b"").unwrap();
        std::fs::write(dir.join("sub/cam.mp4"), b"").unwrap();
        cfg.input.path = dir;
        cfg.input.recursive = true;
        cfg.output.video.enabled = true;
        let errors = errors_of(&cfg);
        assert!(errors.iter().any(|e| e.contains("misma salida")), "{errors:#?}");
    }
}
