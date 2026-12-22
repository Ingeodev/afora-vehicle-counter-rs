use std::path::PathBuf;

use crate::core::afora_error::AforaError;
use crate::features::detector::adapters::postprocessor_adapters::COMPILED_FAMILY;
use crate::features::detector::adapters::runtime_adapters::COMPILED_BACKEND;
use crate::features::job::domain::job_config::{
    Device, JobConfig, OcSortParams, PipelineMode, RuntimeKind, TrackerAlgorithm,
};

/// Revisa la configuración completa y devuelve todos los problemas juntos, para que
/// un error de escritura no se descubra recién después de procesar el primer video.
pub fn validate_job_config(cfg: &JobConfig) -> Result<(), AforaError> {
    let mut errors = Vec::new();

    if cfg.version != 1 {
        errors.push(format!("version: {} no soportada (solo 1)", cfg.version));
    }

    // input
    let input = &cfg.input.path;
    if input.is_dir() {
        errors.push(format!(
            "input.path: {} es una carpeta; el procesamiento de carpetas llega en la fase 3",
            input.display()
        ));
    } else if !input.is_file() {
        errors.push(format!("input.path: {} no existe", input.display()));
    }

    // output
    if cfg.output.dir.is_file() {
        errors.push(format!("output.dir: {} es un archivo, no una carpeta", cfg.output.dir.display()));
    }
    if cfg.output.video.enabled {
        if cfg.output.video.crf > 51 {
            errors.push(format!("output.video.crf: {} fuera de rango (0 a 51)", cfg.output.video.crf));
        }
        if let Some(path) = video_output_path(cfg)
            && path.exists()
            && !cfg.output.overwrite
        {
            errors.push(format!(
                "output: {} ya existe; usa output.overwrite: true para reemplazarlo",
                path.display()
            ));
        }
    }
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
    if let Some(family) = det.family
        && family.feature_name() != COMPILED_FAMILY
    {
        errors.push(format!(
            "detection.family: '{}' no es la familia compilada en este binario ('{COMPILED_FAMILY}')",
            family.feature_name()
        ));
    }
    validate_runtime(cfg, &mut errors);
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
    if det.classes.as_ref().is_some_and(|c| c.is_empty()) {
        errors.push("detection.classes: la lista está vacía; omítela para conservar todas".into());
    }

    // tracking
    match oc_sort_params(cfg) {
        Ok(params) => {
            if params.max_age == 0 {
                errors.push("tracking.params.max_age: debe ser al menos 1".into());
            }
            if !(params.iou_threshold > 0.0 && params.iou_threshold <= 1.0) {
                errors.push(format!("tracking.params.iou_threshold: {} fuera de rango (0, 1]", params.iou_threshold));
            }
            if !(0.0..=1.0).contains(&params.inertia) {
                errors.push(format!("tracking.params.inertia: {} fuera de rango [0, 1]", params.inertia));
            }
        }
        Err(e) => errors.push(e),
    }

    // pipeline
    if cfg.pipeline.mode == PipelineMode::Staged {
        errors.push("pipeline.mode: 'staged' llega en la fase 8; usa 'sequential'".into());
    }
    if cfg.pipeline.channel_capacity == 0 {
        errors.push("pipeline.channel_capacity: debe ser al menos 1".into());
    }

    if errors.is_empty() { Ok(()) } else { Err(AforaError::InvalidConfig(errors)) }
}

fn validate_runtime(cfg: &JobConfig, errors: &mut Vec<String>) {
    let rt = &cfg.detection.runtime;
    match rt.kind {
        Some(RuntimeKind::Onnx) if COMPILED_BACKEND == "rk3588" => errors.push(
            "detection.runtime.kind: 'onnx' no está compilado en este binario (backend rk3588)".into(),
        ),
        Some(RuntimeKind::Rknn) if COMPILED_BACKEND != "rk3588" => errors.push(format!(
            "detection.runtime.kind: 'rknn' requiere compilar con la feature rk3588 (backend actual: {COMPILED_BACKEND})"
        )),
        _ => {}
    }
    if rt.device == Device::Cuda && COMPILED_BACKEND != "cuda" {
        errors.push(format!(
            "detection.runtime.device: 'cuda' requiere compilar con la feature cuda (backend actual: {COMPILED_BACKEND})"
        ));
    }
    if rt.threads == 0 {
        errors.push("detection.runtime.threads: debe ser al menos 1".into());
    }
    if rt.device_id < 0 {
        errors.push("detection.runtime.device_id: no puede ser negativo".into());
    }
}

/// Parámetros de OC-SORT leídos de `tracking.params`, con sus valores por defecto.
pub fn oc_sort_params(cfg: &JobConfig) -> Result<OcSortParams, String> {
    match cfg.tracking.algorithm {
        TrackerAlgorithm::OcSort => {
            serde_path_to_error::deserialize::<_, OcSortParams>(cfg.tracking.params.clone())
                .map_err(|e| format!("tracking.params ({}): {}", e.path(), e.inner()))
        }
    }
}

/// Ruta del video etiquetado: misma base que el video de entrada, dentro de `output.dir`.
pub fn video_output_path(cfg: &JobConfig) -> Option<PathBuf> {
    let stem = cfg.input.path.file_stem()?;
    let mut name = stem.to_os_string();
    name.push(".mp4");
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

    fn errors_of(cfg: &JobConfig) -> Vec<String> {
        match validate_job_config(cfg) {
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
        cfg.pipeline.mode = PipelineMode::Staged;
        let errors = errors_of(&cfg);
        assert_eq!(errors.len(), 5, "{errors:#?}");
    }

    #[test]
    fn unknown_tracking_param_is_an_error() {
        let mut cfg = valid_config("params");
        cfg.tracking.params = serde_json::json!({ "track_thresh": 0.6 });
        let errors = errors_of(&cfg);
        assert!(errors.iter().any(|e| e.contains("track_thresh")), "{errors:#?}");
    }

    #[test]
    fn family_must_match_the_compiled_one() {
        let mut cfg = valid_config("family");
        cfg.detection.family = Some(crate::features::job::domain::job_config::ModelFamily::Rfdetr);
        let rfdetr_compiled = COMPILED_FAMILY == "rfdetr";
        assert_eq!(errors_of(&cfg).is_empty(), rfdetr_compiled);
    }

    #[test]
    fn cuda_device_requires_cuda_build() {
        let mut cfg = valid_config("cuda");
        cfg.detection.runtime.device = Device::Cuda;
        assert_eq!(errors_of(&cfg).is_empty(), COMPILED_BACKEND == "cuda");
    }

    #[test]
    fn existing_video_output_requires_overwrite() {
        let mut cfg = valid_config("overwrite");
        cfg.output.video.enabled = true;
        let out = video_output_path(&cfg).unwrap();
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(&out, b"").unwrap();
        assert_eq!(errors_of(&cfg).len(), 1);
        cfg.output.overwrite = true;
        assert!(errors_of(&cfg).is_empty());
    }
}
