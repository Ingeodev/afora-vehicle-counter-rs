use crate::core::afora_error::AforaError;
use crate::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
use crate::features::detector::ports::inference_runtime::{
    CpuOptions, CudaOptions, InferenceRuntimeConfig, RuntimeOptions,
};
use crate::features::detector::ports::postprocessor::PostprocessorConfig;
use crate::features::detector::ports::preprocessor::PreprocessorConfig;
use crate::features::job::application::job_config_validation::{
    oc_sort_params, validate_job_config, video_output_path,
};
use crate::features::job::domain::job_config::{Device, JobConfig, PipelineMode};
use crate::features::media_source::media_source_factory::MediaSourceChoice;
use crate::features::pipeline::domain::pipeline_config::ExecutionMode;
use crate::features::pipeline::pipeline_builder::PipelineBuilder;
use crate::features::tracker::tracker_factory::TrackerChoice;
use crate::features::tracking_suscribers::tracking_subscriber_factory::TrackerSubscriberChoice;
use crate::shared::utilities::get_video_props::get_video_properties;

/// Procesa el video del job: valida, arma el pipeline desde la configuración y lo ejecuta.
/// shortcut: un solo video y el Detector se crea por llamada; la fase 3 lo convierte en
/// JobRunner (carpetas, Detector reutilizado y job_report.json).
pub fn run_job(cfg: &JobConfig) -> Result<(), AforaError> {
    validate_job_config(cfg)?;

    std::fs::create_dir_all(&cfg.output.dir).map_err(|e| {
        AforaError::ConfigurationError(format!("no se pudo crear {}: {e}", cfg.output.dir.display()))
    })?;

    if cfg.profiling.enabled {
        crate::shared::stacktrace::init(None);
    }

    let result = build_and_run(cfg);

    if cfg.profiling.enabled {
        let csv = cfg.profiling.output_dir.join("stacktrace.csv");
        std::fs::create_dir_all(&cfg.profiling.output_dir)
            .and_then(|_| crate::shared::stacktrace::flush_csv(&csv.to_string_lossy()))
            .map_err(|e| AforaError::ConfigurationError(format!(
                "no se pudo escribir {}: {e}", csv.display()
            )))?;
    }

    result
}

fn build_and_run(cfg: &JobConfig) -> Result<(), AforaError> {
    let det = &cfg.detection;
    let rt = &det.runtime;
    let tracker = oc_sort_params(cfg).map_err(|e| AforaError::InvalidConfig(vec![e]))?;

    let mut builder = PipelineBuilder::new();
    builder
        .set_execution_mode(match cfg.pipeline.mode {
            PipelineMode::Sequential => ExecutionMode::Sequential,
            PipelineMode::Staged => {
                return Err(AforaError::InvalidConfig(vec!["pipeline.mode: 'staged' no disponible".into()]));
            }
        })
        .set_media_source(MediaSourceChoice::Video { path: cfg.input.path.clone(), max_frames: None })?
        .set_runtime(InferenceRuntimeConfig {
            model_path: det.model.clone(),
            options: RuntimeOptions {
                cpu: CpuOptions { num_threads: rt.threads },
                cuda: (rt.device == Device::Cuda).then_some(CudaOptions {
                    device_id: rt.device_id,
                    allow_cpu_fallback: rt.allow_cpu_fallback,
                }),
            },
        })
        .set_preprocessor_config(PreprocessorConfig::new(PreprocessFallbackPolicy::Error(
            "Error en preprocesamiento".to_string(),
        )))
        .set_postprocessor_config(PostprocessorConfig {
            input_side: det.input_size,
            batch_size: det.batch_size,
            conf_threshold: det.conf_threshold,
            nms_iou_threshold: det.nms_iou,
        })
        .set_tracker_config(TrackerChoice::OcSort {
            max_age: tracker.max_age,
            min_hits: tracker.min_hits,
            iou_threshold: tracker.iou_threshold,
            delta_t: tracker.delta_t,
            inertia: tracker.inertia,
        })?
        .add_subscriber(TrackerSubscriberChoice::Logger);

    if cfg.output.video.enabled {
        let props = get_video_properties(&cfg.input.path).map_err(|e| {
            AforaError::MediaError(format!("{}: {e}", cfg.input.path.display()))
        })?;
        let output_path = video_output_path(cfg).ok_or_else(|| {
            AforaError::InvalidConfig(vec!["input.path: no tiene nombre de archivo".into()])
        })?;
        builder.add_subscriber(TrackerSubscriberChoice::VideoWriter {
            output_path,
            width: props.width,
            height: props.height,
            fps: props.fps,
            crf: cfg.output.video.crf,
        });
    }

    builder.build()?.run()
}
