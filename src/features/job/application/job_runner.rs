use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
use crate::features::detector::ports::inference_runtime::{
    CpuOptions, CudaOptions, InferenceRuntimeConfig, RuntimeOptions,
};
use crate::features::detector::ports::postprocessor::PostprocessorConfig;
use crate::features::detector::ports::preprocessor::PreprocessorConfig;
use crate::features::job::application::job_config_validation::{
    VIDEO_EXT, job_videos, output_path, tracker_params, validate_job_config,
};
use crate::features::job::domain::job_config::{Device, JobConfig, OnError, PipelineMode};
use crate::features::job::domain::job_report::{JobReport, VideoReport, VideoStatus};
use crate::features::media_source::media_source_factory::MediaSourceChoice;
use crate::features::pipeline::domain::pipeline_config::ExecutionMode;
use crate::features::pipeline::pipeline_builder::PipelineBuilder;
use crate::features::tracker::tracker_factory::TrackerChoice;
use crate::features::tracking_suscribers::tracking_subscriber_factory::TrackerSubscriberChoice;
use crate::shared::utilities::video_probe::probe_video;

pub const JOB_REPORT_FILE: &str = "job_report.json";

/// Ejecuta un job: un video o una carpeta. Carga el modelo una sola vez y lo reutiliza;
/// por cada video crea una fuente, un tracker y suscriptores nuevos.
pub struct JobRunner {
    cfg: JobConfig,
    /// Datos de la ejecución que van a cada `.aftrk`; el hash del modelo se calcula una vez.
    #[cfg(feature = "aftrk")]
    run_info: aftrk::RunInfo,
}

impl JobRunner {
    /// Valida la configuración completa antes de abrir ningún video ni cargar el modelo.
    pub fn new(cfg: JobConfig) -> Result<Self, AforaError> {
        validate_job_config(&cfg)?;
        #[cfg(feature = "aftrk")]
        let run_info = run_info(&cfg)?;
        Ok(Self {
            cfg,
            #[cfg(feature = "aftrk")]
            run_info,
        })
    }

    /// Procesa todos los videos. Un video que falla queda en el reporte y, con
    /// `on_error: continue`, no detiene los demás. Solo devuelve `Err` si el job no pudo
    /// empezar (modelo, carpeta de salida) o no pudo escribir su reporte.
    pub fn run(&self) -> Result<JobReport, AforaError> {
        let cfg = &self.cfg;
        let started_at = SystemTime::now();
        let videos = job_videos(cfg)?;

        std::fs::create_dir_all(&cfg.output.dir).map_err(|e| {
            AforaError::ConfigurationError(format!("no se pudo crear {}: {e}", cfg.output.dir.display()))
        })?;
        if cfg.profiling.enabled {
            crate::shared::stacktrace::init(None);
        }

        let mut detector = self.build_detector()?;
        let mut reports = Vec::with_capacity(videos.len());

        for video in &videos {
            let report = self.process_video(&mut detector, video);
            let stop = report.status == VideoStatus::Failed && cfg.on_error == OnError::Stop;
            reports.push(report);
            if stop {
                break;
            }
        }

        if cfg.profiling.enabled {
            self.flush_profiling()?;
        }

        let completed = reports.iter().filter(|r| r.status == VideoStatus::Completed).count();
        let report = JobReport {
            started_at: humantime::format_rfc3339_seconds(started_at).to_string(),
            finished_at: humantime::format_rfc3339_seconds(SystemTime::now()).to_string(),
            lib_version: env!("CARGO_PKG_VERSION"),
            completed,
            failed: reports.len() - completed,
            skipped: videos.len() - reports.len(),
            videos: reports,
            config: cfg.clone(),
        };

        if cfg.input.path.is_dir() {
            write_report(&report, &cfg.output.dir.join(JOB_REPORT_FILE))?;
        }
        Ok(report)
    }

    fn build_detector(&self) -> Result<Detector, AforaError> {
        let det = &self.cfg.detection;
        let rt = &det.runtime;
        let mut detector = Detector::new(
            PreprocessorConfig::new(PreprocessFallbackPolicy::Error(
                "Error en preprocesamiento".to_string(),
            )),
            InferenceRuntimeConfig {
                model_path: det.model.clone(),
                options: RuntimeOptions {
                    cpu: CpuOptions { num_threads: rt.threads },
                    cuda: (rt.device == Device::Cuda).then_some(CudaOptions {
                        device_id: rt.device_id,
                        allow_cpu_fallback: rt.allow_cpu_fallback,
                    }),
                },
            },
            PostprocessorConfig {
                input_side: det.input_size,
                batch_size: det.batch_size,
                conf_threshold: det.conf_threshold,
                nms_iou_threshold: det.nms_iou,
            },
        )?;
        detector.set_kept_classes(Some(kept_classes(&self.cfg)?.into_iter().map(|(id, _)| id).collect()));
        Ok(detector)
    }

    fn process_video(&self, detector: &mut Detector, video: &Path) -> VideoReport {
        let started = Instant::now();
        let mut report = VideoReport {
            input: video.to_path_buf(),
            status: VideoStatus::Failed,
            error: None,
            info: None,
            frames: 0,
            elapsed_s: 0.0,
            outputs: vec![],
            warnings: vec![],
        };

        match self.run_pipeline(detector, video, &mut report) {
            Ok(()) => report.status = VideoStatus::Completed,
            Err(e) => report.error = Some(e.to_string()),
        }
        report.elapsed_s = started.elapsed().as_secs_f64();
        report
    }

    fn run_pipeline(
        &self,
        detector: &mut Detector,
        video: &Path,
        report: &mut VideoReport,
    ) -> Result<(), AforaError> {
        let cfg = &self.cfg;
        let info = probe_video(video)?;
        let fps = info.fps_rounded();
        let (width, height) = (info.width, info.height);
        report.info = Some(info.clone());

        let tracker = TrackerChoice {
            params: tracker_params(cfg).map_err(|e| AforaError::InvalidConfig(vec![e]))?,
            frame_rate: fps,
            rois: cfg.tracking.rois.clone().unwrap_or_default(),
        };

        let mut builder = PipelineBuilder::new();
        builder
            .set_execution_mode(match cfg.pipeline.mode {
                PipelineMode::Sequential => ExecutionMode::Sequential,
                PipelineMode::Staged => {
                    return Err(AforaError::InvalidConfig(vec!["pipeline.mode: 'staged' no disponible".into()]));
                }
            })
            .set_media_source(MediaSourceChoice::Video { path: video.to_path_buf(), max_frames: None })?
            .set_detector(detector)
            .set_video_info(info)
            .set_channel_capacity(cfg.pipeline.channel_capacity)
            .set_tracker_config(tracker)?
            .add_subscriber(TrackerSubscriberChoice::Logger);

        if cfg.output.video.enabled {
            let output_path = output_path(cfg, video, VIDEO_EXT).ok_or_else(|| {
                AforaError::MediaError(format!("{}: no tiene nombre de archivo", video.display()))
            })?;
            // shortcut: el video etiquetado usa fps entero; con fps variable su duración
            // puede diferir del original. Los tiempos del análisis salen del PTS, no de aquí.
            builder.add_subscriber(TrackerSubscriberChoice::VideoWriter {
                output_path: output_path.clone(),
                width,
                height,
                fps,
                crf: cfg.output.video.crf,
            });
            report.outputs.push(output_path);
        }

        #[cfg(feature = "aftrk")]
        {
            let (path, aftrk) = self.aftrk_config(video)?;
            builder.add_subscriber(TrackerSubscriberChoice::Aftrk(Box::new(aftrk)));
            report.outputs.push(path);
        }

        let summary = builder.build()?.run()?;
        report.frames = summary.frames;
        report.warnings = summary.warnings;
        Ok(())
    }

    #[cfg(feature = "aftrk")]
    fn aftrk_config(
        &self,
        video: &Path,
    ) -> Result<(PathBuf, crate::features::tracking_suscribers::adapters::aftrk_writer_subscriber::AftrkWriterConfig), AforaError> {
        use crate::features::job::application::job_config_validation::AFTRK_EXT;
        use crate::features::tracking_suscribers::adapters::aftrk_writer_subscriber::AftrkWriterConfig;

        let cfg = &self.cfg;
        let no_name = || AforaError::MediaError(format!("{}: no tiene nombre de archivo", video.display()));
        let path = output_path(cfg, video, AFTRK_EXT).ok_or_else(no_name)?;
        let size = std::fs::metadata(video)
            .map_err(|e| AforaError::MediaError(format!("{}: {e}", video.display())))?
            .len();
        let aftrk = AftrkWriterConfig {
            path: path.clone(),
            overwrite: cfg.output.overwrite,
            // labels tiene a lo sumo 256 clases (validado), así que el id cabe en u8.
            classes: kept_classes(cfg)?.into_iter().map(|(id, n)| (id as u8, n.to_string())).collect(),
            run: self.run_info.clone(),
            video_file_name: video.file_name().ok_or_else(no_name)?.to_string_lossy().into_owned(),
            video_size_bytes: size as i64,
            partial_every_us: (cfg.output.partial.every_video_s * 1e6) as i64,
            partial_max_points: cfg.output.partial.max_points,
        };
        Ok((path, aftrk))
    }

    fn flush_profiling(&self) -> Result<(), AforaError> {
        let dir = &self.cfg.profiling.output_dir;
        let csv = dir.join("stacktrace.csv");
        std::fs::create_dir_all(dir)
            .and_then(|_| crate::shared::stacktrace::flush_csv(&csv.to_string_lossy()))
            .map_err(|e| AforaError::ConfigurationError(format!("no se pudo escribir {}: {e}", csv.display())))
    }
}

fn kept_classes(cfg: &JobConfig) -> Result<Vec<(u32, &str)>, AforaError> {
    cfg.detection.kept_classes().map_err(|unknown| {
        AforaError::InvalidConfig(vec![format!("detection.classes: clases que no están en detection.labels: {}", unknown.join(", "))])
    })
}

#[cfg(feature = "aftrk")]
fn run_info(cfg: &JobConfig) -> Result<aftrk::RunInfo, AforaError> {
    use crate::shared::utilities::video_probe::sha256_file;

    let model = &cfg.detection.model;
    let provider = if cfg!(feature = "rk3588") {
        "rknn"
    } else if cfg.detection.runtime.device == Device::Cuda {
        "onnx-cuda"
    } else {
        "onnx-cpu"
    };
    Ok(aftrk::RunInfo {
        started_at: humantime::format_rfc3339_seconds(SystemTime::now()).to_string(),
        config_json: serde_json::to_string(cfg)
            .map_err(|e| AforaError::ConfigurationError(format!("no se pudo serializar la configuración: {e}")))?,
        lib_version: env!("CARGO_PKG_VERSION").to_string(),
        model_name: model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        model_sha256: sha256_file(model)?,
        tracker: serde_json::to_value(cfg.tracking.algorithm)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        provider: provider.to_string(),
    })
}

/// Escribe a un temporal y lo renombra, para no dejar un reporte a medias si el proceso muere.
fn write_report(report: &JobReport, path: &Path) -> Result<(), AforaError> {
    let err = |e: String| AforaError::ConfigurationError(format!("no se pudo escribir {}: {e}", path.display()));
    let json = serde_json::to_string_pretty(report).map_err(|e| err(e.to_string()))?;
    let tmp: PathBuf = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| err(e.to_string()))
}
