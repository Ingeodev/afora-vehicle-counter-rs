use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
use crate::features::detector::ports::inference_runtime::{
    CpuOptions, CudaOptions, TensorRtOptions, InferenceRuntimeConfig, RuntimeOptions,
};
use crate::features::detector::ports::postprocessor::PostprocessorConfig;
use crate::features::detector::ports::preprocessor::PreprocessorConfig;
use crate::features::job::application::job_config_validation::{
    VIDEO_EXT, job_videos, output_path, tracker_params, validate_job_config,
};
use crate::features::job::domain::job_config::{Device, JobConfig, OnError, PipelineMode};
use crate::features::job::domain::job_report::{JobReport, VideoReport, VideoStatus};
use crate::features::job::domain::platform::Platform;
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
    platform: Platform,
    /// Con `detection.gpu_preprocess`, quien deja los frames de NVDEC en la GPU.
    device_frames: Option<std::sync::Arc<dyn crate::features::media_source::domain::device_frames::DeviceFrameMapper>>,
    /// Nombre del archivo de configuración, para el profiling.
    config_name: String,
    /// Datos de la ejecución que van a cada `.aftrk`; el hash del modelo se calcula una vez.
    #[cfg(feature = "aftrk")]
    run_info: aftrk::RunInfo,
}

impl JobRunner {
    /// Valida la configuración completa antes de abrir ningún video ni cargar el modelo.
    pub fn new(cfg: JobConfig, platform: Platform) -> Result<Self, AforaError> {
        validate_job_config(&cfg, &platform)?;
        #[cfg(feature = "aftrk")]
        let run_info = run_info(&cfg, &platform)?;
        let device_frames = match cfg.detection.gpu_preprocess {
            true => Some(platform.backend.device_frames()?),
            false => None,
        };
        Ok(Self {
            cfg,
            platform,
            device_frames,
            config_name: String::new(),
            #[cfg(feature = "aftrk")]
            run_info,
        })
    }

    /// Nombre de la configuración (por ejemplo el archivo sin extensión); va al histórico de profiling.
    pub fn with_config_name(mut self, name: impl Into<String>) -> Self {
        self.config_name = name.into();
        self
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
        #[cfg(feature = "profiling")]
        if cfg.profiling.enabled {
            // Nombres legibles en la línea de tiempo; si el pool global ya existe, se deja como está.
            let _ = rayon::ThreadPoolBuilder::new()
                .thread_name(|i| format!("preprocess-rayon-{i}"))
                .build_global();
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
            self.platform.backend.as_ref(),
            self.platform.family.clone(),
            PreprocessorConfig {
                filter: det.resize_filter,
                on_device: det.gpu_preprocess,
                ..PreprocessorConfig::new(PreprocessFallbackPolicy::Error("Error en preprocesamiento".to_string()))
            },
            InferenceRuntimeConfig {
                model_path: det.model.clone(),
                options: RuntimeOptions {
                    cpu: CpuOptions { num_threads: rt.threads },
                    cuda: (rt.device == Device::Cuda).then(|| CudaOptions {
                        device_id: rt.device_id,
                        allow_cpu_fallback: rt.allow_cpu_fallback,
                        tensorrt: rt.tensorrt.as_ref().map(|trt| TensorRtOptions {
                            fp16: trt.fp16,
                            cache_dir: trt.cache_dir.clone().unwrap_or_else(|| {
                                det.model.parent().unwrap_or(Path::new(".")).join("trt_cache")
                            }),
                            max_batch: det.batch_size,
                        }),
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
            profiling: None,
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
        #[cfg_attr(not(feature = "profiling"), allow(unused_variables))]
        let fps_fraction = info.fps;
        let (width, height) = (info.width, info.height);
        report.info = Some(info.clone());

        let tracker = TrackerChoice {
            params: tracker_params(cfg).map_err(|e| AforaError::InvalidConfig(vec![e]))?,
            frame_rate: fps,
            rois: cfg.tracking.rois.clone().unwrap_or_default(),
        };

        // Con profiling se procesan el calentamiento, la muestra de 5 lotes y 2 lotes más,
        // para que en el pipeline por etapas ninguna etapa se vacíe dentro de la muestra.
        let batch = cfg.detection.batch_size as u64;
        let sample_start = cfg.profiling.sample_start(batch as u32);
        let sample_end = sample_start + 5 * batch;
        let max_frames = cfg
            .profiling
            .enabled
            .then(|| i32::try_from(sample_end + 2 * batch).unwrap_or(i32::MAX));

        let mut builder = PipelineBuilder::new();
        builder
            .set_execution_mode(match cfg.pipeline.mode {
                PipelineMode::Sequential => ExecutionMode::Sequential,
                PipelineMode::Staged => ExecutionMode::Staged,
            })
            .set_media_source(MediaSourceChoice::Video {
                path: video.to_path_buf(),
                max_frames,
                // NVDEC solo si el backend lo declara (hoy CUDA); en los demás, FFmpeg en CPU.
                nvdec: cfg.input.nvdec && self.platform.backend.info().nvdec,
                frame_step: cfg.input.frame_step,
                decode_threads: cfg.input.decode_threads,
                device_frames: self.device_frames.clone(),
            })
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
                visualization: cfg.output.visualization.clone(),
                labels: cfg.detection.labels.clone(),
            });
            report.outputs.push(output_path);
        }

        #[cfg(feature = "aftrk")]
        {
            let (path, aftrk) = self.aftrk_config(video)?;
            builder.add_subscriber(TrackerSubscriberChoice::Aftrk(Box::new(aftrk)));
            report.outputs.push(path);
        }

        #[cfg(feature = "profiling")]
        if cfg.profiling.enabled {
            crate::shared::profiling::begin_sample(sample_start, sample_end);
        }
        #[cfg_attr(not(feature = "profiling"), allow(unused_variables))]
        let run_started = Instant::now();
        let result = builder.build().and_then(|mut p| p.run());
        #[cfg(feature = "profiling")]
        if cfg.profiling.enabled {
            let window_us = crate::shared::profiling::sample_window();
            let (events, threads) = crate::shared::profiling::end_sample();
            if let Ok(summary) = &result {
                let sample = SampleCounts {
                    start_frame: sample_start,
                    frames: summary.frames.min(sample_end).saturating_sub(sample_start),
                    frames_total: summary.frames,
                    elapsed_total_s: run_started.elapsed().as_secs_f64(),
                    fps: fps_fraction,
                    window_us,
                };
                report.profiling = Some(self.write_profiling(events, &threads, video, sample)?);
            }
        }
        let summary = result?;
        report.frames = summary.frames;
        report.warnings = summary.warnings;
        Ok(())
    }

    #[cfg(feature = "profiling")]
    fn write_profiling(
        &self,
        events: Vec<crate::shared::profiling::Event>,
        threads: &[(u32, String)],
        video: &Path,
        sample: SampleCounts,
    ) -> Result<crate::features::job::domain::job_report::ProfilingResult, AforaError> {
        use crate::shared::profiling::report::{SampleMeta, write_report};
        let cfg = &self.cfg;
        let rt = &cfg.detection.runtime;
        let stem = |p: &Path| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let meta = SampleMeta {
            description: cfg.profiling.description.clone(),
            config: self.config_name.clone(),
            backend: self.platform.backend.info().name.to_string(),
            family: self.platform.family.name().to_string(),
            model: cfg.detection.model.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            video: stem(video),
            batch: cfg.detection.batch_size,
            start_frame: sample.start_frame,
            fps: sample.fps,
            frames: sample.frames,
            frames_total: sample.frames_total,
            elapsed_total_s: sample.elapsed_total_s,
            gpu: if rt.device == Device::Cuda { format!("cuda:{}", rt.device_id) } else { "cpu".into() },
            renames: cfg.profiling.rename_pairs(),
            window_us: sample.window_us,
        };
        let r = write_report(events, threads, &meta, &cfg.profiling.output_dir).map_err(|e| {
            AforaError::OutputError(format!("profiling en {}: {e}", cfg.profiling.output_dir.display()))
        })?;
        Ok(crate::features::job::domain::job_report::ProfilingResult {
            run_dir: r.run_dir,
            frames: r.frames,
            speed_x: r.speed_x,
            history_row: r.history_row,
        })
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

}

fn kept_classes(cfg: &JobConfig) -> Result<Vec<(u32, &str)>, AforaError> {
    cfg.detection.kept_classes().map_err(|unknown| {
        AforaError::InvalidConfig(vec![format!("detection.classes: clases que no están en detection.labels: {}", unknown.join(", "))])
    })
}

#[cfg(feature = "aftrk")]
fn run_info(cfg: &JobConfig, platform: &Platform) -> Result<aftrk::RunInfo, AforaError> {
    use crate::shared::utilities::video_probe::sha256_file;

    let model = &cfg.detection.model;
    let provider = if platform.backend.info().engine == crate::features::detector::ports::backend::RuntimeEngine::Rknn {
        "rknn"
    } else if cfg.detection.runtime.device == Device::Cuda && cfg.detection.runtime.tensorrt.is_some() {
        "onnx-tensorrt"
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

/// Conteos de una muestra de profiling.
#[cfg(feature = "profiling")]
struct SampleCounts {
    start_frame: u64,
    frames: u64,
    frames_total: u64,
    elapsed_total_s: f64,
    fps: (i32, i32),
    window_us: Option<(u64, u64)>,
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
