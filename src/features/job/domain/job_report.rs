use std::path::PathBuf;

use serde::Serialize;

use crate::features::job::domain::job_config::JobConfig;
use crate::shared::domain::video_info::VideoInfo;

/// Resultado de un job sobre una carpeta: se guarda como `job_report.json` en `output.dir`.
#[derive(Debug, Clone, Serialize)]
pub struct JobReport {
    pub started_at: String,
    pub finished_at: String,
    pub lib_version: &'static str,
    pub completed: usize,
    pub failed: usize,
    /// Videos que no se procesaron porque `on_error: stop` detuvo el job.
    pub skipped: usize,
    pub videos: Vec<VideoReport>,
    /// Configuración final combinada, para poder repetir el job.
    pub config: JobConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct VideoReport {
    pub input: PathBuf,
    pub status: VideoStatus,
    pub error: Option<String>,
    pub info: Option<VideoInfo>,
    pub frames: u64,
    /// Tiempo real de procesamiento, en segundos.
    pub elapsed_s: f64,
    pub outputs: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoStatus {
    Completed,
    Failed,
}
