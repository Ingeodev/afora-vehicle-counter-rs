use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use serde_json::Value;

use afora_core::core::afora_error::AforaError;
use afora_core::features::job::application::job_config_loader::{
    ConfigOverride, load_job_config, parse_override,
};
use afora_core::features::job::application::job_config_validation::validate_job_config;
use afora_core::features::job::application::job_runner::{JOB_REPORT_FILE, JobRunner};
use afora_core::features::job::domain::job_report::{JobReport, VideoStatus};
use afora_core::features::job::domain::job_config::JobConfig;

/// Aforador: detección y tracking de vehículos sobre video.
#[derive(Parser)]
#[command(name = "afora-cli", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Procesa según la configuración.
    Run(JobArgs),
    /// Valida la configuración sin procesar y muestra la configuración final combinada.
    Validate(JobArgs),
}

/// Precedencia: valores por defecto, luego --config, luego los atajos y por último --set.
#[derive(Args)]
struct JobArgs {
    /// Archivo de configuración (YAML, o JSON si termina en .json).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Atajo de input.path.
    #[arg(long)]
    input: Option<PathBuf>,
    /// Atajo de output.dir.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Atajo de detection.model.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Atajo de tracking.algorithm.
    #[arg(long)]
    tracker: Option<String>,
    /// Atajo de output.video.enabled=true.
    #[arg(long)]
    video: bool,
    /// Atajo de profiling.enabled=true.
    #[arg(long)]
    profile: bool,
    /// Atajo de profiling.description.
    #[arg(long)]
    profile_desc: Option<String>,
    /// Atajo de profiling.start_frame.
    #[arg(long)]
    profile_start: Option<u64>,
    /// Renombra una columna del histórico de profiling, como viejo=nuevo. Se puede repetir.
    #[arg(long = "profile-rename", value_name = "VIEJO=NUEVO")]
    profile_renames: Vec<String>,
    /// Cambio puntual, por ejemplo --set detection.batch_size=8. Se puede repetir.
    #[arg(long = "set", value_name = "CLAVE=VALOR")]
    sets: Vec<String>,
}

impl JobArgs {
    fn load(&self) -> Result<JobConfig, AforaError> {
        let path = |p: &PathBuf| Value::from(p.to_string_lossy().into_owned());
        // Los atajos se insertan como texto sin interpretar, para que una ruta como "123" no
        // se lea como número; --set sí interpreta su valor como YAML.
        let renames = (!self.profile_renames.is_empty())
            .then(|| Value::Array(self.profile_renames.iter().cloned().map(Value::from).collect()));
        let shortcuts: [(&str, Option<Value>); 9] = [
            ("input.path", self.input.as_ref().map(path)),
            ("output.dir", self.output.as_ref().map(path)),
            ("detection.model", self.model.as_ref().map(path)),
            ("tracking.algorithm", self.tracker.clone().map(Value::from)),
            ("output.video.enabled", self.video.then_some(Value::from(true))),
            ("profiling.enabled", self.profile.then_some(Value::from(true))),
            ("profiling.description", self.profile_desc.clone().map(Value::from)),
            ("profiling.start_frame", self.profile_start.map(Value::from)),
            ("profiling.renames", renames),
        ];

        let mut overrides: Vec<ConfigOverride> = shortcuts
            .into_iter()
            .filter_map(|(key, value)| value.map(|v| (key.to_string(), v)))
            .collect();
        for raw in &self.sets {
            overrides.push(parse_override(raw)?);
        }

        load_job_config(self.config.as_deref(), &overrides)
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Run(args) => args
            .load()
            .and_then(|cfg| JobRunner::new(cfg, afora_cli::platform()))
            .map(|runner| {
                let name = args.config.as_deref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned());
                runner.with_config_name(name.unwrap_or_default())
            })
            .and_then(|runner| runner.run())
            .and_then(|report| {
                print_summary(&report);
                if report.failed > 0 {
                    Err(AforaError::MediaError(format!("{} video(s) fallaron", report.failed)))
                } else {
                    Ok(())
                }
            }),
        Command::Validate(args) => args.load().and_then(|cfg| {
            validate_job_config(&cfg, &afora_cli::platform())?;
            let yaml = serde_yaml::to_string(&cfg)
                .map_err(|e| AforaError::ConfigurationError(e.to_string()))?;
            println!("# Configuración válida\n{yaml}");
            Ok(())
        }),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_summary(report: &JobReport) {
    for video in &report.videos {
        match video.status {
            VideoStatus::Completed => eprintln!(
                "OK    {} ({} frames, {:.1} s)",
                video.input.display(),
                video.frames,
                video.elapsed_s
            ),
            VideoStatus::Failed => eprintln!(
                "FALLÓ {}: {}",
                video.input.display(),
                video.error.as_deref().unwrap_or("error desconocido")
            ),
        }
        for warning in &video.warnings {
            eprintln!("      aviso: {warning}");
        }
        if let Some(p) = &video.profiling {
            eprintln!(
                "      profiling: {} frames a {:.2}x tiempo real en {}{}",
                p.frames,
                p.speed_x,
                p.run_dir.display(),
                if p.history_row { " (fila agregada al histórico)" } else { " (sin descripción: no se agregó fila al histórico)" }
            );
        }
    }
    eprintln!(
        "{} completados, {} fallidos, {} sin procesar",
        report.completed, report.failed, report.skipped
    );
    if report.config.input.path.is_dir() {
        eprintln!("reporte: {}", report.config.output.dir.join(JOB_REPORT_FILE).display());
    }
}
