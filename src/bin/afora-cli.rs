use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use serde_json::Value;

use afora_vc::core::afora_error::AforaError;
use afora_vc::features::job::application::job_config_loader::{
    ConfigOverride, load_job_config, parse_override,
};
use afora_vc::features::job::application::job_config_validation::validate_job_config;
use afora_vc::features::job::application::job_runner::run_job;
use afora_vc::features::job::domain::job_config::JobConfig;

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
    /// Cambio puntual, por ejemplo --set detection.batch_size=8. Se puede repetir.
    #[arg(long = "set", value_name = "CLAVE=VALOR")]
    sets: Vec<String>,
}

impl JobArgs {
    fn load(&self) -> Result<JobConfig, AforaError> {
        let path = |p: &PathBuf| Value::from(p.to_string_lossy().into_owned());
        // Los atajos se insertan como texto sin interpretar, para que una ruta como "123" no
        // se lea como número; --set sí interpreta su valor como YAML.
        let shortcuts: [(&str, Option<Value>); 7] = [
            ("input.path", self.input.as_ref().map(path)),
            ("output.dir", self.output.as_ref().map(path)),
            ("detection.model", self.model.as_ref().map(path)),
            ("tracking.algorithm", self.tracker.clone().map(Value::from)),
            ("output.video.enabled", self.video.then_some(Value::from(true))),
            ("profiling.enabled", self.profile.then_some(Value::from(true))),
            ("profiling.description", self.profile_desc.clone().map(Value::from)),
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
        Command::Run(args) => args.load().and_then(|cfg| run_job(&cfg)),
        Command::Validate(args) => args.load().and_then(|cfg| {
            validate_job_config(&cfg)?;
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
