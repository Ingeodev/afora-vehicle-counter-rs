use std::path::Path;

use serde_json::{Map, Value};

use crate::core::afora_error::AforaError;
use crate::features::job::domain::job_config::JobConfig;

/// Un cambio puntual sobre la configuración: ruta con puntos (`detection.batch_size`) y valor.
pub type ConfigOverride = (String, Value);

/// Arma el `JobConfig` con la precedencia del PLAN: valores por defecto, luego el archivo,
/// luego los cambios de la línea de comandos en el orden recibido.
/// No valida reglas de negocio: eso lo hace `validate_job_config`.
pub fn load_job_config(
    file: Option<&Path>,
    overrides: &[ConfigOverride],
) -> Result<JobConfig, AforaError> {
    let mut root = match file {
        Some(path) => read_config_file(path)?,
        None => Value::Object(Map::new()),
    };

    for (key, value) in overrides {
        set_path(&mut root, key, value.clone())?;
    }

    serde_path_to_error::deserialize::<_, JobConfig>(root).map_err(|err| {
        let path = err.path().to_string();
        let inner = err.into_inner();
        if path == "." {
            AforaError::InvalidConfig(vec![inner.to_string()])
        } else {
            AforaError::InvalidConfig(vec![format!("{path}: {inner}")])
        }
    })
}

/// Interpreta un `--set clave=valor`. El valor se lee como YAML, así `8` es número,
/// `true` booleano, `[a, b]` lista y `cuda` texto.
pub fn parse_override(raw: &str) -> Result<ConfigOverride, AforaError> {
    let (key, value) = raw.split_once('=').ok_or_else(|| {
        AforaError::InvalidArgument(format!("--set '{raw}': se esperaba clave=valor"))
    })?;
    let key = key.trim();
    if key.is_empty() || key.split('.').any(str::is_empty) {
        return Err(AforaError::InvalidArgument(format!("--set '{raw}': clave vacía o mal formada")));
    }
    let value = serde_yaml::from_str::<Value>(value)
        .map_err(|e| AforaError::InvalidArgument(format!("--set '{raw}': valor inválido: {e}")))?;
    Ok((key.to_string(), value))
}

fn read_config_file(path: &Path) -> Result<Value, AforaError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        AforaError::InvalidConfig(vec![format!("no se pudo leer {}: {e}", path.display())])
    })?;

    let is_json = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    let parsed = if is_json {
        serde_json::from_str::<Value>(&text).map_err(|e| e.to_string())
    } else {
        serde_yaml::from_str::<Value>(&text).map_err(|e| e.to_string())
    };

    match parsed {
        Ok(value @ Value::Object(_)) => Ok(value),
        Ok(_) => Err(AforaError::InvalidConfig(vec![format!(
            "{}: la raíz debe ser un mapa de claves",
            path.display()
        )])),
        Err(e) => Err(AforaError::InvalidConfig(vec![format!("{}: {e}", path.display())])),
    }
}

/// Escribe `value` en la ruta con puntos, creando los mapas intermedios que falten.
fn set_path(root: &mut Value, key: &str, value: Value) -> Result<(), AforaError> {
    let mut current = root;
    let mut parts = key.split('.').peekable();

    while let Some(part) = parts.next() {
        let Value::Object(map) = current else {
            return Err(AforaError::InvalidConfig(vec![format!(
                "{key}: '{part}' está dentro de un valor que no es un mapa"
            )]));
        };
        if parts.peek().is_none() {
            map.insert(part.to_string(), value);
            return Ok(());
        }
        current = map
            .entry(part.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::job::domain::job_config::{Device, PipelineMode};

    fn write_temp(name: &str, content: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("afora_vc_test_{}_{name}", std::process::id()));
        std::fs::write(&path, content).unwrap();
        path
    }

    const MINIMAL_YAML: &str = "
input: { path: video.mp4 }
output: { dir: out }
detection: { model: model.onnx, batch_size: 8 }
";

    #[test]
    fn minimal_yaml_fills_defaults() {
        let file = write_temp("minimal.yaml", MINIMAL_YAML);
        let cfg = load_job_config(Some(&file), &[]).unwrap();
        assert_eq!(cfg.version, 1);
        assert_eq!(cfg.detection.batch_size, 8);
        assert_eq!(cfg.detection.input_size, 640);
        assert_eq!(cfg.detection.runtime.device, Device::Cpu);
        assert_eq!(cfg.pipeline.mode, PipelineMode::Sequential);
        assert!(!cfg.output.video.enabled);
    }

    #[test]
    fn json_has_same_fields_as_yaml() {
        let file = write_temp(
            "minimal.json",
            r#"{"input":{"path":"video.mp4"},"output":{"dir":"out"},"detection":{"model":"model.onnx","batch_size":8}}"#,
        );
        let from_json = load_job_config(Some(&file), &[]).unwrap();
        let from_yaml = load_job_config(Some(&write_temp("same.yaml", MINIMAL_YAML)), &[]).unwrap();
        assert_eq!(from_json, from_yaml);
    }

    #[test]
    fn unknown_field_is_rejected_with_its_path() {
        let file = write_temp("unknown.yaml", &format!("{MINIMAL_YAML}output2: {{}}\n"));
        let err = load_job_config(Some(&file), &[]).unwrap_err().to_string();
        assert!(err.contains("output2"), "{err}");

        let file = write_temp("nested.yaml", "
input: { path: video.mp4 }
output: { dir: out, grouping: per_video }
detection: { model: model.onnx }
");
        let err = load_job_config(Some(&file), &[]).unwrap_err().to_string();
        assert!(err.contains("output") && err.contains("grouping"), "{err}");
    }

    #[test]
    fn cli_overrides_take_precedence_over_file() {
        let file = write_temp("precedence.yaml", MINIMAL_YAML);
        let overrides = vec![
            parse_override("detection.batch_size=16").unwrap(),
            parse_override("detection.runtime.device=cuda").unwrap(),
            parse_override("output.video.enabled=true").unwrap(),
        ];
        let cfg = load_job_config(Some(&file), &overrides).unwrap();
        assert_eq!(cfg.detection.batch_size, 16);
        assert_eq!(cfg.detection.runtime.device, Device::Cuda);
        assert!(cfg.output.video.enabled);
    }

    #[test]
    fn overrides_alone_build_a_config() {
        let overrides = vec![
            ("input.path".to_string(), Value::from("video.mp4")),
            ("output.dir".to_string(), Value::from("out")),
            ("detection.model".to_string(), Value::from("model.onnx")),
        ];
        let cfg = load_job_config(None, &overrides).unwrap();
        assert_eq!(cfg.detection.model, std::path::PathBuf::from("model.onnx"));
    }

    #[test]
    fn missing_required_field_is_reported() {
        let err = load_job_config(None, &[("input.path".to_string(), Value::from("v.mp4"))])
            .unwrap_err()
            .to_string();
        assert!(err.contains("output"), "{err}");
    }

    #[test]
    fn parse_override_reads_yaml_values() {
        assert_eq!(parse_override("a.b=8").unwrap().1, Value::from(8));
        assert_eq!(parse_override("a=true").unwrap().1, Value::from(true));
        assert_eq!(parse_override("a=cuda").unwrap().1, Value::from("cuda"));
        assert!(parse_override("sin_igual").is_err());
        assert!(parse_override("a..b=1").is_err());
    }

    #[test]
    fn override_through_a_scalar_is_an_error() {
        let file = write_temp("scalar.yaml", MINIMAL_YAML);
        let err = load_job_config(Some(&file), &[parse_override("detection.model.x=1").unwrap()]);
        assert!(err.is_err());
    }
}
