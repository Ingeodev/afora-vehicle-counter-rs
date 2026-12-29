use crate::core::afora_error::AforaError;

pub trait Pipeline {
    /// Procesa la fuente completa y publica los eventos a los suscriptores.
    fn run(&mut self) -> Result<RunSummary, AforaError>;
}

/// Lo que el job necesita saber de una corrida para su reporte.
#[derive(Debug, Clone, Default)]
pub struct RunSummary {
    pub frames: u64,
    pub warnings: Vec<String>,
}
