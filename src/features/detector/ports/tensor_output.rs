use crate::features::detector::ports::tensor_base::{TensorData, TensorSpec};

/// Salida cruda del runtime. Puede tener múltiples tensores de salida
/// (ej. bboxes + scores por separado, o queries de un DETR).
#[derive(Debug, Clone)]
pub struct TensorOutput {
    pub tensors: Vec<(String, TensorData, TensorSpec)>, // (nombre_salida, datos, spec)
}

impl TensorOutput {
    pub fn new(tensors: Vec<(String, TensorData, TensorSpec)>) -> Self {
        Self { tensors }
    }

    pub fn get(&self, name: &str) -> Option<&(String, TensorData, TensorSpec)> {
        self.tensors.iter().find(|(n, _, _)| n == name)
    }
}