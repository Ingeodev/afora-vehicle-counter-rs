//! Núcleo del aforador: fuente, preprocesamiento, inferencia, postprocesamiento y tracking.
//! Los binarios (`afora-cli`) solo arman la configuración y llaman al pipeline.

pub mod core;
pub mod features;
pub mod shared;
mod feature_validation;
