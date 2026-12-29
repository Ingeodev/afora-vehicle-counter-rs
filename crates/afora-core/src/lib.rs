//! Núcleo del aforador: fuente, preprocesamiento, inferencia, postprocesamiento y tracking.
//! No depende de ningún backend: cada crate de backend implementa `Backend` y el binario
//! (`afora-cli`) arma la `Platform` con el backend y la familia de modelo compilados.

pub mod core;
pub mod features;
pub mod shared;
