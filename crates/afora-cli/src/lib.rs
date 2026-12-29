//! Raíz de composición del aforador: el único lugar con `cfg` de backend y de familia.
//! El núcleo (`afora-core`) recibe lo elegido aquí como una `Platform`.

mod feature_validation;

use std::sync::Arc;

use afora_core::features::job::domain::platform::Platform;

/// Backend y familia de modelo compilados en este binario.
pub fn platform() -> Platform {
    #[cfg(all(feature = "onnx", not(feature = "cuda")))]
    let backend = Arc::new(afora_onnx::OnnxBackend::default());
    #[cfg(feature = "cuda")]
    let backend = Arc::new(afora_cuda::CudaBackend::default());
    #[cfg(feature = "rk3588")]
    let backend = Arc::new(afora_rknn::RknnBackend::default());

    use afora_core::features::detector::adapters::postprocessor_adapters as families;
    #[cfg(feature = "yolo11")]
    let family = Arc::new(families::Yolo11Family);
    #[cfg(feature = "ppyoloe")]
    let family = Arc::new(families::PpyoloeFamily);
    #[cfg(feature = "picodet")]
    let family = Arc::new(families::PicodetFamily);

    Platform { backend, family }
}
