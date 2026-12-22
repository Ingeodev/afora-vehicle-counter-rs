
#[cfg(feature = "yolo11")]
pub mod yolos_postprocessor;

#[cfg(feature = "yolo11")]
pub use yolos_postprocessor::YolosPostprocessor as PostprocessorImpl;

/// Familia de modelo compilada, con el mismo nombre que su feature.
#[cfg(feature = "yolo11")]
pub const COMPILED_FAMILY: &str = "yolo11";