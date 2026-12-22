// Una familia por compilación (ver src/feature_validation.rs).

#[cfg(feature = "yolo11")]
pub mod yolos_postprocessor;
#[cfg(feature = "yolo11")]
pub use yolos_postprocessor::YolosPostprocessor as PostprocessorImpl;
/// Familia de modelo compilada, con el mismo nombre que su feature.
#[cfg(feature = "yolo11")]
pub const COMPILED_FAMILY: &str = "yolo11";

#[cfg(feature = "ppyoloe")]
pub mod ppyoloe_postprocessor;
#[cfg(feature = "ppyoloe")]
pub use ppyoloe_postprocessor::PpyoloePostprocessor as PostprocessorImpl;
#[cfg(feature = "ppyoloe")]
pub const COMPILED_FAMILY: &str = "ppyoloe";

#[cfg(feature = "picodet")]
pub mod picodet_postprocessor;
#[cfg(feature = "picodet")]
pub use picodet_postprocessor::PicodetPostprocessor as PostprocessorImpl;
#[cfg(feature = "picodet")]
pub const COMPILED_FAMILY: &str = "picodet";
