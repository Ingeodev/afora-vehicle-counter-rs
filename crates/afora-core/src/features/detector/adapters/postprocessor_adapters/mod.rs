// Todas las familias se compilan (son Rust puro); el binario elige una (ver afora-cli).

pub mod picodet_postprocessor;
pub mod ppyoloe_postprocessor;
pub mod yolos_postprocessor;

pub use picodet_postprocessor::PicodetFamily;
pub use ppyoloe_postprocessor::PpyoloeFamily;
pub use yolos_postprocessor::Yolo11Family;
