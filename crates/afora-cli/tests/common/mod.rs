//! Modelo de prueba de la familia compilada, para que las pruebas de integración corran
//! con cualquiera de ellas.

#[cfg(feature = "yolo11")]
pub const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/yolo11s_dyn.onnx");
#[cfg(feature = "yolo11")]
pub const INPUT_SIZE: u32 = 640;

#[cfg(feature = "ppyoloe")]
pub const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx");
#[cfg(feature = "ppyoloe")]
pub const INPUT_SIZE: u32 = 640;

#[cfg(feature = "picodet")]
pub const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/picodet_l_320/picodet_l_320_coco_lcnet.onnx");
#[cfg(feature = "picodet")]
pub const INPUT_SIZE: u32 = 320;
