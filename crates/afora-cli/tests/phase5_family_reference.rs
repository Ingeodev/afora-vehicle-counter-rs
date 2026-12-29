//! Prueba de cierre de la fase 5 del PLAN: PP-YOLOE+ y PicoDet dan las mismas detecciones
//! que la referencia (preprocesamiento de PaddleDetection con OpenCV + onnxruntime + NMS
//! multiclase), generada con `scripts/paddle_reference.py` sobre el frame 45 del clip.
//!
//! Se compila solo con la feature de su familia; si faltan el modelo, la imagen o la
//! referencia, se omite con aviso.
#![cfg(any(feature = "ppyoloe", feature = "picodet"))]

use std::path::Path;
use std::sync::Arc;

use afora_core::features::detector::application::detector::Detector;
use afora_core::features::detector::application::helpers::iou;
use afora_core::features::detector::domain::detection::BoundingBox;
use afora_core::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
use afora_core::features::detector::ports::inference_runtime::{InferenceRuntimeConfig, RuntimeOptions};
use afora_core::features::detector::ports::postprocessor::PostprocessorConfig;
use afora_core::features::detector::ports::preprocessor::PreprocessorConfig;
use afora_core::shared::domain::frame::Frame;

#[cfg(feature = "ppyoloe")]
const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/ppyoloe_plus_s");
#[cfg(feature = "ppyoloe")]
const MODEL: &str = "ppyoloe_plus_crn_s_80e_coco.onnx";
#[cfg(feature = "ppyoloe")]
const SIDE: u32 = 640;

#[cfg(feature = "picodet")]
const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/picodet_l_320");
#[cfg(feature = "picodet")]
const MODEL: &str = "picodet_l_320_coco_lcnet.onnx";
#[cfg(feature = "picodet")]
const SIDE: u32 = 320;

const IMAGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/images/clip_5m00_6s_f45.png");

struct RefDet {
    class_id: u32,
    confidence: f32,
    bbox: BoundingBox,
}

fn load_reference(path: &Path) -> (f32, f32, Vec<RefDet>) {
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let dets = json["detections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            let b: Vec<f32> = d["bbox"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            RefDet {
                class_id: d["class_id"].as_u64().unwrap() as u32,
                confidence: d["confidence"].as_f64().unwrap() as f32,
                bbox: BoundingBox { x1: b[0], y1: b[1], x2: b[2], y2: b[3] },
            }
        })
        .collect();
    (json["conf_threshold"].as_f64().unwrap() as f32, json["nms_iou"].as_f64().unwrap() as f32, dets)
}

#[test]
fn detections_match_paddle_reference() {
    let model = Path::new(DIR).join(MODEL);
    let reference = Path::new(DIR).join("reference_f45.json");
    if !model.exists() || !reference.exists() || !Path::new(IMAGE).exists() {
        eprintln!("omitida: falta {}, {} o {IMAGE}", model.display(), reference.display());
        return;
    }
    let (conf, nms, expected) = load_reference(&reference);

    let img = image::open(IMAGE).unwrap().to_rgb8();
    let (width, height) = img.dimensions();
    let frame = Arc::new(Frame { index: 45, pts: 0, pts_us: 0, width, height, data: img.into_raw(), device: None });

    let platform = afora_cli::platform();
    let mut detector = Detector::new(
        platform.backend.as_ref(),
        platform.family,
        PreprocessorConfig::new(PreprocessFallbackPolicy::Error("preprocesamiento".into())),
        InferenceRuntimeConfig { model_path: model, options: RuntimeOptions::default() },
        PostprocessorConfig { input_side: SIDE, batch_size: 1, conf_threshold: conf, nms_iou_threshold: nms },
    )
    .unwrap();
    let got = detector.detect(vec![frame]).unwrap().remove(0);

    // Cada detección de referencia clara (lejos del umbral) debe estar, con la misma clase,
    // casi la misma caja y casi el mismo puntaje. Las cercanas al umbral pueden caer de
    // cualquier lado por diferencias de redondeo en el redimensionado.
    let mut missing = Vec::new();
    let (mut worst_iou, mut worst_dc) = (1.0f32, 0.0f32);
    for r in expected.iter().filter(|r| r.confidence >= conf + 0.05) {
        let best = got
            .iter()
            .filter(|g| g.class_id == r.class_id)
            .map(|g| (iou(&g.bbox, &r.bbox), (g.confidence - r.confidence).abs()))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((i, dc)) if i >= 0.9 && dc <= 0.05 => {
                worst_iou = worst_iou.min(i);
                worst_dc = worst_dc.max(dc);
            }
            other => missing.push((r.class_id, r.confidence, other)),
        }
    }
    eprintln!(
        "{} detecciones en Rust, {} en la referencia; peor IoU {worst_iou:.3}, mayor dif. de puntaje {worst_dc:.3}",
        got.len(),
        expected.len()
    );
    assert!(missing.is_empty(), "sin pareja en Rust (clase, conf, (iou, dif. conf)): {missing:?}");
    let diff = got.len().abs_diff(expected.len());
    assert!(diff <= 2, "Rust dio {} detecciones y la referencia {}", got.len(), expected.len());
}
