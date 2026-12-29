use image::RgbImage;
use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::{BoundingBox, Detection};
use crate::features::detector::ports::tensor_output::TensorOutput;

pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn f32_slice_to_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// HWC (RGB, u8) -> CHW (f32, normalizado [0,1]) — layout esperado por
/// modelos exportados con la convención estándar de PyTorch/ONNX (NCHW).
pub fn hwc_u8_to_chw_f32_normalized(img: &RgbImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let plane_size = (w * h) as usize;
    let mut out = vec![0f32; 3 * plane_size];

    for y in 0..h {
        for x in 0..w {
            let px = img.get_pixel(x, y);
            let idx = (y * w + x) as usize;
            out[idx] = px[0] as f32 / 255.0; // R
            out[plane_size + idx] = px[1] as f32 / 255.0; // G
            out[2 * plane_size + idx] = px[2] as f32 / 255.0; // B
        }
    }
    out
}

pub fn iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);

    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;

    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// NMS por clase: ordena por confianza descendente y descarta cajas de la
/// MISMA clase que se solapen por encima del umbral con una ya aceptada.
pub fn non_max_suppression(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<Detection> = Vec::new();
    for det in detections {
        let suppressed = kept
            .iter()
            .any(|k| k.class_id == det.class_id && iou(&k.bbox, &det.bbox) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }
    kept
}
/// Salida de los modelos de PaddleDetection exportados sin NMS: `outputs[0]` son cajas
/// `[N, A, 4]` (x1, y1, x2, y2) y `outputs[1]` puntajes por clase `[N, C, A]`, ya con
/// sigmoide. Multiplica las cajas por `scale` (x, y), las recorta a la imagen original,
/// filtra por umbral (cada par ancla-clase por separado, como el NMS multiclase de
/// PaddleDetection) y aplica NMS por clase.
pub fn postprocess_boxes_and_class_scores(
    output: &TensorOutput,
    conf_threshold: f32,
    nms_iou_threshold: f32,
    scale: (f32, f32),
    original_size: (u32, u32),
) -> Result<Vec<Vec<Detection>>, AforaError> {
    let [(_, box_data, box_spec), (_, score_data, score_spec), ..] = output.tensors.as_slice() else {
        return Err(AforaError::PostprocessError(format!(
            "se esperaban 2 salidas (cajas y puntajes) y llegaron {}",
            output.tensors.len()
        )));
    };
    let (bs, ss) = (&box_spec.shape, &score_spec.shape);
    if bs.len() != 3 || bs[2] != 4 || ss.len() != 3 || ss[0] != bs[0] || ss[2] != bs[1] {
        return Err(AforaError::PostprocessError(format!(
            "formas inesperadas: cajas {bs:?} (esperado [N, A, 4]) y puntajes {ss:?} (esperado [N, C, A])"
        )));
    }
    let (batch, anchors, classes) = (bs[0] as usize, bs[1] as usize, ss[1] as usize);
    let boxes = box_data.as_f32();
    let scores = score_data.as_f32();
    let (w, h) = (original_size.0 as f32, original_size.1 as f32);

    let mut out = Vec::with_capacity(batch);
    for b in 0..batch {
        let img_boxes = &boxes[b * anchors * 4..(b + 1) * anchors * 4];
        let img_scores = &scores[b * classes * anchors..(b + 1) * classes * anchors];
        let mut candidates = Vec::new();
        for (class_id, class_scores) in img_scores.chunks_exact(anchors).enumerate() {
            for (a, &confidence) in class_scores.iter().enumerate() {
                if confidence < conf_threshold {
                    continue;
                }
                let bx = &img_boxes[a * 4..a * 4 + 4];
                candidates.push(Detection {
                    bbox: BoundingBox {
                        x1: (bx[0] * scale.0).clamp(0.0, w),
                        y1: (bx[1] * scale.1).clamp(0.0, h),
                        x2: (bx[2] * scale.0).clamp(0.0, w),
                        y2: (bx[3] * scale.1).clamp(0.0, h),
                    },
                    class_id: class_id as u32,
                    confidence,
                });
            }
        }
        out.push(non_max_suppression(candidates, nms_iou_threshold));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::detector::ports::tensor_base::{TensorDType, TensorData, TensorLayout, TensorSpec};

    fn tensor(name: &str, shape: Vec<i64>, data: &[f32]) -> (String, TensorData, TensorSpec) {
        (name.into(), TensorData::F32(data.to_vec()), TensorSpec::new(shape, TensorDType::F32, TensorLayout::Nchw))
    }

    #[test]
    fn boxes_and_class_scores_are_scaled_clipped_and_suppressed() {
        // 3 anclas, 2 clases. Anclas 0 y 1 se solapan en la clase 0; el ancla 2 es de la clase 1
        // y se sale por la derecha.
        let boxes = [10.0, 10.0, 20.0, 20.0, 11.0, 11.0, 21.0, 21.0, 90.0, 0.0, 120.0, 10.0];
        let scores = [0.9, 0.8, 0.1, /* clase 1 */ 0.1, 0.2, 0.7];
        let output = TensorOutput::new(vec![
            tensor("boxes", vec![1, 3, 4], &boxes),
            tensor("scores", vec![1, 2, 3], &scores),
        ]);
        let dets = postprocess_boxes_and_class_scores(&output, 0.5, 0.45, (2.0, 1.0), (200, 100)).unwrap();
        assert_eq!(dets.len(), 1);
        let d = &dets[0];
        assert_eq!(d.len(), 2);
        assert_eq!((d[0].class_id, d[0].bbox.x1, d[0].bbox.x2), (0, 20.0, 40.0));
        assert_eq!((d[1].class_id, d[1].bbox.x1, d[1].bbox.x2), (1, 180.0, 200.0));
    }

    #[test]
    fn wrong_output_count_is_an_error() {
        let output = TensorOutput::new(vec![tensor("boxes", vec![1, 3, 4], &[0.0; 12])]);
        assert!(postprocess_boxes_and_class_scores(&output, 0.5, 0.45, (1.0, 1.0), (10, 10)).is_err());
    }
}
