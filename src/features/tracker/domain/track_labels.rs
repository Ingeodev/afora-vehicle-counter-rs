use std::collections::BTreeMap;

use crate::features::detector::application::helpers::iou;
use crate::features::detector::domain::detection::{BoundingBox, Detection};
use crate::features::tracker::domain::tracking_output::TrackingOutput;

/// IoU mínimo entre la caja del tracker y una detección del frame para considerarla respaldada.
pub const DETECTED_MIN_IOU: f32 = 0.5;

/// Completa las cajas que entrega un tracker (id, caja, puntaje) con clase y origen.
/// Si una detección del frame la respalda (IoU >= 0.5), toma su clase y confianza y es
/// detectada; si no, es predicha y conserva la última clase vista de ese id. Devuelve en
/// orden de id. `last_class` guarda la última clase por id.
pub fn label_tracks(
    tracks: impl IntoIterator<Item = (u64, BoundingBox, f32)>,
    detections: &[Detection],
    last_class: &mut BTreeMap<u64, u32>,
) -> Vec<TrackingOutput> {
    let mut out: Vec<TrackingOutput> = tracks
        .into_iter()
        .map(|(id, bbox, score)| {
            let best = detections
                .iter()
                .map(|d| (iou(&bbox, &d.bbox), d))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            match best {
                Some((i, d)) if i >= DETECTED_MIN_IOU => {
                    last_class.insert(id, d.class_id);
                    TrackingOutput { id, bbox, class_id: d.class_id, confidence: d.confidence, predicted: false }
                }
                other => {
                    // Un id sin clase previa nace de una detección; si aun así falta, la más cercana.
                    let class_id = last_class
                        .get(&id)
                        .copied()
                        .or_else(|| other.filter(|(i, _)| *i > 0.0).map(|(_, d)| d.class_id))
                        .unwrap_or(0);
                    TrackingOutput { id, bbox, class_id, confidence: score, predicted: true }
                }
            }
        })
        .collect();
    out.sort_by_key(|t| t.id);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bb(x1: f32, y1: f32, x2: f32, y2: f32) -> BoundingBox {
        BoundingBox { x1, y1, x2, y2 }
    }

    #[test]
    fn backed_boxes_take_detection_class_and_unbacked_keep_last_class() {
        let mut last = BTreeMap::new();
        let dets = [Detection { bbox: bb(0.0, 0.0, 10.0, 10.0), class_id: 2, confidence: 0.9 }];

        let out = label_tracks([(5, bb(1.0, 0.0, 11.0, 10.0), 0.7)], &dets, &mut last);
        assert_eq!((out[0].class_id, out[0].confidence, out[0].predicted), (2, 0.9, false));

        // Frame siguiente: la caja se fue lejos de toda detección.
        let out = label_tracks([(5, bb(50.0, 50.0, 60.0, 60.0), 0.4), (1, bb(0.0, 0.0, 10.0, 10.0), 0.8)], &dets, &mut last);
        assert_eq!(out.iter().map(|t| t.id).collect::<Vec<_>>(), vec![1, 5]);
        assert_eq!((out[1].class_id, out[1].confidence, out[1].predicted), (2, 0.4, true));
    }
}
