use std::collections::BTreeMap;

use crate::features::detector::application::helpers::iou;
use crate::features::detector::domain::detection::{BoundingBox, Detection};
use crate::features::tracker::domain::tracking_output::TrackingOutput;

/// IoU mínimo entre la caja del tracker y una detección del frame para considerarla respaldada.
pub const DETECTED_MIN_IOU: f32 = 0.5;

/// Completa las cajas que entrega un tracker (id, caja, puntaje) con clase y origen.
/// Si una detección del frame la respalda (IoU >= 0.5), toma su clase y confianza y es
/// detectada; si varias la respaldan (el NMS por clase deja, por ejemplo, `car` y `truck`
/// sobre el mismo vehículo), gana la de mayor confianza, no la de mayor IoU. Si ninguna la
/// respalda, es predicha y conserva la última clase vista de ese id; si nunca tuvo clase ni
/// la toca ninguna detección, se omite: inventarle una (antes la 0, `person` en COCO) metía
/// en la salida clases que no están entre las conservadas. Devuelve en
/// orden de id. `last_class` guarda la última clase por id.
pub fn label_tracks(
    tracks: impl IntoIterator<Item = (u64, BoundingBox, f32)>,
    detections: &[Detection],
    last_class: &mut BTreeMap<u64, u32>,
) -> Vec<TrackingOutput> {
    let mut out: Vec<TrackingOutput> = tracks
        .into_iter()
        .filter_map(|(id, bbox, score)| {
            let overlaps: Vec<(f32, &Detection)> = detections.iter().map(|d| (iou(&bbox, &d.bbox), d)).collect();
            let backing = overlaps
                .iter()
                .filter(|(i, _)| *i >= DETECTED_MIN_IOU)
                .max_by(|a, b| a.1.confidence.total_cmp(&b.1.confidence));
            if let Some((_, d)) = backing {
                last_class.insert(id, d.class_id);
                return Some(TrackingOutput { id, bbox, class_id: d.class_id, confidence: d.confidence, predicted: false });
            }
            // Un id sin clase previa nace de una detección; si aun así falta, la más cercana.
            let class_id = last_class
                .get(&id)
                .copied()
                .or_else(|| {
                    overlaps.iter().filter(|(i, _)| *i > 0.0).max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, d)| d.class_id)
                })
                ?;
            Some(TrackingOutput { id, bbox, class_id, confidence: score, predicted: true })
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

    #[test]
    fn a_track_with_no_known_class_is_left_out() {
        let mut last = BTreeMap::new();
        let far = Detection { bbox: bb(500.0, 500.0, 600.0, 600.0), class_id: 2, confidence: 0.9 };
        let out = label_tracks([(9, bb(0.0, 0.0, 10.0, 10.0), 0.3)], &[far], &mut last);
        assert!(out.is_empty());
    }

    #[test]
    fn among_backing_detections_the_most_confident_wins() {
        let mut last = BTreeMap::new();
        // Mismo vehículo: `truck` encaja mejor con la caja del track, pero `car` tiene más puntaje.
        let dets = [
            Detection { bbox: bb(0.0, 0.0, 10.0, 10.0), class_id: 7, confidence: 0.29 },
            Detection { bbox: bb(1.0, 0.0, 11.0, 10.0), class_id: 2, confidence: 0.70 },
        ];
        let out = label_tracks([(1, bb(0.0, 0.0, 10.0, 10.0), 0.7)], &dets, &mut last);
        assert_eq!((out[0].class_id, out[0].confidence), (2, 0.70));
    }
}
