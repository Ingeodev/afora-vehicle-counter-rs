use std::collections::BTreeMap;

use trackforge::trackers::ocsort::OcSort;

use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::BoundingBox;
use crate::features::tracker::domain::track_ended::TrackEnded;
use crate::features::tracker::domain::track_labels::label_tracks;
use crate::features::tracker::domain::track_lifetimes::TrackLifetimes;
use crate::features::tracker::domain::tracker_params::OcSortParams;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::features::tracker::ports::tracker::Tracker;

/// OC-SORT de trackforge, conservado como `oc_sort_trackforge` para comparar con jamtrack-rs.
pub struct OcSortTracker {
    instance: OcSort,
    lifetimes: TrackLifetimes,
    last_class: BTreeMap<u64, u32>,
}

impl OcSortTracker {
    pub fn new(p: &OcSortParams) -> Self {
        Self {
            instance: OcSort::new(p.max_age, p.min_hits, p.iou_threshold, p.delta_t, p.inertia),
            lifetimes: TrackLifetimes::new(p.max_age as u64),
            last_class: BTreeMap::new(),
        }
    }
}

impl Tracker for OcSortTracker {
    fn update(&mut self, input: TrackingInput) -> Result<Vec<TrackingOutput>, AforaError> {
        let detections = input
            .detections
            .iter()
            .map(|d| {
                let b = &d.bbox;
                ([b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1], d.confidence, d.class_id as i64)
            })
            .collect();
        let boxes = self.instance.update(detections).into_iter().map(|t| {
            let [x, y, w, h] = t.tlwh;
            (t.track_id, BoundingBox { x1: x, y1: y, x2: x + w, y2: y + h }, t.score)
        });
        let outputs = label_tracks(boxes, &input.detections, &mut self.last_class);
        self.lifetimes.observe(outputs.iter().map(|t| t.id), input.frame.index, input.frame.pts_us);
        Ok(outputs)
    }

    fn take_ended(&mut self) -> Vec<TrackEnded> {
        let ended = self.lifetimes.take_ended();
        for e in &ended {
            self.last_class.remove(&e.id);
        }
        ended
    }

    fn finish(&mut self) -> Vec<TrackEnded> {
        self.last_class.clear();
        self.lifetimes.finish()
    }
}
