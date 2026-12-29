use std::collections::BTreeMap;

use jamtrack_rs::{BoostTracker, BotSort, ByteTracker, FastTracker, FastTrackerRoi, OCSort, Object, Rect};

use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::BoundingBox;
use crate::features::tracker::domain::track_ended::TrackEnded;
use crate::features::tracker::domain::track_labels::label_tracks;
use crate::features::tracker::domain::track_lifetimes::TrackLifetimes;
use crate::features::tracker::domain::tracker_params::{BoostVariant, TrackerParams};
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::features::tracker::ports::tracker::Tracker;

enum Algorithm {
    Fast(FastTracker),
    OcSort(OCSort),
    Byte(ByteTracker),
    Boost(BoostTracker),
    BotSort(BotSort),
}

/// Trackers de jamtrack-rs (FastTracker, OC-SORT, ByteTrack, BoostTrack, BoT-SORT).
/// jamtrack-rs no conoce clases: la clase y si la caja es detectada o predicha salen de
/// cruzar cada caja con las detecciones del frame (`label_tracks`).
pub struct JamTracker {
    algorithm: Algorithm,
    lifetimes: TrackLifetimes,
    last_class: BTreeMap<u64, u32>,
}

impl JamTracker {
    /// `rois`: polígonos de vía (E1, E2, O2, O1) de FastTracker; los demás no los usan.
    pub fn new(params: &TrackerParams, frame_rate: u32, rois: &[[[f32; 2]; 4]]) -> Result<Self, AforaError> {
        let fps = frame_rate as usize;
        let algorithm = match params {
            TrackerParams::FastTracker(p) => {
                let t = FastTracker::new(fps, p.track_buffer, p.track_thresh, p.match_thresh);
                Algorithm::Fast(if rois.is_empty() {
                    t
                } else {
                    // Valores de la implementación de referencia de FastTracker.
                    t.with_rois(rois.iter().map(|r| FastTrackerRoi::new(*r)).collect(), 15, 10, 2.0)
                })
            }
            TrackerParams::OcSort(p) => Algorithm::OcSort(
                OCSort::new(p.det_thresh)
                    .with_max_age(p.max_age)
                    .with_min_hits(p.min_hits)
                    .with_iou_threshold(p.iou_threshold)
                    .with_delta_t(p.delta_t)
                    .with_inertia(p.inertia)
                    .with_byte(p.use_byte),
            ),
            TrackerParams::ByteTrack(p) => {
                Algorithm::Byte(ByteTracker::new(fps, p.track_buffer, p.track_thresh, p.high_thresh, p.match_thresh))
            }
            TrackerParams::BoostTrack(p) => {
                let t = BoostTracker::new(p.det_thresh, p.iou_threshold, p.max_age, p.min_hits);
                Algorithm::Boost(match p.variant {
                    BoostVariant::Boost => t,
                    BoostVariant::Plus => t.with_boost_plus(),
                    BoostVariant::PlusPlus => t.with_boost_plus_plus(),
                })
            }
            TrackerParams::BotSort(p) => Algorithm::BotSort(BotSort::new(
                fps,
                p.track_buffer,
                p.track_high_thresh,
                p.track_low_thresh,
                p.new_track_thresh,
                p.match_thresh,
            )),
            TrackerParams::OcSortTrackforge(_) => {
                return Err(AforaError::InvalidArgument("oc_sort_trackforge no es de jamtrack-rs".into()));
            }
        };
        Ok(Self {
            algorithm,
            lifetimes: TrackLifetimes::new(params.max_lost_frames(frame_rate)),
            last_class: BTreeMap::new(),
        })
    }
}

impl Tracker for JamTracker {
    fn update(&mut self, input: TrackingInput) -> Result<Vec<TrackingOutput>, AforaError> {
        let objects: Vec<Object> = input
            .detections
            .iter()
            .map(|d| Object::new(Rect::from_xyxy(d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2), d.confidence, None))
            .collect();

        let tracks = match &mut self.algorithm {
            Algorithm::Fast(t) => t.update(&objects),
            Algorithm::OcSort(t) => t.update(&objects),
            Algorithm::Byte(t) => t.update(&objects),
            Algorithm::Boost(t) => t.update(&objects),
            Algorithm::BotSort(t) => t.update(&objects),
        }
        .map_err(|e| AforaError::InvalidArgument(format!("tracker: {e}")))?;

        let boxes = tracks.iter().filter_map(|o| {
            let [x1, y1, x2, y2] = o.get_rect().get_xyxy();
            Some((o.get_track_id()? as u64, BoundingBox { x1, y1, x2, y2 }, o.get_prob()))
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
