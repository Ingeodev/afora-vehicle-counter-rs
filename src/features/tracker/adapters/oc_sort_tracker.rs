use std::collections::BTreeMap;

use trackforge::trackers::ocsort::{OcSort, OcSortTrack};
use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::{BoundingBox, Detection};
use crate::features::tracker::domain::track_ended::TrackEnded;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::features::tracker::ports::tracker::Tracker;

pub struct OcSortTracker {
    instance: OcSort,
    max_age: u64,
    /// Último frame (índice y pts_us) en que se vio cada trayectoria activa.
    last_seen: BTreeMap<u64, (u64, i64)>,
    ended: Vec<TrackEnded>,
}

impl OcSortTracker {
    pub fn new(    max_age: usize,
                   min_hits: usize,
                   iou_threshold: f32,
                   delta_t: usize,
                   inertia: f32,) -> Self {
        Self {
            instance: OcSort::new(max_age, min_hits, iou_threshold, delta_t, inertia),
            max_age: max_age as u64,
            last_seen: BTreeMap::new(),
            ended: Vec::new(),
        }
    }

    fn map_detection_domain_to_trackforge(detections: &[Detection]) -> Vec<([f32; 4], f32, i64)>{
        detections
            .iter()
            .map(|d| {
                (
                    [
                        d.bbox.x1,
                        d.bbox.y1,
                        d.bbox.x2 - d.bbox.x1,
                        d.bbox.y2 - d.bbox.y1,
                    ],
                    d.confidence,
                    d.class_id as i64,
                )
            })
            .collect()
    }

    fn oc_track_to_tracking_output(ocr_tracks: Vec<OcSortTrack>) -> Vec<TrackingOutput> {
        ocr_tracks
            .iter()
            .map(Self::map_track)
            .collect()
    }

    fn map_track(track: &OcSortTrack) -> TrackingOutput {
        let [x, y, w, h] = track.tlwh;

        TrackingOutput {
            id: track.track_id,
            bbox: BoundingBox {
                x1: x,
                y1: y,
                x2: x + w,
                y2: y + h,
            },
            class_id: track.class_id as u32,
            confidence: track.score,
        }
    }
}

impl Tracker for OcSortTracker {
    fn update(&mut self, tracking_input: TrackingInput) -> Result<Vec<TrackingOutput>, AforaError> {
        let (frame_index, pts_us) = (tracking_input.frame.index, tracking_input.frame.pts_us);
        let detections = Self::map_detection_domain_to_trackforge(&tracking_input.detections);
        let tracks = self.instance.update(detections);
        let tracks = Self::oc_track_to_tracking_output(tracks);

        for track in &tracks {
            self.last_seen.insert(track.id, (frame_index, pts_us));
        }
        // OC-SORT elimina un track que lleva más de max_age frames sin actualizarse;
        // desde ese momento su id no vuelve a aparecer.
        let max_age = self.max_age;
        let ended = &mut self.ended;
        self.last_seen.retain(|&id, &mut (last_frame, last_pts_us)| {
            let alive = frame_index.saturating_sub(last_frame) <= max_age;
            if !alive {
                ended.push(TrackEnded { id, last_pts_us });
            }
            alive
        });
        Ok(tracks)
    }

    fn take_ended(&mut self) -> Vec<TrackEnded> {
        std::mem::take(&mut self.ended)
    }

    fn finish(&mut self) -> Vec<TrackEnded> {
        let mut ended = std::mem::take(&mut self.ended);
        ended.extend(
            std::mem::take(&mut self.last_seen)
                .into_iter()
                .map(|(id, (_, last_pts_us))| TrackEnded { id, last_pts_us }),
        );
        ended
    }

}