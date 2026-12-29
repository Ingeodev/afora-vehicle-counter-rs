use crate::core::afora_error::AforaError;
use crate::features::tracker::adapters::jamtrack_tracker::JamTracker;
use crate::features::tracker::adapters::oc_sort_tracker::OcSortTracker;
use crate::features::tracker::domain::tracker_params::TrackerParams;
use crate::features::tracker::ports::tracker::Tracker;

/// Tracker de un video: algoritmo con sus parámetros, fps del video (ByteTrack, FastTracker
/// y BoT-SORT escalan su buffer con él) y regiones de vía opcionales de FastTracker.
pub struct TrackerChoice {
    pub params: TrackerParams,
    pub frame_rate: u32,
    pub rois: Vec<[[f32; 2]; 4]>,
}

pub struct TrackerFactory;

impl TrackerFactory {
    pub fn build(choice: TrackerChoice) -> Result<Box<dyn Tracker>, AforaError> {
        match &choice.params {
            TrackerParams::OcSortTrackforge(p) => Ok(Box::new(OcSortTracker::new(p))),
            params => Ok(Box::new(JamTracker::new(params, choice.frame_rate, &choice.rois)?)),
        }
    }
}
