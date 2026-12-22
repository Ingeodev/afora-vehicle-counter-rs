use std::sync::Arc;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::shared::domain::frame::Frame;

pub enum TrackingSubscriberInput {

    StartTracking,

    FrameWithTracking (Arc<FrameTrackingProps>),

    EndOfTracking
}

/// Tracks de un frame. Su índice y su instante (`pts_us`) viajan en `frame`.
pub struct FrameTrackingProps {
    pub(crate) frame: Arc<Frame>,
    pub(crate) tracks: Vec<TrackingOutput>
}

