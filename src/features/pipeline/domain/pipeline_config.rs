use std::sync::Arc;

use crate::features::detector::application::detector::Detector;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::features::tracker::ports::tracker::Tracker;
use crate::features::tracking_suscribers::tracking_subscriber_factory::TrackerSubscriberChoice;
use crate::shared::domain::video_info::VideoInfo;

/// Piezas de un pipeline. El `Detector` se presta: lo carga el job una vez y lo reutiliza
/// entre videos; fuente, tracker y suscriptores son nuevos por video.
pub struct PipelineConfig<'a> {
    pub execution_mode: ExecutionMode,
    pub media_source: Box<dyn FrameSource>,
    pub detector: &'a mut Detector,
    pub tracker: Box<dyn Tracker>,
    pub subscribers: Vec<TrackerSubscriberChoice>,
    /// Capacidad del canal hacia cada suscriptor.
    pub channel_capacity: usize,
    /// Se publica en `StreamStarted`.
    pub video_info: Arc<VideoInfo>,
}

pub enum ExecutionMode {
    Sequential,
}
