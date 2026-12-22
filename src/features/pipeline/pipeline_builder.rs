use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::features::media_source::media_source_factory::{MediaSourceChoice, MediaSourceFactory};
use crate::features::pipeline::domain::pipeline_config::{ExecutionMode, PipelineConfig};
use crate::features::pipeline::pipeline_factory::PipelineFactory;
use crate::features::pipeline::ports::pipeline::Pipeline;
use crate::features::tracker::ports::tracker::Tracker;
use crate::features::tracker::tracker_factory::{TrackerChoice, TrackerFactory};
use crate::features::tracking_suscribers::tracking_subscriber_factory::TrackerSubscriberChoice;
use crate::shared::domain::video_info::VideoInfo;

/// Reúne las piezas de un pipeline; cada una se consume una sola vez en `build()`.
/// El `Detector` se presta para reutilizar el modelo cargado entre videos.
pub struct PipelineBuilder<'a> {
    execution_mode: Option<ExecutionMode>,
    media_source: Option<Box<dyn FrameSource>>,
    detector: Option<&'a mut Detector>,
    tracker: Option<Box<dyn Tracker>>,
    subscribers: Vec<TrackerSubscriberChoice>,
    channel_capacity: usize,
    video_info: Option<Arc<VideoInfo>>,
}

impl Default for PipelineBuilder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> PipelineBuilder<'a> {
    pub fn new() -> Self {
        Self {
            execution_mode: None,
            media_source: None,
            detector: None,
            tracker: None,
            subscribers: vec![],
            channel_capacity: 32,
            video_info: None,
        }
    }

    pub fn set_execution_mode(&mut self, execution_mode: ExecutionMode) -> &mut Self {
        self.execution_mode = Some(execution_mode);
        self
    }

    pub fn set_media_source(&mut self, choice: MediaSourceChoice) -> Result<&mut Self, AforaError> {
        self.media_source = Some(MediaSourceFactory::build(choice)?);
        Ok(self)
    }

    pub fn set_detector(&mut self, detector: &'a mut Detector) -> &mut Self {
        self.detector = Some(detector);
        self
    }

    pub fn set_channel_capacity(&mut self, capacity: usize) -> &mut Self {
        self.channel_capacity = capacity;
        self
    }

    pub fn set_video_info(&mut self, info: VideoInfo) -> &mut Self {
        self.video_info = Some(Arc::new(info));
        self
    }

    pub fn set_tracker_config(&mut self, choice: TrackerChoice) -> Result<&mut Self, AforaError> {
        self.tracker = Some(TrackerFactory::build(choice)?);
        Ok(self)
    }

    pub fn add_subscriber(&mut self, choice: TrackerSubscriberChoice) -> &mut Self {
        self.subscribers.push(choice);
        self
    }

    pub fn build(&mut self) -> Result<Box<dyn Pipeline + 'a>, AforaError> {
        let missing = |what: &str| AforaError::ConfigurationError(format!("{what} no configurado"));

        let config = PipelineConfig {
            execution_mode: self.execution_mode.take().ok_or_else(|| missing("modo de ejecución"))?,
            media_source: self.media_source.take().ok_or_else(|| missing("fuente"))?,
            detector: self.detector.take().ok_or_else(|| missing("detector"))?,
            tracker: self.tracker.take().ok_or_else(|| missing("tracker"))?,
            subscribers: std::mem::take(&mut self.subscribers),
            channel_capacity: self.channel_capacity,
            video_info: self.video_info.take().ok_or_else(|| missing("información del video"))?,
        };

        PipelineFactory::build(config)
    }
}
