use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::detector::ports::preprocessor::Preprocessor;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::features::pipeline::ports::pipeline::{Pipeline, RunSummary};
use crate::features::pipeline::ports::subscriber_broadcast::SubscriberBroadcast;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::ports::tracker::Tracker;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{
    FrameTracks, StreamEnd, TrackingSubscriberInput,
};
use crate::shared::domain::video_info::VideoInfo;
use crate::stacktrace;

/// Fuente → detección → tracking → publicación, frame a frame en un solo hilo.
/// Los suscriptores corren en sus propios hilos.
pub struct SequentialPipeline<'a> {
    media_source: Box<dyn FrameSource>,
    detector: &'a mut Detector,
    tracker: Box<dyn Tracker>,
    broadcaster: Box<dyn SubscriberBroadcast>,
    video_info: Arc<VideoInfo>,
}

impl<'a> SequentialPipeline<'a> {
    pub fn new(
        media_source: Box<dyn FrameSource>,
        detector: &'a mut Detector,
        tracker: Box<dyn Tracker>,
        broadcaster: Box<dyn SubscriberBroadcast>,
        video_info: Arc<VideoInfo>,
    ) -> Self {
        Self { media_source, detector, tracker, broadcaster, video_info }
    }

    fn publish(&mut self, event: TrackingSubscriberInput) -> Result<(), AforaError> {
        self.broadcaster.notify(Arc::new(event))
    }

    fn process(&mut self, frames: &mut u64) -> Result<(), AforaError> {
        self.publish(TrackingSubscriberInput::StreamStarted(self.video_info.clone()))?;
        let wants_images = self.broadcaster.wants_images();
        let mut next_index = 0u64;

        loop {
            crate::shared::profiling::reach_frame(next_index);
            let batch_size = self.detector.preprocessor.batch_size().max(1) as usize;
            let mut batch = Vec::with_capacity(batch_size);
            while batch.len() < batch_size {
                match stacktrace!("get_frame", "pipeline", frame = next_index, self.media_source.next()) {
                    Some(frame) => {
                        next_index += 1;
                        batch.push(Arc::new(frame?));
                    }
                    None => break,
                }
            }
            if batch.is_empty() {
                return Ok(());
            }

            let first = batch[0].index;
            let detections_batch =
                stacktrace!("detection", "pipeline", frame = first, self.detector.detect(batch.clone()))?;

            for (frame, detections) in batch.into_iter().zip(detections_batch) {
                let index = frame.index;
                let tracks = stacktrace!("tracking", "pipeline", frame = index, {
                    self.tracker.update(TrackingInput { frame: frame.clone(), detections })
                })?;
                *frames += 1;

                stacktrace!("broadcast_frame", "pipeline", frame = index, {
                    self.publish(TrackingSubscriberInput::FrameTracks(Arc::new(FrameTracks {
                        frame_index: frame.index,
                        pts_us: frame.pts_us,
                        tracks,
                    })))?;
                    if wants_images {
                        self.publish(TrackingSubscriberInput::FrameImage(frame))?;
                    }
                    for ended in self.tracker.take_ended() {
                        self.publish(TrackingSubscriberInput::TrackEnded(ended))?;
                    }
                    Ok::<_, AforaError>(())
                })?;
            }
        }
    }

    fn publish_end(&mut self, end: StreamEnd) -> Result<(), AforaError> {
        for ended in self.tracker.finish() {
            self.publish(TrackingSubscriberInput::TrackEnded(ended))?;
        }
        self.publish(TrackingSubscriberInput::StreamEnded(end))
    }
}

impl Pipeline for SequentialPipeline<'_> {
    fn run(&mut self) -> Result<RunSummary, AforaError> {
        let mut frames = 0;
        let result = self.process(&mut frames);

        let end = match &result {
            Ok(()) => StreamEnd::Completed { frames },
            Err(e) => StreamEnd::Failed { frames, error: e.to_string() },
        };
        let end_published = self.publish_end(end);
        // El error de un suscriptor explica mejor la falla que "el canal se cerró".
        self.broadcaster.shutdown()?;
        result?;
        end_published?;

        Ok(RunSummary { frames, warnings: self.media_source.warnings() })
    }
}
