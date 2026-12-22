use std::sync::Arc;
use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::detector::ports::preprocessor::Preprocessor;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::features::pipeline::ports::pipeline::{Pipeline, RunSummary};
use crate::features::pipeline::ports::subscriber_broadcast::SubscriberBroadcast;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::ports::tracker::Tracker;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{FrameTrackingProps, TrackingSubscriberInput};
use crate::stacktrace;

pub struct SequentialPipeline<'a> {
    media_source: Box<dyn FrameSource>,
    detector: &'a mut Detector,
    tracker: Box<dyn Tracker>,
    broadcaster: Box<dyn SubscriberBroadcast>,
}

impl<'a> SequentialPipeline<'a> {
    pub fn new(
        media_source: Box<dyn FrameSource>,
        detector: &'a mut Detector,
        tracker: Box<dyn Tracker>,
        broadcaster: Box<dyn SubscriberBroadcast>,
    ) -> Self {
        Self {
            media_source,
            detector,
            tracker,
            broadcaster,
        }
    }
}

impl Pipeline for SequentialPipeline<'_> {
    fn run(&mut self) -> Result<RunSummary, AforaError> {
        let mut frames: u64 = 0;

        self.broadcaster
            .notify(Arc::new(TrackingSubscriberInput::StartTracking));

        loop {
            
            let batch_size = self.detector.preprocessor.batch_size() as usize;

            let mut batch = Vec::with_capacity(batch_size);

            while batch.len() < batch_size {
                
                let next_frame = stacktrace!("get_frame", "pipeline", self.media_source.next());

                match next_frame {

                    Some(frame) => {
                        batch.push(Arc::new(frame?));
                    }

                    None => break,
                }
            }

            // No quedan más frames
            if batch.is_empty() {
                break;
            }

            let detections_batch = stacktrace!("detection", "pipeline", 
                self.detector.detect(batch.clone())
            )?;

            for (frame, detections) in batch.into_iter().zip(detections_batch) {

                let tracks = stacktrace!("tracking", "pipeline", {
                    self.tracker.update(TrackingInput {
                        frame: frame.clone(),
                        detections,
                    })
                })?;

                frames += 1;
                let subscriber_input = Arc::new(FrameTrackingProps { frame, tracks });

                stacktrace!("broadcast_frame", "pipeline", {
                    self.broadcaster.notify(
                        Arc::new(
                            TrackingSubscriberInput::FrameWithTracking(
                                subscriber_input,
                            ),
                        ),
                    )
                });
            }
        }

        self.broadcaster
            .notify(Arc::new(TrackingSubscriberInput::EndOfTracking));

        self.broadcaster.shutdown()?;

        Ok(RunSummary { frames, warnings: self.media_source.warnings() })
    }
}

impl Drop for SequentialPipeline<'_> {
    fn drop(&mut self) {
        let _ = self.broadcaster.shutdown();
    }
}