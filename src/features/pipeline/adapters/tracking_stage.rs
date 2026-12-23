use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::Detection;
use crate::features::pipeline::ports::subscriber_broadcast::SubscriberBroadcast;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::ports::tracker::Tracker;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{
    FrameTracks, StreamEnd, TrackingSubscriberInput,
};
use crate::shared::domain::frame::Frame;
use crate::shared::domain::video_info::VideoInfo;
use crate::stacktrace;

/// Última etapa común a todos los pipelines: tracking de cada frame y publicación de
/// sus eventos, en orden. Corre en un solo hilo (el tracker puede no ser `Send`).
pub struct TrackingStage {
    tracker: Box<dyn Tracker>,
    broadcaster: Box<dyn SubscriberBroadcast>,
    wants_images: bool,
    /// Frames ya publicados.
    pub frames: u64,
}

impl TrackingStage {
    pub fn new(tracker: Box<dyn Tracker>, broadcaster: Box<dyn SubscriberBroadcast>) -> Self {
        let wants_images = broadcaster.wants_images();
        Self { tracker, broadcaster, wants_images, frames: 0 }
    }

    fn publish(&mut self, event: TrackingSubscriberInput) -> Result<(), AforaError> {
        self.broadcaster.notify(Arc::new(event))
    }

    pub fn start(&mut self, info: Arc<VideoInfo>) -> Result<(), AforaError> {
        self.publish(TrackingSubscriberInput::StreamStarted(info))
    }

    pub fn on_frame(&mut self, frame: Arc<Frame>, detections: Vec<Detection>) -> Result<(), AforaError> {
        let index = frame.index;
        let tracks = stacktrace!("tracking", "pipeline", frame = index, {
            self.tracker.update(TrackingInput { frame: frame.clone(), detections })
        })?;
        self.frames += 1;

        stacktrace!("broadcast_frame", "pipeline", frame = index, {
            self.publish(TrackingSubscriberInput::FrameTracks(Arc::new(FrameTracks {
                frame_index: frame.index,
                pts_us: frame.pts_us,
                tracks,
            })))?;
            if self.wants_images {
                self.publish(TrackingSubscriberInput::FrameImage(frame))?;
            }
            for ended in self.tracker.take_ended() {
                self.publish(TrackingSubscriberInput::TrackEnded(ended))?;
            }
            Ok::<_, AforaError>(())
        })
    }

    /// Publica el fin del video según `result` y cierra los suscriptores. Devuelve el
    /// primer error: el del procesamiento, el de un suscriptor o el de la publicación final.
    pub fn finish(&mut self, result: Result<(), AforaError>) -> Result<u64, AforaError> {
        let frames = self.frames;
        let end = match &result {
            Ok(()) => StreamEnd::Completed { frames },
            Err(e) => StreamEnd::Failed { frames, error: e.to_string() },
        };
        let end_published = (|| {
            for ended in self.tracker.finish() {
                self.publish(TrackingSubscriberInput::TrackEnded(ended))?;
            }
            self.publish(TrackingSubscriberInput::StreamEnded(end))
        })();
        // El error de un suscriptor explica mejor la falla que "el canal se cerró".
        self.broadcaster.shutdown()?;
        result?;
        end_published?;
        Ok(frames)
    }
}

