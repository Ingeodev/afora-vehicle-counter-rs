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

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::features::tracker::domain::track_ended::TrackEnded;
    use crate::features::tracker::domain::tracking_output::TrackingOutput;

    struct NoTracks;
    impl Tracker for NoTracks {
        fn update(&mut self, _: TrackingInput) -> Result<Vec<TrackingOutput>, AforaError> {
            Ok(Vec::new())
        }
        fn take_ended(&mut self) -> Vec<TrackEnded> {
            Vec::new()
        }
        fn finish(&mut self) -> Vec<TrackEnded> {
            Vec::new()
        }
    }

    /// Cuenta las imágenes publicadas.
    struct Counting {
        wants_images: bool,
        images: Arc<Mutex<usize>>,
    }
    impl SubscriberBroadcast for Counting {
        fn notify(&mut self, input: Arc<TrackingSubscriberInput>) -> Result<(), AforaError> {
            if matches!(*input, TrackingSubscriberInput::FrameImage(_)) {
                *self.images.lock().unwrap() += 1;
            }
            Ok(())
        }
        fn wants_images(&self) -> bool {
            self.wants_images
        }
        fn shutdown(&mut self) -> Result<(), AforaError> {
            Ok(())
        }
    }

    fn images_published(wants_images: bool) -> usize {
        let images = Arc::new(Mutex::new(0));
        let broadcaster = Box::new(Counting { wants_images, images: images.clone() });
        let mut stage = TrackingStage::new(Box::new(NoTracks), broadcaster);
        for index in 0..3 {
            let frame = Arc::new(Frame { index, pts: 0, pts_us: index as i64, width: 1, height: 1, data: vec![0; 3], device: None });
            stage.on_frame(frame, Vec::new()).unwrap();
        }
        assert_eq!(stage.finish(Ok(())).unwrap(), 3);
        *images.lock().unwrap()
    }

    /// Prueba de la fase 10: sin suscriptor de video no circula ninguna imagen.
    #[test]
    fn frame_images_only_circulate_when_a_subscriber_wants_them() {
        assert_eq!(images_published(false), 0);
        assert_eq!(images_published(true), 3);
    }
}
