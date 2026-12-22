use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{
    FrameTracks, StreamEnd, TrackEnded, TrackingSubscriberInput,
};
use crate::shared::domain::frame::Frame;
use crate::shared::domain::video_info::VideoInfo;

/// Consume los eventos del núcleo en su propio hilo (guardar, dibujar, contar...).
/// NO modifica el núcleo ni a otros suscriptores; su memoria depende de los tracks
/// activos, no de la duración del video.
pub trait TrackingSubscriber: 'static {
    fn on_stream_started(&mut self, _info: &VideoInfo) -> Result<(), AforaError> {
        Ok(())
    }

    fn on_frame_tracks(&mut self, tracks: Arc<FrameTracks>) -> Result<(), AforaError>;

    fn on_track_ended(&mut self, _ended: TrackEnded) -> Result<(), AforaError> {
        Ok(())
    }

    /// Solo se llama si la elección del suscriptor declaró que necesita imágenes.
    fn on_frame_image(&mut self, _frame: Arc<Frame>) -> Result<(), AforaError> {
        Ok(())
    }

    fn on_stream_ended(&mut self, _end: &StreamEnd) -> Result<(), AforaError> {
        Ok(())
    }

    fn notify_event(&mut self, event: Arc<TrackingSubscriberInput>) -> Result<(), AforaError> {
        match event.as_ref() {
            TrackingSubscriberInput::StreamStarted(info) => self.on_stream_started(info),
            TrackingSubscriberInput::FrameTracks(tracks) => self.on_frame_tracks(tracks.clone()),
            TrackingSubscriberInput::TrackEnded(ended) => self.on_track_ended(*ended),
            TrackingSubscriberInput::FrameImage(frame) => self.on_frame_image(frame.clone()),
            TrackingSubscriberInput::StreamEnded(end) => self.on_stream_ended(end),
        }
    }
}
