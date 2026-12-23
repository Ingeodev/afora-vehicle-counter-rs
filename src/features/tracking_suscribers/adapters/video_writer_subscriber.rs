use std::path::PathBuf;
use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{FrameTracks, StreamEnd, TrackEnded};
use crate::features::tracking_suscribers::ports::tracking_subscriber::TrackingSubscriber;
use crate::features::writter::adapters::video_writter::VideoWriter;
use crate::shared::domain::frame::Frame;
use crate::shared::domain::overlay::Overlay;
use crate::stacktrace;

/// Video etiquetado: dibuja los tracks de cada frame sobre su imagen.
pub struct VideoWriterSubscriber {
    video_writer: VideoWriter,
    /// Tracks del frame actual, a la espera de su imagen (llega justo después).
    pending: Option<Arc<FrameTracks>>,
}

impl VideoWriterSubscriber {
    pub fn new(
        output_path: PathBuf,
        width: u32,
        height: u32,
        fps: u32,
        crf: u32,
        overlay: Overlay,
    ) -> Result<Self, AforaError> {
        let video_writer = VideoWriter::new(output_path, width, height, fps, crf, overlay)?;
        Ok(Self { video_writer, pending: None })
    }
}

impl TrackingSubscriber for VideoWriterSubscriber {
    fn on_frame_tracks(&mut self, tracks: Arc<FrameTracks>) -> Result<(), AforaError> {
        self.pending = Some(tracks);
        Ok(())
    }

    fn on_frame_image(&mut self, frame: Arc<Frame>) -> Result<(), AforaError> {
        let tracks = match self.pending.take() {
            Some(t) if t.frame_index == frame.index => t,
            other => {
                return Err(AforaError::MediaError(format!(
                    "video etiquetado: la imagen del frame {} llegó sin sus tracks (pendientes: {:?})",
                    frame.index,
                    other.map(|t| t.frame_index)
                )));
            }
        };
        stacktrace!("video_write_frame", "subscriber", self.video_writer.write(&frame, &tracks.tracks))
    }

    fn on_track_ended(&mut self, ended: TrackEnded) -> Result<(), AforaError> {
        self.video_writer.end_track(ended.id);
        Ok(())
    }

    fn on_stream_ended(&mut self, _end: &StreamEnd) -> Result<(), AforaError> {
        // También ante un error: así el video queda reproducible hasta donde llegó.
        self.video_writer.finish()
    }
}
