use std::sync::Arc;

use indicatif::{ProgressBar, ProgressStyle};

use crate::core::afora_error::AforaError;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{FrameTracks, StreamEnd};
use crate::features::tracking_suscribers::ports::tracking_subscriber::TrackingSubscriber;
use crate::shared::domain::video_info::VideoInfo;

/// Muestra el avance del video en la terminal.
pub struct LoggerSubscriber {
    progress: ProgressBar,
}

impl Default for LoggerSubscriber {
    fn default() -> Self {
        Self::new()
    }
}

impl LoggerSubscriber {
    pub fn new() -> Self {
        Self { progress: ProgressBar::hidden() }
    }
}

impl TrackingSubscriber for LoggerSubscriber {
    fn on_stream_started(&mut self, info: &VideoInfo) -> Result<(), AforaError> {
        // Frames estimados a partir de la duración; es solo para la barra.
        let (num, den) = info.fps;
        let estimate = if num > 0 && den > 0 {
            (info.duration_us as f64 / 1e6 * num as f64 / den as f64).round() as u64
        } else {
            0
        };
        self.progress = ProgressBar::new(estimate);
        if let Ok(style) =
            ProgressStyle::with_template("{bar:30.blue} {pos}/{len} frames  {per_sec}  {elapsed_precise}")
        {
            self.progress.set_style(style);
        }
        Ok(())
    }

    fn on_frame_tracks(&mut self, _tracks: Arc<FrameTracks>) -> Result<(), AforaError> {
        self.progress.inc(1);
        Ok(())
    }

    fn on_stream_ended(&mut self, _end: &StreamEnd) -> Result<(), AforaError> {
        self.progress.finish_and_clear();
        Ok(())
    }
}
