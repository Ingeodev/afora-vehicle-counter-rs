use std::path::PathBuf;
use crate::core::afora_error::AforaError;
use crate::features::tracking_suscribers::adapters::logger_subscriber::LoggerSubscriber;
use crate::features::tracking_suscribers::adapters::video_writer_subscriber::VideoWriterSubscriber;
#[cfg(feature = "aftrk")]
use crate::features::tracking_suscribers::adapters::aftrk_writer_subscriber::{AftrkWriterConfig, AftrkWriterSubscriber};
use crate::features::tracking_suscribers::ports::tracking_subscriber::TrackingSubscriber;

pub enum TrackerSubscriberChoice {
    Logger,
    VideoWriter {
        output_path: PathBuf,
        width: u32,
        height: u32,
        fps: u32,
        crf: u32,
    },
    #[cfg(feature = "aftrk")]
    Aftrk(Box<AftrkWriterConfig>),
}

impl TrackerSubscriberChoice {
    /// Si el suscriptor necesita la imagen de cada frame (evento FrameImage).
    pub fn wants_images(&self) -> bool {
        matches!(self, TrackerSubscriberChoice::VideoWriter { .. })
    }

    /// Nombre del hilo del suscriptor (se ve en el profiling).
    pub fn name(&self) -> &'static str {
        match self {
            TrackerSubscriberChoice::Logger => "sub-logger",
            TrackerSubscriberChoice::VideoWriter { .. } => "sub-video",
            #[cfg(feature = "aftrk")]
            TrackerSubscriberChoice::Aftrk(_) => "sub-aftrk",
        }
    }
}

pub struct TrackerSubscriberFactory;

impl TrackerSubscriberFactory {
    pub fn build(
        subscriber_choice: TrackerSubscriberChoice,
    ) -> Result<Box<dyn TrackingSubscriber>, AforaError> {
        match subscriber_choice {
            TrackerSubscriberChoice::Logger => Ok(Box::new(
                LoggerSubscriber::new()
            )),
            
            TrackerSubscriberChoice::VideoWriter {         
                output_path,
                width ,
                height,
                fps,
                crf} => Ok(Box::new(
                VideoWriterSubscriber::new(output_path, width, height, fps, crf)?
            )),
            #[cfg(feature = "aftrk")]
            TrackerSubscriberChoice::Aftrk(cfg) => Ok(Box::new(AftrkWriterSubscriber::new(*cfg))),
            
        }
    }
}