use std::path::{ PathBuf};
use crate::core::afora_error::AforaError;
use crate::features::media_source::adapters::image_source::ImageSource;
use crate::features::media_source::adapters::video_source::VideoSource;
use crate::features::media_source::domain::device_frames::DeviceFrameMapper;
use crate::features::media_source::domain::frame_source::FrameSource;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum MediaSourceChoice {
    Image{path: PathBuf},
    Video {
        path: PathBuf,
        max_frames: Option<i32>,
        nvdec: bool,
        frame_step: u32,
        /// Hilos del decodificador; 0 = uno por núcleo.
        decode_threads: usize,
        /// Con preprocesado en la GPU: los frames de NVDEC se quedan en el dispositivo.
        device_frames: Option<Arc<dyn DeviceFrameMapper>>,
    },
}

pub struct MediaSourceFactory;

impl MediaSourceFactory {
    pub fn build(
        src: MediaSourceChoice,
    ) -> Result<Box<dyn FrameSource>, AforaError> {
        match src {
            MediaSourceChoice::Image{path} => Ok(Box::new(
                ImageSource::new(path),
            )),
            MediaSourceChoice::Video { path, max_frames, nvdec, frame_step, decode_threads, device_frames } => {
                let mut source = VideoSource::open(path, nvdec, decode_threads)?.with_frame_step(frame_step);
                if let Some(mapper) = device_frames {
                    source = source.with_device_frames(mapper);
                }
                if let Some(frames) = max_frames {
                    source = source.with_max_frame_limit(frames)
                }
                Ok(Box::new(source))
            }
        }
    }
}