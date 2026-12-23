use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::Detector;
use crate::features::detector::ports::preprocessor::Preprocessor;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::features::media_source::media_source_factory::{MediaSourceChoice, MediaSourceFactory};
use crate::features::pipeline::adapters::tracking_stage::TrackingStage;
use crate::features::pipeline::ports::pipeline::{Pipeline, RunSummary};
use crate::shared::domain::video_info::VideoInfo;
use crate::stacktrace;

/// Fuente → detección → tracking → publicación, frame a frame en un solo hilo.
/// Los suscriptores corren en sus propios hilos.
pub struct SequentialPipeline<'a> {
    media_source: MediaSourceChoice,
    detector: &'a mut Detector,
    stage: TrackingStage,
    video_info: Arc<VideoInfo>,
}

impl<'a> SequentialPipeline<'a> {
    pub fn new(
        media_source: MediaSourceChoice,
        detector: &'a mut Detector,
        stage: TrackingStage,
        video_info: Arc<VideoInfo>,
    ) -> Self {
        Self { media_source, detector, stage, video_info }
    }

    fn process(&mut self, source: &mut dyn FrameSource) -> Result<(), AforaError> {
        let batch_size = self.detector.preprocessor.batch_size().max(1) as usize;
        let mut next_index = 0u64;

        loop {
            crate::shared::profiling::reach_frame(next_index);
            let mut batch = Vec::with_capacity(batch_size);
            while batch.len() < batch_size {
                match stacktrace!("get_frame", "pipeline", frame = next_index, source.next()) {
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
                self.stage.on_frame(frame, detections)?;
            }
        }
    }
}

impl Pipeline for SequentialPipeline<'_> {
    fn run(&mut self) -> Result<RunSummary, AforaError> {
        let mut warnings = Vec::new();
        let result = self.stage.start(self.video_info.clone()).and_then(|()| {
            let mut source = MediaSourceFactory::build(self.media_source.clone())?;
            let result = self.process(source.as_mut());
            warnings = source.warnings();
            result
        });
        let frames = self.stage.finish(result)?;
        Ok(RunSummary { frames, warnings })
    }
}
