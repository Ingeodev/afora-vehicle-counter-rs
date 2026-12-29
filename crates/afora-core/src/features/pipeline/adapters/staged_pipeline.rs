use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread;

use crate::core::afora_error::AforaError;
use crate::features::detector::application::detector::{BatchPreparer, DetectionFinisher, Detector, Inferred, Prepared};
use crate::features::media_source::media_source_factory::{MediaSourceChoice, MediaSourceFactory};
use crate::features::pipeline::adapters::tracking_stage::TrackingStage;
use crate::features::pipeline::ports::pipeline::{Pipeline, RunSummary};
use crate::shared::domain::frame::Frame;
use crate::shared::domain::video_info::VideoInfo;
use crate::stacktrace;

type Batch = Vec<Arc<Frame>>;
type Preprocessed = (Batch, Prepared);
type Detected = (Batch, Inferred);

/// Lotes en espera entre dos etapas. Con 0 (cita) cada etapa entrega su lote cuando la
/// siguiente lo toma: igual de rápido en CPU que con 1 y con un lote menos de frames
/// completos en memoria por canal (unos 88 MB con 8 frames a 1440p).
const QUEUE_BATCHES: usize = 0;

/// Pipeline por etapas: un hilo lector (decodificación y RGB), un hilo de preprocesado
/// (letterbox con rayon), un hilo detector (solo inferencia) y el postproceso, el tracking
/// y la publicación en el hilo que llama a `run`, unidos por canales con límite. Así la
/// inferencia de un lote se solapa con la lectura y el preprocesado de los siguientes y con
/// el postproceso del anterior.
pub struct StagedPipeline<'a> {
    media_source: MediaSourceChoice,
    detector: &'a mut Detector,
    stage: TrackingStage,
    video_info: Arc<VideoInfo>,
}

impl<'a> StagedPipeline<'a> {
    pub fn new(
        media_source: MediaSourceChoice,
        detector: &'a mut Detector,
        stage: TrackingStage,
        video_info: Arc<VideoInfo>,
    ) -> Self {
        Self { media_source, detector, stage, video_info }
    }

    /// Devuelve el resultado y las advertencias de la fuente.
    fn process(&mut self) -> (Result<(), AforaError>, Vec<String>) {
        if let Err(e) = self.stage.start(self.video_info.clone()) {
            return (Err(e), Vec::new());
        }
        let batch_size = self.detector.batch_size().max(1) as usize;
        let (to_preprocess, from_reader) = sync_channel(QUEUE_BATCHES);
        let (to_detector, from_preprocess) = sync_channel(QUEUE_BATCHES);
        let (to_tracking, from_detector) = sync_channel(QUEUE_BATCHES);
        let preparer = self.detector.preparer();
        let choice = self.media_source.clone();
        let finisher = self.detector.finisher();
        let detector = &mut *self.detector;
        let stage = &mut self.stage;

        thread::scope(|s| {
            let reader = thread::Builder::new()
                .name("reader".into())
                .spawn_scoped(s, move || read_batches(choice, batch_size, to_preprocess));
            let preprocessing = thread::Builder::new()
                .name("preprocess".into())
                .spawn_scoped(s, move || preprocess_batches(&preparer, from_reader, to_detector));
            let detecting = thread::Builder::new()
                .name("detector".into())
                .spawn_scoped(s, move || detect_batches(detector, from_preprocess, to_tracking));
            let reader = match (reader, preprocessing, detecting) {
                (Ok(r), Ok(_), Ok(_)) => r,
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                    let msg = format!("no se pudo crear un hilo del pipeline: {e}");
                    return (Err(AforaError::ConfigurationError(msg)), Vec::new());
                }
            };
            // Al volver (fin o error) se suelta `from_detector`: cada etapa anterior ve su
            // canal cerrado y termina.
            let result = track_batches(stage, &finisher, from_detector);
            // Un pánico del lector se propaga como el de cualquier hilo del scope.
            let warnings = reader.join().unwrap_or_default();
            (result, warnings)
        })
    }
}

/// Abre la fuente y lee lotes hasta el fin del video, un error o que el detector deje de
/// recibir. Devuelve las advertencias de la fuente.
fn read_batches(choice: MediaSourceChoice, batch_size: usize, out: SyncSender<Result<Batch, AforaError>>) -> Vec<String> {
    let mut source = match MediaSourceFactory::build(choice) {
        Ok(source) => source,
        Err(e) => {
            let _ = out.send(Err(e));
            return Vec::new();
        }
    };
    let mut next_index = 0u64;
    loop {
        let mut batch = Vec::with_capacity(batch_size);
        while batch.len() < batch_size {
            match stacktrace!("get_frame", "pipeline", frame = next_index, source.next()) {
                Some(Ok(frame)) => {
                    next_index += 1;
                    batch.push(Arc::new(frame));
                }
                Some(Err(e)) => {
                    let _ = out.send(Err(e));
                    return source.warnings();
                }
                None => break,
            }
        }
        if batch.is_empty() || out.send(Ok(batch)).is_err() {
            return source.warnings();
        }
    }
}

fn preprocess_batches(
    preparer: &BatchPreparer,
    input: Receiver<Result<Batch, AforaError>>,
    out: SyncSender<Result<Preprocessed, AforaError>>,
) {
    for batch in input {
        let prepared = batch.and_then(|batch| {
            let prepared = preparer.prepare(batch.clone())?;
            Ok((batch, prepared))
        });
        let failed = prepared.is_err();
        if out.send(prepared).is_err() || failed {
            return;
        }
    }
}

fn detect_batches(
    detector: &mut Detector,
    input: Receiver<Result<Preprocessed, AforaError>>,
    out: SyncSender<Result<Detected, AforaError>>,
) {
    for prepared in input {
        let detected = prepared.and_then(|(batch, prepared)| {
            let first = batch[0].index;
            let inferred = stacktrace!("detection", "pipeline", frame = first, detector.run(prepared))?;
            Ok((batch, inferred))
        });
        let failed = detected.is_err();
        if out.send(detected).is_err() || failed {
            return;
        }
    }
}

fn track_batches(
    stage: &mut TrackingStage,
    finisher: &DetectionFinisher,
    input: Receiver<Result<Detected, AforaError>>,
) -> Result<(), AforaError> {
    for detected in input {
        let (batch, inferred) = detected?;
        let detections = finisher.finish(inferred)?;
        for (frame, detections) in batch.into_iter().zip(detections) {
            // La muestra del profiling se ancla en la última etapa: empieza cuando el tracking
            // llega al frame de inicio, con las etapas anteriores ya trabajando por delante.
            crate::shared::profiling::reach_frame(frame.index);
            stage.on_frame(frame, detections)?;
        }
    }
    Ok(())
}

impl Pipeline for StagedPipeline<'_> {
    fn run(&mut self) -> Result<RunSummary, AforaError> {
        let (result, warnings) = self.process();
        let frames = self.stage.finish(result)?;
        Ok(RunSummary { frames, warnings })
    }
}
