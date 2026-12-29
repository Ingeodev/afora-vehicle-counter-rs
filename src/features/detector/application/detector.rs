use std::sync::Arc;
use crate::core::afora_error::AforaError;
use crate::features::detector::adapters::postprocessor_adapters::PostprocessorImpl;
use crate::features::detector::adapters::preprocessor_adapters::PreprocessorImpl;
use crate::features::detector::adapters::runtime_adapters::RuntimeImpl;
use crate::features::detector::domain::detection::Detection;
use crate::features::detector::ports::inference_runtime::{InferenceRuntime, InferenceRuntimeConfig};
use crate::features::detector::ports::postprocessor::{Postprocessor, PostprocessorConfig};
use crate::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};
use crate::features::detector::ports::model_family::ModelFamily;
use crate::features::detector::ports::tensor_output::TensorOutput;
use crate::shared::domain::frame::Frame;
use crate::stacktrace;

pub struct Detector {
    pub(crate) preprocessor: PreprocessorImpl,
    runtime: RuntimeImpl,
    finisher: DetectionFinisher,
    input_side: u32,
}

/// Salida cruda de la inferencia de un lote, pendiente de postproceso.
pub struct Inferred {
    output: TensorOutput,
    /// Frames reales del lote, sin el relleno.
    real_len: usize,
    original_size: (u32, u32),
}

/// Postproceso de un lote inferido: decodifica las cajas, descarta el relleno y filtra
/// las clases. Va aparte del `Detector` para correr en otro hilo que la inferencia.
#[derive(Clone)]
pub struct DetectionFinisher {
    postprocessor: Arc<PostprocessorImpl>,
    /// Ids de clase que se conservan; `None` conserva todas.
    kept_classes: Option<Arc<[u32]>>,
}

impl DetectionFinisher {
    pub fn finish(&self, inferred: Inferred) -> Result<Vec<Vec<Detection>>, AforaError> {
        let mut detections = stacktrace!("detection_postprocessing", "detect",
            self.postprocessor.postprocess(inferred.output, inferred.original_size)
        )?;
        detections.truncate(inferred.real_len);
        if let Some(kept) = &self.kept_classes {
            for d in &mut detections {
                d.retain(|det| kept.contains(&det.class_id));
            }
        }
        Ok(detections)
    }
}

impl Detector {
    pub fn new(
        preprocessor_config: PreprocessorConfig,
        runtime_config: InferenceRuntimeConfig,
        postprocessor_config: PostprocessorConfig,
    ) -> Result<Detector, AforaError> {
        let runtime = RuntimeImpl::load(runtime_config)?;
        let runtime_spec = runtime.input_spec();
        
        

        if !runtime_spec.matches_logical_shape(
            postprocessor_config.batch_size,
            3,
            postprocessor_config.input_side,
            postprocessor_config.input_side,
        ) {
            return Err(AforaError::ShapeMismatch {
                expected: (
                    postprocessor_config.batch_size,
                    3,
                    postprocessor_config.input_side,
                    postprocessor_config.input_side,
                ),
                actual: runtime_spec.shape.clone(),
            });
        }
        
        let mut  preprocess_tensor_spec = runtime_spec.clone();

        //TODO: Ajustar las opciones porque cambian con el tipo de layout
        preprocess_tensor_spec.shape[0] = postprocessor_config.batch_size as i64;
        preprocess_tensor_spec.shape[2] = postprocessor_config.input_side as i64;
        preprocess_tensor_spec.shape[1] = postprocessor_config.input_side as i64;

        let preprocessor = PreprocessorImpl::create(PreprocessorConfig {
            target_spec: Arc::new(preprocess_tensor_spec),
            fallback: preprocessor_config.fallback,
            family: PostprocessorImpl::preprocess_spec(),
        });

        let input_side = postprocessor_config.input_side;
        let postprocessor = PostprocessorImpl::create(postprocessor_config);

        Ok(Self {
            preprocessor,
            runtime,
            finisher: DetectionFinisher { postprocessor: Arc::new(postprocessor), kept_classes: None },
            input_side,
        })
    }

    /// Conserva solo las detecciones de estas clases (ids del modelo).
    pub fn set_kept_classes(&mut self, kept: Option<Vec<u32>>) {
        self.finisher.kept_classes = kept.map(Into::into);
    }

    /// Postproceso que completa lo que devuelve `infer`, para usarlo desde otro hilo.
    pub fn finisher(&self) -> DetectionFinisher {
        self.finisher.clone()
    }

    /// Detecta sobre un lote de frames y devuelve una lista de detecciones por frame,
    /// en el mismo orden. Acepta lotes más chicos que el del modelo (el último de un video).
    pub fn detect(&mut self, frames: Vec<Arc<Frame>>) -> Result<Vec<Vec<Detection>>, AforaError> {
        let inferred = self.infer(frames)?;
        self.finisher.finish(inferred)
    }

    /// Preprocesa e infiere un lote; el postproceso queda para `DetectionFinisher::finish`.
    pub fn infer(&mut self, mut frames: Vec<Arc<Frame>>) -> Result<Inferred, AforaError> {
        if frames.is_empty() {
            return Err(AforaError::PreprocessError(
                "El batch está vacío".into(),
            ));
        }

        let real_len = pad_batch(&mut frames, self.runtime.input_spec().shape[0]);

        let image = stacktrace!("detection_preprocessing", "detect",
            self.preprocessor.preprocess(frames.clone())
        )?;
        let extra = PostprocessorImpl::extra_inputs(&frames, self.input_side);

        let output = stacktrace!("detection_inference", "detect",
            self.runtime.run(&image, &extra)
        )?;

        Ok(Inferred { output, real_len, original_size: frames[0].original_size() })
    }
}

/// Si el modelo tiene lote fijo (`model_batch > 0`) y llegan menos frames, completa el lote
/// repitiendo el último frame (clona el `Arc`, no la imagen). Devuelve cuántos frames eran
/// reales, para descartar después las detecciones del relleno. Con lote dinámico no cambia nada.
fn pad_batch(frames: &mut Vec<Arc<Frame>>, model_batch: i64) -> usize {
    let real_len = frames.len();
    if model_batch > 0 && real_len < model_batch as usize
        && let Some(last) = frames.last().cloned()
    {
        frames.resize(model_batch as usize, last);
    }
    real_len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(n: u64) -> Vec<Arc<Frame>> {
        (0..n)
            .map(|index| Arc::new(Frame { index, pts: 0, pts_us: 0, width: 1, height: 1, data: vec![0; 3] }))
            .collect()
    }

    #[test]
    fn fixed_batch_is_padded_with_the_last_frame() {
        let mut batch = frames(2);
        assert_eq!(pad_batch(&mut batch, 4), 2);
        let indices: Vec<u64> = batch.iter().map(|f| f.index).collect();
        assert_eq!(indices, [0, 1, 1, 1]);
        assert!(Arc::ptr_eq(&batch[1], &batch[3]), "el relleno no copia la imagen");
    }

    #[test]
    fn full_or_dynamic_batch_is_untouched() {
        let mut full = frames(4);
        assert_eq!(pad_batch(&mut full, 4), 4);
        assert_eq!(full.len(), 4);

        let mut dynamic = frames(2);
        assert_eq!(pad_batch(&mut dynamic, -1), 2);
        assert_eq!(dynamic.len(), 2);
    }
}