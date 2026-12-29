use std::sync::Arc;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::domain::preprocess_spec::{PreprocessSpec, ResizeMode};
use afora_core::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};
use afora_core::features::detector::ports::tensor_base::{TensorDType, TensorData, TensorLayout, TensorSpec};
use afora_core::features::detector::ports::tensor_input::TensorInput;
use afora_core::shared::domain::frame::Frame;
use afora_core::shared::utilities::letterbox_transform::LetterboxTransform;
use afora_core::stacktrace;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::{Gpu, GpuNv12, GpuTensor, cuda_err};

/// Lleva un lote de frames NV12 que ya están en la GPU al tensor f32 NCHW del modelo, con
/// un lanzamiento del kernel por frame, y lo entrega en la GPU.
pub struct CudaPreprocessor {
    gpu: Arc<Gpu>,
    spec: PreprocessSpec,
    batch: i64,
    side: u32,
}

impl CudaPreprocessor {
    pub(crate) fn new(gpu: Arc<Gpu>, config: PreprocessorConfig) -> Result<Self, AforaError> {
        let t = &config.target_spec;
        if (t.dtype, t.layout) != (TensorDType::F32, TensorLayout::Nchw) {
            return Err(AforaError::PreprocessError(format!(
                "detection.gpu_preprocess: solo modelos de entrada f32 NCHW (el modelo pide {:?} {:?})",
                t.dtype, t.layout
            )));
        }
        Ok(Self { gpu, spec: config.family, batch: t.shape[0], side: t.shape[2] as u32 })
    }
}

impl Preprocessor for CudaPreprocessor {
    fn preprocess(&self, frames: Vec<Arc<Frame>>) -> Result<TensorInput, AforaError> {
        let side = self.side as usize;
        let per_frame = 3 * side * side;
        let stream = &self.gpu.stream;
        // SAFETY: el kernel escribe todos los píxeles de cada frame del lote.
        let mut out = unsafe { stream.alloc::<f32>(per_frame * frames.len()) }.map_err(cuda_err("reserva del tensor"))?;
        let grid = self.side.div_ceil(16);
        let cfg = LaunchConfig { grid_dim: (grid, grid, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
        let [m0, m1, m2] = self.spec.mean;
        let [s0, s1, s2] = self.spec.std;
        let side_i = side as i32;

        stacktrace!("cuda_preprocess", "preprocessing", {
            for (i, frame) in frames.iter().enumerate() {
                let img = frame
                    .device
                    .as_ref()
                    .and_then(|d| d.as_any().downcast_ref::<GpuNv12>())
                    .ok_or_else(|| AforaError::PreprocessError("detection.gpu_preprocess: el frame no está en la GPU".into()))?;
                let lb = match self.spec.resize {
                    ResizeMode::Letterbox => LetterboxTransform::new(frame.original_size(), self.side),
                    ResizeMode::Stretch => LetterboxTransform::stretch(self.side),
                };
                let (pitch, sw, sh, full) = (img.pitch as i32, img.width as i32, img.height as i32, img.full_range as i32);
                let (new_w, new_h) = (lb.new_width as i32, lb.new_height as i32);
                let (pad_x, pad_y) = (lb.pad_x.round() as i32, lb.pad_y.round() as i32);
                let mut dst = out.slice_mut(i * per_frame..(i + 1) * per_frame);
                let mut launch = stream.launch_builder(&self.gpu.kernel);
                launch
                    .arg(&img.buf).arg(&pitch).arg(&sw).arg(&sh).arg(&full)
                    .arg(&mut dst).arg(&side_i).arg(&new_w).arg(&new_h).arg(&pad_x).arg(&pad_y)
                    .arg(&m0).arg(&m1).arg(&m2).arg(&s0).arg(&s1).arg(&s2);
                // SAFETY: los argumentos coinciden en orden y tipo con `nv12_a_tensor`, y
                // `dst` cubre exactamente los 3 * side * side valores que escribe.
                unsafe { launch.launch(cfg) }.map_err(cuda_err("kernel"))?;
            }
            // ONNX Runtime lee el tensor desde su propio stream: tiene que estar terminado.
            stream.synchronize().map_err(cuda_err("preprocesado"))
        })?;

        let s = side as i64;
        let spec = TensorSpec::new(vec![frames.len() as i64, 3, s, s], TensorDType::F32, TensorLayout::Nchw);
        Ok(TensorInput { data: TensorData::Device(Arc::new(GpuTensor::new(out, stream))), spec })
    }

    fn name() -> &'static str {
        "CUDA preprocessor"
    }

    fn batch_size(&self) -> i64 {
        self.batch
    }
}

#[cfg(test)]
mod tests {
    //! Corre solo donde hay GPU (en Vast: `cargo test -p afora-cuda`); sin CUDA se omite.
    use super::*;
    use afora_core::features::detector::domain::preprocess_fallback::PreprocessFallbackPolicy;
    use afora_core::features::detector::domain::preprocess_spec::ResizeFilter;
    use afora_core::features::media_source::domain::device_frames::{DeviceFrameMapper, Nv12Planes};
    use cudarc::driver::DevicePtr;

    use crate::gpu::NvdecMapper;

    const W: usize = 203;
    const H: usize = 122;

    fn nv12() -> Vec<u8> {
        let mut v = vec![0u8; W * H + W * H.div_ceil(2)];
        for y in 0..H {
            for x in 0..W {
                v[y * W + x] = ((x * 7 + y * 3) % 220 + 16) as u8;
            }
        }
        for y in 0..H.div_ceil(2) {
            for x in 0..W {
                v[W * H + y * W + x] = ((x * 5 + y * 11) % 200 + 20) as u8;
            }
        }
        v
    }

    /// Misma cuenta que `nv12_a_tensor`, en la CPU.
    fn reference(src: &[u8], pitch: usize, full: bool, side: usize, lb: &LetterboxTransform, spec: &PreprocessSpec) -> Vec<f32> {
        let (sw, sh) = (W as i32, H as i32);
        let (new_w, new_h) = (lb.new_width as i32, lb.new_height as i32);
        let (pad_x, pad_y) = (lb.pad_x.round() as i32, lb.pad_y.round() as i32);
        let plane = side * side;
        let mut out = vec![0f32; 3 * plane];
        for y in 0..side as i32 {
            for x in 0..side as i32 {
                let (mut r, mut g, mut b) = (114f32, 114f32, 114f32);
                let (lx, ly) = (x - pad_x, y - pad_y);
                if lx >= 0 && ly >= 0 && lx < new_w && ly < new_h {
                    let (fx, fy) = (sw as f32 / new_w as f32, sh as f32 / new_h as f32);
                    let (nx, ny) = ((fx.ceil() as i32).max(1), (fy.ceil() as i32).max(1));
                    let (mut yy, mut uu, mut vv) = (0f32, 0f32, 0f32);
                    for j in 0..ny {
                        let sy = (sh - 1).min(((ly as f32 + (j as f32 + 0.5) / ny as f32) * fy) as i32) as usize;
                        for i in 0..nx {
                            let sx = (sw - 1).min(((lx as f32 + (i as f32 + 0.5) / nx as f32) * fx) as i32) as usize;
                            yy += src[sy * pitch + sx] as f32;
                            let c = pitch * H + (sy >> 1) * pitch + (sx & !1);
                            uu += src[c] as f32;
                            vv += src[c + 1] as f32;
                        }
                    }
                    let n = (nx * ny) as f32;
                    yy /= n;
                    uu = uu / n - 128.0;
                    vv = vv / n - 128.0;
                    if !full {
                        yy = 1.164383 * (yy - 16.0);
                        uu *= 1.138393;
                        vv *= 1.138393;
                    }
                    r = (yy + 1.402 * vv).clamp(0.0, 255.0);
                    g = (yy - 0.344136 * uu - 0.714136 * vv).clamp(0.0, 255.0);
                    b = (yy + 1.772 * uu).clamp(0.0, 255.0);
                }
                let o = y as usize * side + x as usize;
                out[o] = (r / 255.0 - spec.mean[0]) / spec.std[0];
                out[plane + o] = (g / 255.0 - spec.mean[1]) / spec.std[1];
                out[2 * plane + o] = (b / 255.0 - spec.mean[2]) / spec.std[2];
            }
        }
        out
    }

    #[test]
    fn kernel_matches_reference_for_letterbox_and_stretch() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return eprintln!("omitida, sin CUDA: {e}"),
        };
        let host = nv12();
        let surface = gpu.stream.clone_htod(&host).unwrap();
        let (base, _) = surface.device_ptr(&gpu.stream);
        let mapper = NvdecMapper { gpu: gpu.clone() };
        let side = 64usize;
        let cases = [
            (ResizeMode::Letterbox, false, [0.0; 3], [1.0; 3]),
            (ResizeMode::Stretch, true, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ];
        for (resize, full, mean, std) in cases {
            let planes = Nv12Planes {
                y: base,
                uv: base + (W * H) as u64,
                pitch_y: W,
                pitch_uv: W,
                width: W as u32,
                height: H as u32,
                full_range: full,
            };
            let image = mapper.map(&planes).unwrap();
            let frame = Arc::new(Frame { index: 0, pts: 0, pts_us: 0, width: W as u32, height: H as u32, data: vec![], device: Some(image) });
            let spec = PreprocessSpec { resize, filter: ResizeFilter::Bilinear, mean, std };
            let pre = CudaPreprocessor::new(gpu.clone(), PreprocessorConfig {
                fallback: PreprocessFallbackPolicy::Error("prueba".into()),
                target_spec: Arc::new(TensorSpec::new(vec![2, 3, side as i64, side as i64], TensorDType::F32, TensorLayout::Nchw)),
                family: spec,
                filter: None,
                on_device: true,
            })
            .unwrap();
            let input = pre.preprocess(vec![frame.clone(), frame]).unwrap();
            assert_eq!(input.spec.shape, vec![2, 3, side as i64, side as i64]);
            let TensorData::Device(buf) = &input.data else { panic!("el tensor debe quedar en la GPU") };
            let mut got = vec![0f32; 2 * 3 * side * side];
            // SAFETY: `buf` tiene exactamente ese número de f32 y sigue vivo en `input`.
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), buf.device_ptr(), got.len() * 4)
                    .result()
                    .unwrap()
            };
            let lb = match resize {
                ResizeMode::Letterbox => LetterboxTransform::new((W as u32, H as u32), side as u32),
                ResizeMode::Stretch => LetterboxTransform::stretch(side as u32),
            };
            // La croma de la "superficie" está pegada a la luma con pitch W; el mapper la
            // compacta con pitch par, que es el que usa la referencia.
            let pitch = (W + 1) & !1;
            let mut compact = vec![0u8; pitch * (H + H.div_ceil(2))];
            for y in 0..H {
                compact[y * pitch..y * pitch + W].copy_from_slice(&host[y * W..y * W + W]);
            }
            for y in 0..H.div_ceil(2) {
                compact[pitch * H + y * pitch..pitch * H + y * pitch + W].copy_from_slice(&host[W * H + y * W..W * H + y * W + W]);
            }
            let want = reference(&compact, pitch, full, side, &lb, &spec);
            for (k, frame_out) in got.chunks(3 * side * side).enumerate() {
                let worst = frame_out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(worst < 1e-3, "{resize:?} frame {k}: diferencia máxima {worst}");
            }
        }
    }
}
