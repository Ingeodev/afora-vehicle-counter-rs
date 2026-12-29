use std::sync::Arc;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::domain::preprocess_spec::{PreprocessSpec, ResizeFilter, ResizeMode};
use afora_core::features::detector::ports::preprocessor::{Preprocessor, PreprocessorConfig};
use afora_core::features::detector::ports::tensor_base::{TensorDType, TensorData, TensorLayout, TensorSpec};
use afora_core::features::detector::ports::tensor_input::TensorInput;
use afora_core::shared::domain::frame::Frame;
use afora_core::shared::utilities::letterbox_transform::LetterboxTransform;
use afora_core::stacktrace;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::{Gpu, GpuTensor, GpuYuv, cuda_err};

/// Lleva un lote de frames YUV que ya están en la GPU al tensor f32 NCHW del modelo, con
/// un lanzamiento del kernel por frame, y lo entrega en la GPU.
pub struct CudaPreprocessor {
    gpu: Arc<Gpu>,
    spec: PreprocessSpec,
    batch: i64,
    side: u32,
    /// Núcleo de escalado de `nv12_a_tensor`.
    filter: i32,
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
        let filter = match config.family.filter {
            ResizeFilter::Bilinear => 0,
            ResizeFilter::Cubic => 1,
            ResizeFilter::Linear => 2,
            ResizeFilter::Nearest => {
                return Err(AforaError::PreprocessError("detection.gpu_preprocess: el filtro Nearest no está en la GPU".into()));
            }
        };
        Ok(Self { gpu, spec: config.family, batch: t.shape[0], side: t.shape[2] as u32, filter })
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
                    .and_then(|d| d.as_any().downcast_ref::<GpuYuv>())
                    .ok_or_else(|| AforaError::PreprocessError("detection.gpu_preprocess: el frame no está en la GPU".into()))?;
                let lb = match self.spec.resize {
                    ResizeMode::Letterbox => LetterboxTransform::new(frame.original_size(), self.side),
                    ResizeMode::Stretch => LetterboxTransform::stretch(self.side),
                };
                let (pitch, sw, sh) = (img.pitch as i32, img.width as i32, img.height as i32);
                let (full, planar) = (img.full_range as i32, img.planar as i32);
                let (new_w, new_h) = (lb.new_width as i32, lb.new_height as i32);
                let (pad_x, pad_y) = (lb.pad_x.round() as i32, lb.pad_y.round() as i32);
                let mut dst = out.slice_mut(i * per_frame..(i + 1) * per_frame);
                let mut launch = stream.launch_builder(&self.gpu.kernel);
                launch
                    .arg(&img.buf).arg(&pitch).arg(&sw).arg(&sh).arg(&full).arg(&planar)
                    .arg(&mut dst).arg(&side_i).arg(&new_w).arg(&new_h).arg(&pad_x).arg(&pad_y).arg(&self.filter)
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
    use afora_core::features::media_source::domain::device_frames::{DeviceFrameMapper, Yuv420, Yuv420Planes};
    use afora_core::features::detector::adapters::preprocessor_adapters::cpu::CPUPreprocessor;
    use cudarc::driver::DevicePtr;

    use crate::gpu::NvdecMapper;

    /// Ancho impar a propósito: ejercita el pitch par y la croma redondeada hacia arriba.
    const W: usize = 203;
    const H: usize = 122;
    const CW: usize = W.div_ceil(2);
    const CH: usize = H.div_ceil(2);

    fn luma(x: usize, y: usize) -> u8 {
        ((x * 7 + y * 3) % 220 + 16) as u8
    }

    fn chroma(x: usize, y: usize, v: bool) -> u8 {
        ((x * 5 + y * 11 + if v { 37 } else { 0 }) % 200 + 20) as u8
    }

    /// RGB24 de los planos con la conversión del kernel: el frame que recibiría la CPU.
    fn rgb(full: bool) -> Vec<u8> {
        let u8c = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        let mut out = Vec::with_capacity(W * H * 3);
        for y in 0..H {
            for x in 0..W {
                let mut yy = luma(x, y) as f32;
                let mut uu = chroma(x >> 1, y >> 1, false) as f32 - 128.0;
                let mut vv = chroma(x >> 1, y >> 1, true) as f32 - 128.0;
                if !full {
                    yy = 1.164383 * (yy - 16.0);
                    uu *= 1.138393;
                    vv *= 1.138393;
                }
                out.extend([u8c(yy + 1.402 * vv), u8c(yy - 0.344136 * uu - 0.714136 * vv), u8c(yy + 1.772 * uu)]);
            }
        }
        out
    }

    #[test]
    fn kernel_matches_cpu_preprocessor_for_nv12_and_i420() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return eprintln!("omitida, sin CUDA: {e}"),
        };
        // "Superficie de NVDEC": NV12 con pitch alineado (par y mayor que el ancho), como las reales.
        const SP: usize = 256;
        let mut nv12 = vec![0u8; SP * H + SP * CH];
        let mut y_plane = vec![0u8; W * H];
        let (mut u, mut v) = (vec![0u8; CW * CH], vec![0u8; CW * CH]);
        for y in 0..H {
            for x in 0..W {
                nv12[y * SP + x] = luma(x, y);
                y_plane[y * W + x] = luma(x, y);
            }
        }
        for y in 0..CH {
            for x in 0..CW {
                nv12[SP * H + y * SP + 2 * x] = chroma(x, y, false);
                nv12[SP * H + y * SP + 2 * x + 1] = chroma(x, y, true);
                u[y * CW + x] = chroma(x, y, false);
                v[y * CW + x] = chroma(x, y, true);
            }
        }
        let surface = gpu.stream.clone_htod(&nv12).unwrap();
        let (base, _) = surface.device_ptr(&gpu.stream);
        let mapper = NvdecMapper { gpu: gpu.clone() };
        let side = 64usize;
        // Bilinear + letterbox es YOLO11; Cubic + stretch, PP-YOLOE (con ImageNet, PicoDet).
        let cases = [
            ("nv12", ResizeMode::Letterbox, ResizeFilter::Bilinear, false, [0.0; 3], [1.0; 3]),
            ("nv12", ResizeMode::Stretch, ResizeFilter::Cubic, false, [0.0; 3], [1.0; 3]),
            ("i420", ResizeMode::Stretch, ResizeFilter::Cubic, true, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ("i420", ResizeMode::Letterbox, ResizeFilter::Bilinear, false, [0.0; 3], [1.0; 3]),
            ("i420", ResizeMode::Stretch, ResizeFilter::Linear, false, [0.0; 3], [1.0; 3]),
        ];
        for (layout, resize, filter, full, mean, std) in cases {
            let planes = match layout {
                "nv12" => Yuv420Planes::Nv12Device { y: base, uv: base + (SP * H) as u64, pitch_y: SP, pitch_uv: SP },
                _ => Yuv420Planes::I420Host { y: (&y_plane, W), u: (&u, CW), v: (&v, CW) },
            };
            let image = mapper.map(&Yuv420 { planes, width: W as u32, height: H as u32, full_range: full }).unwrap();
            let frame = Arc::new(Frame { index: 0, pts: 0, pts_us: 0, width: W as u32, height: H as u32, data: vec![], device: Some(image) });
            let spec = PreprocessSpec { resize, filter, mean, std };
            let config = |on_device| PreprocessorConfig {
                fallback: PreprocessFallbackPolicy::Error("prueba".into()),
                target_spec: Arc::new(TensorSpec::new(vec![2, 3, side as i64, side as i64], TensorDType::F32, TensorLayout::Nchw)),
                family: spec,
                filter: None,
                on_device,
            };
            let pre = CudaPreprocessor::new(gpu.clone(), config(true)).unwrap();
            let input = pre.preprocess(vec![frame.clone(), frame.clone()]).unwrap();
            assert_eq!(input.spec.shape, vec![2, 3, side as i64, side as i64]);
            let TensorData::Device(buf) = &input.data else { panic!("el tensor debe quedar en la GPU") };
            let mut got = vec![0f32; 2 * 3 * side * side];
            // SAFETY: `buf` tiene exactamente ese número de f32 y sigue vivo en `input`.
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), buf.device_ptr(), got.len() * 4)
                    .result()
                    .unwrap()
            };
            let cpu_frame = Arc::new(Frame { data: rgb(full), device: None, ..(*frame).clone() });
            let cpu = CPUPreprocessor::create(config(false)).preprocess(vec![cpu_frame.clone(), cpu_frame]).unwrap();
            let want = cpu.data.as_f32();
            // El kernel redondea en flotante y la CPU en punto fijo: a lo sumo un nivel de u8.
            let tol = 1.01 / 255.0 / std.iter().cloned().fold(1.0f32, f32::min);
            let worst = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let off = got.iter().zip(want.iter()).filter(|(a, b)| (*a - *b).abs() > 1e-4).count();
            eprintln!("{layout} {resize:?} {filter:?}: máxima {worst}, {off} de {} valores distintos", got.len());
            assert!(worst <= tol, "{layout} {resize:?} {filter:?}: diferencia máxima {worst} > {tol}");
        }
    }
}
