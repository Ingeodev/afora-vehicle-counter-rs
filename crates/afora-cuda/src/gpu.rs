use std::any::Any;
use std::fmt;
use std::sync::Arc;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::ports::tensor_base::DeviceBuffer;
use afora_core::features::media_source::domain::device_frames::{DeviceFrameMapper, Yuv420, Yuv420Planes};
use afora_core::shared::domain::frame::DeviceImage;
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

pub(crate) fn cuda_err(what: &str) -> impl Fn(cudarc::driver::DriverError) -> AforaError + '_ {
    move |e| AforaError::PreprocessError(format!("CUDA, {what}: {e}"))
}

/// Contexto primario del dispositivo (el mismo de FFmpeg y de ONNX Runtime) y el kernel
/// compilado con NVRTC.
///
/// Todo va por el stream nulo (legacy): queda ordenado tras las copias de NVDEC, que FFmpeg
/// hace en ese stream, y cada operación termina con una sincronización explícita antes de
/// entregar memoria a otro dueño (el decodificador o ONNX Runtime).
pub(crate) struct Gpu {
    pub(crate) ctx: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) kernel: CudaFunction,
}

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gpu(cuda:{})", self.ctx.ordinal())
    }
}

impl Gpu {
    pub(crate) fn new(ordinal: usize) -> Result<Arc<Self>, AforaError> {
        let load = |e: String| AforaError::RuntimeLoadError(format!("CUDA en el dispositivo {ordinal}: {e}"));
        // SAFETY: solo intentan abrir libcuda y libnvrtc; sin ellas cudarc entra en pánico al
        // primer uso, así que se comprueba antes para devolver un error.
        if !unsafe { sys::is_culib_present() } {
            return Err(load("no se encontró libcuda (¿hay driver de NVIDIA?)".into()));
        }
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(load("no se encontró libnvrtc (CUDA toolkit)".into()));
        }
        let ctx = CudaContext::new(ordinal).map_err(|e| load(e.to_string()))?;
        // SAFETY: se sincroniza a mano (ver arriba); sin esto cudarc crea dos eventos por búfer.
        unsafe { ctx.disable_event_tracking() };
        let ptx = cudarc::nvrtc::compile_ptx(include_str!("kernel.cu")).map_err(|e| load(e.to_string()))?;
        let kernel = ctx
            .load_module(ptx)
            .and_then(|m| m.load_function("nv12_a_tensor"))
            .map_err(|e| load(e.to_string()))?;
        Ok(Arc::new(Self { stream: ctx.default_stream(), ctx, kernel }))
    }
}

/// Frame YUV 4:2:0 en memoria propia: luma de `height` filas con `pitch` (par) y detrás la
/// croma de `height / 2` filas, NV12 con `pitch` o I420 (U y luego V) con `pitch / 2`.
pub struct GpuYuv {
    pub(crate) buf: CudaSlice<u8>,
    pub(crate) pitch: usize,
    pub(crate) planar: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) full_range: bool,
}

impl fmt::Debug for GpuYuv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuYuv({}x{}, {})", self.width, self.height, if self.planar { "I420" } else { "NV12" })
    }
}

impl DeviceImage for GpuYuv {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Tensor f32 en la GPU que ONNX Runtime lee sin copiarlo.
pub struct GpuTensor {
    // Solo mantiene viva la memoria a la que apunta `ptr`.
    _buf: CudaSlice<f32>,
    ptr: u64,
    device: i32,
}

impl GpuTensor {
    pub(crate) fn new(buf: CudaSlice<f32>, stream: &CudaStream) -> Self {
        let (ptr, _) = buf.device_ptr(stream);
        Self { ptr, device: stream.context().ordinal() as i32, _buf: buf }
    }
}

impl fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuTensor(cuda:{})", self.device)
    }
}

impl DeviceBuffer for GpuTensor {
    fn device_ptr(&self) -> u64 {
        self.ptr
    }

    fn device_id(&self) -> i32 {
        self.device
    }
}

/// Lleva cada frame a un `GpuYuv` propio: copia la superficie de NVDEC (y la devuelve al
/// decodificador) o sube los planos I420 del decodificador por software.
#[derive(Debug)]
pub struct NvdecMapper {
    pub(crate) gpu: Arc<Gpu>,
}

impl DeviceFrameMapper for NvdecMapper {
    fn map(&self, f: &Yuv420<'_>) -> Result<Arc<dyn DeviceImage>, AforaError> {
        let (w, h) = (f.width as usize, f.height as usize);
        let pitch = (w + 1) & !1;
        let (cw, ch) = (pitch / 2, h.div_ceil(2));
        let stream = &self.gpu.stream;
        // Luma más croma: NV12 tiene ch filas de `pitch`; I420, dos planos de ch filas de cw.
        // SAFETY: las copias de abajo escriben todo el búfer antes de que nadie lo lea.
        let mut buf = unsafe { stream.alloc::<u8>(pitch * h + pitch * ch) }.map_err(cuda_err("reserva del frame"))?;
        let planar = {
            let (dst, _rec) = buf.device_ptr_mut(stream);
            let chroma = dst + (pitch * h) as u64;
            match f.planes {
                Yuv420Planes::Nv12Device { y, uv, pitch_y, pitch_uv } => {
                    copy_2d(stream, Src::Device(y), pitch_y, dst, pitch, w, h)?;
                    copy_2d(stream, Src::Device(uv), pitch_uv, chroma, pitch, pitch, ch)?;
                    false
                }
                Yuv420Planes::I420Host { y, u, v } => {
                    check_plane("Y", y, w, h)?;
                    check_plane("U", u, w.div_ceil(2), ch)?;
                    check_plane("V", v, w.div_ceil(2), ch)?;
                    copy_2d(stream, Src::Host(y.0), y.1, dst, pitch, w, h)?;
                    copy_2d(stream, Src::Host(u.0), u.1, chroma, cw, w.div_ceil(2), ch)?;
                    copy_2d(stream, Src::Host(v.0), v.1, chroma + (cw * ch) as u64, cw, w.div_ceil(2), ch)?;
                    true
                }
            }
        };
        stream.synchronize().map_err(cuda_err("copia del frame"))?;
        Ok(Arc::new(GpuYuv { buf, pitch, planar, width: f.width, height: f.height, full_range: f.full_range }))
    }
}

/// Origen de una copia: superficie de NVDEC o plano en la CPU.
enum Src<'a> {
    Device(u64),
    Host(&'a [u8]),
}

/// Un plano de la CPU debe cubrir `rows` filas de `width` bytes con su stride.
fn check_plane(name: &str, (data, stride): (&[u8], usize), width: usize, rows: usize) -> Result<(), AforaError> {
    if stride < width || data.len() < stride * (rows - 1) + width {
        return Err(AforaError::PreprocessError(format!(
            "plano {name}: {} bytes con stride {stride} no cubren {rows} filas de {width}",
            data.len()
        )));
    }
    Ok(())
}

/// Copia `rows` filas de `width` bytes al búfer de dispositivo `dst`, con pitch.
fn copy_2d(stream: &CudaStream, src: Src<'_>, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) -> Result<(), AforaError> {
    let (src_type, src_host, src_device) = match src {
        Src::Device(ptr) => (sys::CUmemorytype::CU_MEMORYTYPE_DEVICE, std::ptr::null(), ptr),
        Src::Host(data) => (sys::CUmemorytype::CU_MEMORYTYPE_HOST, data.as_ptr().cast(), 0),
    };
    // Literal completo: mem::zeroed no vale, CUmemorytype no tiene variante 0.
    let c = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: src_type,
        srcHost: src_host,
        srcDevice: src_device,
        srcArray: std::ptr::null_mut(),
        srcPitch: src_pitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst,
        dstArray: std::ptr::null_mut(),
        dstPitch: dst_pitch,
        WidthInBytes: width,
        Height: rows,
    };
    stream.context().bind_to_thread().map_err(cuda_err("contexto"))?;
    // SAFETY: src (superficie de NVDEC o plano comprobado con check_plane) y dst (búfer
    // propio) cubren `rows` filas de su pitch; el llamador sincroniza antes de soltar el frame.
    unsafe { sys::cuMemcpy2DAsync_v2(&c, stream.cu_stream()) }.result().map_err(cuda_err("copia 2D"))
}
