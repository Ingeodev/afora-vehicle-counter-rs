use std::any::Any;
use std::fmt;
use std::sync::Arc;

use afora_core::core::afora_error::AforaError;
use afora_core::features::detector::ports::tensor_base::DeviceBuffer;
use afora_core::features::media_source::domain::device_frames::{DeviceFrameMapper, Nv12Planes};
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

/// Frame NV12 en memoria propia: luma de `height` filas y croma de `height / 2` filas,
/// ambas con el mismo `pitch`.
pub struct GpuNv12 {
    pub(crate) buf: CudaSlice<u8>,
    pub(crate) pitch: usize,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) full_range: bool,
}

impl fmt::Debug for GpuNv12 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuNv12({}x{})", self.width, self.height)
    }
}

impl DeviceImage for GpuNv12 {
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

/// Copia cada frame de NVDEC a un `GpuNv12` propio y devuelve la superficie al decodificador.
#[derive(Debug)]
pub struct NvdecMapper {
    pub(crate) gpu: Arc<Gpu>,
}

impl DeviceFrameMapper for NvdecMapper {
    fn map(&self, p: &Nv12Planes) -> Result<Arc<dyn DeviceImage>, AforaError> {
        let (w, h) = (p.width as usize, p.height as usize);
        let pitch = (w + 1) & !1;
        let uv_rows = h.div_ceil(2);
        let stream = &self.gpu.stream;
        // SAFETY: las dos copias de abajo escriben todo el búfer antes de leerlo.
        let mut buf = unsafe { stream.alloc::<u8>(pitch * (h + uv_rows)) }.map_err(cuda_err("reserva del frame"))?;
        {
            let (dst, _rec) = buf.device_ptr_mut(stream);
            copy_2d(stream, p.y, p.pitch_y, dst, pitch, w, h)?;
            copy_2d(stream, p.uv, p.pitch_uv, dst + (pitch * h) as u64, pitch, pitch, uv_rows)?;
        }
        stream.synchronize().map_err(cuda_err("copia del frame"))?;
        Ok(Arc::new(GpuNv12 { buf, pitch, width: p.width, height: p.height, full_range: p.full_range }))
    }
}

/// Copia `rows` filas de `width` bytes entre dos búferes de dispositivo con pitch.
fn copy_2d(stream: &CudaStream, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) -> Result<(), AforaError> {
    // SAFETY: CUDA_MEMCPY2D es un struct C plano; los campos no usados van en cero.
    let mut c: sys::CUDA_MEMCPY2D = unsafe { std::mem::zeroed() };
    c.srcMemoryType = sys::CUmemorytype::CU_MEMORYTYPE_DEVICE;
    c.srcDevice = src;
    c.srcPitch = src_pitch;
    c.dstMemoryType = sys::CUmemorytype::CU_MEMORYTYPE_DEVICE;
    c.dstDevice = dst;
    c.dstPitch = dst_pitch;
    c.WidthInBytes = width;
    c.Height = rows;
    stream.context().bind_to_thread().map_err(cuda_err("contexto"))?;
    // SAFETY: src (superficie de NVDEC) y dst (búfer propio) son válidos para `rows` filas
    // de su pitch; FFmpeg no recicla la superficie hasta que el frame se suelte, tras sincronizar.
    unsafe { sys::cuMemcpy2DAsync_v2(&c, stream.cu_stream()) }.result().map_err(cuda_err("copia 2D"))
}
