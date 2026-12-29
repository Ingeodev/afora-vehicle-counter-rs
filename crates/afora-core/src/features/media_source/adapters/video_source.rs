use std::collections::VecDeque;
use std::path::PathBuf;

use ffmpeg_next as ffmpeg;
use ffmpeg::format::{input, Pixel};
use ffmpeg::media::Type;
use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags};
use ffmpeg::util::frame::video::Video as FfmpegVideoFrame;

use crate::core::afora_error::AforaError;
use crate::features::media_source::adapters::yuv_to_rgb::{BandConverter, Interleaved, Planes};
use crate::features::media_source::domain::device_frames::{DeviceFrameMapper, Yuv420, Yuv420Planes};
use std::sync::Arc;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::shared::domain::frame::Frame;
use crate::shared::utilities::video_probe::ts_to_us;
use crate::stacktrace;

pub struct VideoSource {
    ictx: ffmpeg::format::context::Input,
    decoder: ffmpeg::decoder::Video,
    /// Se crea con el primer frame: con NVDEC el formato solo se conoce al decodificar.
    converter: Option<Converter>,
    /// Destino reutilizado al bajar de la GPU un frame de NVDEC.
    downloaded: FfmpegVideoFrame,
    video_stream_index: usize,
    frame_queue: VecDeque<Frame>,
    eof_sent: bool,
    finished: bool,
    frame_limit: Option<i32>, // Por defecto sin límite
    frames_yielded: i32, // Inicia en 0
    /// Se entrega 1 de cada `frame_step` frames decodificados.
    frame_step: u64,
    /// Si está, los frames de NVDEC no se bajan a la CPU: se copian al backend.
    device: Option<Arc<dyn DeviceFrameMapper>>,
    time: PtsClock,
}

/// Estado para fechar los frames con el PTS del decodificador.
struct PtsClock {
    time_base: (i32, i32),
    /// PTS que corresponde a `pts_us = 0`: el inicio del stream o, si falta, el primer frame.
    start: Option<i64>,
    /// Duración de un frame en unidades de `time_base`, para reparar PTS faltantes.
    frame_duration: i64,
    next_index: u64,
    prev_pts: Option<i64>,
    repaired: u64,
}

impl VideoSource {
    pub fn new(path: PathBuf) -> Result<Self, AforaError> {
        Self::open(path, true, 0)
    }

    /// Con `nvdec`, intenta decodificar en la GPU (solo con la feature cuda). `threads`: hilos
    /// del decodificador, 0 = uno por núcleo.
    pub fn open(path: PathBuf, nvdec: bool, threads: usize) -> Result<Self, AforaError> {
        //let path = path.into();

        ffmpeg::init().map_err(|e| AforaError::MediaError(e.to_string()))?;

        let ictx = input(&path).map_err(|e| AforaError::MediaError(e.to_string()))?;

        let stream = ictx
            .streams()
            .best(Type::Video)
            .ok_or_else(|| AforaError::MediaError("No se encontró stream de video".into()))?;
        let video_stream_index = stream.index();
        let tb = stream.time_base();
        let time_base = (tb.numerator(), tb.denominator());
        let rate = [stream.avg_frame_rate(), stream.rate()]
            .into_iter()
            .find(|r| r.numerator() > 0 && r.denominator() > 0);
        // duración = 1 / fps, expresada en unidades de time_base: den_tb * den_fps / (num_tb * num_fps)
        let frame_duration = match rate {
            Some(r) if time_base.0 > 0 => {
                let d = (time_base.1 as i64 * r.denominator() as i64)
                    / (time_base.0 as i64 * r.numerator() as i64);
                d.max(1)
            }
            _ => 1,
        };
        // AV_NOPTS_VALUE (i64::MIN) significa que el contenedor no declara inicio.
        let start = Some(stream.start_time()).filter(|&t| t != i64::MIN);

        let mut context_decoder =
            ffmpeg::codec::context::Context::from_parameters(stream.parameters())
                .map_err(|e| AforaError::MediaError(e.to_string()))?;
        // HEVC es de decodificación exacta: NVDEC entrega los mismos píxeles que la CPU.
        if nvdec {
            nvdec::attach(&mut context_decoder);
        }
        // Sin esto libavcodec decodifica con 1 hilo: HEVC 1440p rinde 3x tiempo real en vez de 14x.
        // count 0 = un hilo por núcleo; Frame añade unos frames de latencia, aceptable aquí.
        // Se mantiene con NVDEC: si su inicio falla (p. ej. un contenedor sin la capacidad
        // `video`), FFmpeg sigue en CPU sin avisar y con un hilo quedaría 4 veces más lento.
        context_decoder.set_threading(ffmpeg::codec::threading::Config {
            kind: ffmpeg::codec::threading::Type::Frame,
            count: threads,
        });

        let decoder = context_decoder
            .decoder()
            .video()
            .map_err(|e| AforaError::MediaError(e.to_string()))?;

        Ok(Self {
            ictx,
            decoder,
            converter: None,
            downloaded: FfmpegVideoFrame::empty(),
            video_stream_index,
            frame_queue: VecDeque::new(),
            eof_sent: false,
            finished: false,
            frames_yielded: 0,
            frame_limit: None,
            frame_step: 1,
            device: None,
            time: PtsClock {
                time_base,
                start,
                frame_duration,
                next_index: 0,
                prev_pts: None,
                repaired: 0,
            },
        })
    }
    
    pub fn with_max_frame_limit(mut self, limit: i32) -> Self {
        self.frame_limit = Some(limit);
        self
    }

    /// Entrega solo los frames cuyo índice es múltiplo de `step`; 0 cuenta como 1.
    pub fn with_frame_step(mut self, step: u32) -> Self {
        self.frame_step = u64::from(step.max(1));
        self
    }

    /// Deja los frames de NVDEC en la GPU, a cargo de `mapper`.
    pub fn with_device_frames(mut self, mapper: Arc<dyn DeviceFrameMapper>) -> Self {
        self.device = Some(mapper);
        self
    }

    /// Drena todos los frames disponibles del decoder tras un send_packet/send_eof
    /// y los empuja ya convertidos a `Frame` en la cola interna.
    fn drain_decoder(&mut self) -> Result<(), AforaError> {
        let mut decoded = FfmpegVideoFrame::empty();
        while stacktrace!("decode", "media", self.decoder.receive_frame(&mut decoded).is_ok()) {
            let (pts, repaired) =
                resolve_pts(decoded.timestamp(), self.time.prev_pts, self.time.frame_duration);
            self.time.repaired += repaired as u64;
            self.time.prev_pts = Some(pts);
            let start = *self.time.start.get_or_insert(pts);

            let index = self.time.next_index;
            self.time.next_index += 1;
            // Los saltados se decodifican (son referencia de los siguientes) pero no se convierten.
            if index % self.frame_step != 0 {
                continue;
            }
            let (data, device) = match &self.device {
                Some(mapper) => {
                    let frame = yuv420(&decoded)?;
                    (Vec::new(), Some(stacktrace!("device_map", "media", mapper.map(&frame))?))
                }
                None => (self.to_rgb(&decoded)?, None),
            };

            self.frame_queue.push_back(Frame {
                index,
                pts,
                pts_us: ts_to_us(pts - start, self.time.time_base),
                width: decoded.width(),
                height: decoded.height(),
                data,
                device,
            });
        }
        Ok(())
    }

    /// RGB24 compacto (stride = width * 3) del frame decodificado.
    fn to_rgb(&mut self, decoded: &FfmpegVideoFrame) -> Result<Vec<u8>, AforaError> {
        let source = if decoded.format() == Pixel::CUDA {
            stacktrace!("nvdec_download", "media", {
                let r = unsafe {
                    ffmpeg::ffi::av_hwframe_transfer_data(self.downloaded.as_mut_ptr(), decoded.as_ptr(), 0)
                };
                if r < 0 {
                    return Err(AforaError::MediaError(format!("no se pudo bajar el frame de NVDEC: {}", ffmpeg::Error::from(r))));
                }
            });
            // El frame bajado no trae el rango de color; vale el del decodificado.
            self.downloaded.set_color_range(decoded.color_range());
            &self.downloaded
        } else {
            decoded
        };

        let (w, h) = (source.width(), source.height());
        let fresh = match &self.converter {
            Some(c) => !c.matches(source.format(), w, h),
            None => true,
        };
        if fresh {
            self.converter = Some(Converter::new(source)?);
        }
        let converter = self.converter.as_mut().unwrap();
        stacktrace!("yuv_to_rgb", "media", converter.convert(source))
    }
}

/// Planos de un frame decodificado: NV12 en la GPU si vino de NVDEC, I420 en la CPU si no.
/// Falla con otros formatos (p. ej. HEVC de 10 bits, que llega como P010).
fn yuv420(frame: &FfmpegVideoFrame) -> Result<Yuv420<'_>, AforaError> {
    let (width, height) = (frame.width(), frame.height());
    if frame.format() != Pixel::CUDA {
        let full_range = frame.format() == Pixel::YUVJ420P || frame.color_range() == ffmpeg::util::color::Range::JPEG;
        if !matches!(frame.format(), Pixel::YUV420P | Pixel::YUVJ420P) {
            return Err(AforaError::MediaError(format!(
                "detection.gpu_preprocess: solo YUV 4:2:0 de 8 bits; el decodificador entrega {:?}",
                frame.format()
            )));
        }
        let plane = |p: usize| (frame.data(p), frame.stride(p));
        return Ok(Yuv420 {
            planes: Yuv420Planes::I420Host { y: plane(0), u: plane(1), v: plane(2) },
            width,
            height,
            full_range,
        });
    }
    // SAFETY: un frame CUDA de FFmpeg trae hw_frames_ctx con su AVHWFramesContext, y en
    // data[0] y data[1] los punteros de dispositivo de Y y UV; aquí solo se leen.
    unsafe {
        let raw = frame.as_ptr();
        let frames_ctx = (*(*raw).hw_frames_ctx).data as *const ffmpeg::ffi::AVHWFramesContext;
        if (*frames_ctx).sw_format != ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NV12 {
            return Err(AforaError::MediaError(format!(
                "detection.gpu_preprocess: solo NV12 de 8 bits; NVDEC entrega {:?}",
                (*frames_ctx).sw_format
            )));
        }
        Ok(Yuv420 {
            planes: Yuv420Planes::Nv12Device {
                y: (*raw).data[0] as u64,
                uv: (*raw).data[1] as u64,
                pitch_y: (*raw).linesize[0] as usize,
                pitch_uv: (*raw).linesize[1] as usize,
            },
            width,
            height,
            full_range: frame.color_range() == ffmpeg::util::color::Range::JPEG,
        })
    }
}

/// Pasa los frames decodificados a RGB24.
enum Converter {
    /// YUV 4:2:0 de 8 bits, planar o NV12: por franjas en paralelo.
    Bands { format: Pixel, bands: BandConverter },
    /// Cualquier otro formato: swscale de una vez y copia fila a fila.
    Whole { format: Pixel, width: u32, height: u32, scaler: ScalingContext },
}

// SAFETY: el contexto de swscale solo lo usa el hilo que tiene al lector.
unsafe impl Send for Converter {}

impl Converter {
    fn new(frame: &FfmpegVideoFrame) -> Result<Self, AforaError> {
        let (format, w, h) = (frame.format(), frame.width(), frame.height());
        let full_range = frame.color_range() == ffmpeg::util::color::Range::JPEG;
        let planar = match format {
            Pixel::YUV420P | Pixel::YUVJ420P => Some(format),
            // Mismos píxeles que el YUVJ420P que entrega el decodificador por CPU.
            Pixel::NV12 => Some(if full_range { Pixel::YUVJ420P } else { Pixel::YUV420P }),
            _ => None,
        };
        Ok(match planar {
            Some(planar) => Converter::Bands { format, bands: BandConverter::new(planar, w, h)? },
            None => Converter::Whole {
                format,
                width: w,
                height: h,
                scaler: ScalingContext::get(format, w, h, Pixel::RGB24, w, h, Flags::BILINEAR)
                    .map_err(|e| AforaError::MediaError(e.to_string()))?,
            },
        })
    }

    fn matches(&self, format: Pixel, width: u32, height: u32) -> bool {
        match self {
            Converter::Bands { format: f, bands } => *f == format && bands.matches(width, height),
            Converter::Whole { format: f, width: w, height: h, .. } => (*f, *w, *h) == (format, width, height),
        }
    }

    fn convert(&mut self, frame: &FfmpegVideoFrame) -> Result<Vec<u8>, AforaError> {
        let plane = |p: usize| (frame.data(p).as_ptr(), frame.stride(p));
        match self {
            Converter::Bands { format: Pixel::NV12, bands } => {
                Ok(bands.convert_nv12(Interleaved { y: plane(0), uv: plane(1) }))
            }
            Converter::Bands { bands, .. } => Ok(bands.convert(Planes { y: plane(0), u: plane(1), v: plane(2) })),
            Converter::Whole { scaler, width, height, .. } => {
                let mut rgb = FfmpegVideoFrame::empty();
                scaler.run(frame, &mut rgb).map_err(|e| AforaError::MediaError(e.to_string()))?;
                // El stride de FFmpeg casi nunca coincide con width * 3.
                let row = *width as usize * 3;
                let mut data = Vec::with_capacity(row * *height as usize);
                for y in 0..*height as usize {
                    data.extend_from_slice(&rgb.data(0)[y * rgb.stride(0)..][..row]);
                }
                Ok(data)
            }
        }
    }
}

/// Decodificación en la GPU con NVDEC, si la hay. Solo usa la API de FFmpeg: no necesita
/// enlazar CUDA, y si FFmpeg no tiene el dispositivo se decodifica en CPU.
mod nvdec {
    use ffmpeg_next as ffmpeg;
    use ffmpeg::ffi::{self, AVCodecContext, AVPixelFormat};

    /// Asocia un dispositivo CUDA al decodificador. Sin GPU o sin soporte en FFmpeg no hace
    /// nada y se decodifica en CPU; si NVDEC no inicia, FFmpeg pide otro formato y
    /// `prefer_cuda` cae al de software. Los frames de NVDEC se ven en el span `nvdec_download`.
    /// `hwcontext_cuda.h`: usa el contexto primario del dispositivo, el mismo de ONNX Runtime
    /// y de afora-cuda, para que los punteros de los frames valgan en los tres.
    const AV_CUDA_USE_PRIMARY_CONTEXT: i32 = 1;

    pub fn attach(ctx: &mut ffmpeg::codec::context::Context) {
        let mut device = std::ptr::null_mut();
        let r = unsafe {
            ffi::av_hwdevice_ctx_create(
                &mut device,
                ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
                std::ptr::null(),
                std::ptr::null_mut(),
                AV_CUDA_USE_PRIMARY_CONTEXT,
            )
        };
        if r < 0 {
            return;
        }
        unsafe {
            let raw = ctx.as_mut_ptr();
            // El contexto del códec queda como dueño de la referencia y la libera al cerrarse.
            (*raw).hw_device_ctx = device;
            (*raw).get_format = Some(prefer_cuda);
        }
    }

    unsafe extern "C" fn prefer_cuda(ctx: *mut AVCodecContext, formats: *const AVPixelFormat) -> AVPixelFormat {
        let mut p = formats;
        unsafe {
            while *p != AVPixelFormat::AV_PIX_FMT_NONE {
                if *p == AVPixelFormat::AV_PIX_FMT_CUDA {
                    return *p;
                }
                p = p.add(1);
            }
            ffi::avcodec_default_get_format(ctx, formats)
        }
    }
}

/// PTS que se asigna a un frame y si hubo que repararlo. Usa el timestamp de mejor esfuerzo
/// de FFmpeg; si falta o no avanza respecto al anterior, lo deriva del anterior más la
/// duración de un frame, para que el tiempo sea siempre estrictamente creciente.
fn resolve_pts(raw: Option<i64>, prev: Option<i64>, frame_duration: i64) -> (i64, bool) {
    match (raw, prev) {
        (Some(pts), Some(prev)) if pts > prev => (pts, false),
        (Some(pts), None) => (pts, false),
        (_, Some(prev)) => (prev + frame_duration.max(1), true),
        (None, None) => (0, true),
    }
}

impl FrameSource for VideoSource {
    fn warnings(&self) -> Vec<String> {
        if self.time.repaired == 0 {
            return vec![];
        }
        vec![format!(
            "{} frames con PTS faltante o repetido: se derivaron del anterior más la duración de un frame",
            self.time.repaired
        )]
    }
}

impl Iterator for VideoSource {
    type Item = Result<Frame, AforaError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {

            if let Some(limit) = self.frame_limit
                && self.frames_yielded >= limit
            {
                self.finished = true;
                return None;
            }

            if let Some(frame) = self.frame_queue.pop_front() {
                self.frames_yielded += 1;
                return Some(Ok(frame));
            }

            if self.finished {
                return None;
            }

            // OJO: `self.ictx.packets()` crea un iterador temporal cada vez.
            // Esto es seguro porque el estado de lectura vive en el AVFormatContext
            // subyacente, no en el wrapper Rust — es el patrón estándar para
            // evitar el problema de "iterador auto-referencial" contra &mut self.
            match self.ictx.packets().next() {
                Some((stream, packet)) => {
                    if stream.index() == self.video_stream_index {
                        if let Err(e) = self.decoder.send_packet(&packet) {
                            return Some(Err(AforaError::MediaError(e.to_string())));
                        }
                        if let Err(e) = self.drain_decoder() {
                            return Some(Err(e));
                        }
                    }
                    // Si el paquete es de otro stream (audio, etc.) lo ignoramos
                    // y el loop simplemente pide el siguiente.
                }
                None => {
                    if !self.eof_sent {
                        self.eof_sent = true;
                        if let Err(e) = self.decoder.send_eof() {
                            return Some(Err(AforaError::MediaError(e.to_string())));
                        }
                        if let Err(e) = self.drain_decoder() {
                            return Some(Err(e));
                        }
                    } else {
                        self.finished = true;
                    }
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::resolve_pts;

    #[test]
    fn valid_increasing_pts_is_kept() {
        assert_eq!(resolve_pts(Some(0), None, 1000), (0, false));
        assert_eq!(resolve_pts(Some(3000), Some(1000), 1000), (3000, false));
    }

    #[test]
    fn missing_or_repeated_pts_is_derived_from_previous() {
        assert_eq!(resolve_pts(None, Some(1000), 1000), (2000, true));
        assert_eq!(resolve_pts(Some(1000), Some(1000), 1000), (2000, true));
        assert_eq!(resolve_pts(Some(500), Some(1000), 0), (1001, true));
        assert_eq!(resolve_pts(None, None, 1000), (0, true));
    }
}
