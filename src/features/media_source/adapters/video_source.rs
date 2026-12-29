use std::collections::VecDeque;
use std::path::PathBuf;

use ffmpeg_next as ffmpeg;
use ffmpeg::format::{input, Pixel};
use ffmpeg::media::Type;
use ffmpeg::software::scaling::{context::Context as ScalingContext, flag::Flags};
use ffmpeg::util::frame::video::Video as FfmpegVideoFrame;

use crate::core::afora_error::AforaError;
use crate::features::media_source::domain::frame_source::FrameSource;
use crate::shared::domain::frame::Frame;
use crate::shared::utilities::video_probe::ts_to_us;

pub struct VideoSource {
    ictx: ffmpeg::format::context::Input,
    decoder: ffmpeg::decoder::Video,
    scaler: ScalingContext,
    video_stream_index: usize,
    frame_queue: VecDeque<Frame>,
    eof_sent: bool,
    finished: bool,
    frame_limit: Option<i32>, // Por defecto sin límite
    frames_yielded: i32, // Inicia en 0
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
        // Sin esto libavcodec decodifica con 1 hilo: HEVC 1440p rinde 3x tiempo real en vez de 14x.
        // count 0 = un hilo por núcleo; Frame añade unos frames de latencia, aceptable aquí.
        context_decoder.set_threading(ffmpeg::codec::threading::Config {
            kind: ffmpeg::codec::threading::Type::Frame,
            count: 0,
        });

        let decoder = context_decoder
            .decoder()
            .video()
            .map_err(|e| AforaError::MediaError(e.to_string()))?;

        let scaler = ScalingContext::get(
            decoder.format(),
            decoder.width(),
            decoder.height(),
            Pixel::RGB24,
            decoder.width(),
            decoder.height(),
            Flags::BILINEAR,
        )
            .map_err(|e| AforaError::MediaError(e.to_string()))?;

        Ok(Self {
            ictx,
            decoder,
            scaler,
            video_stream_index,
            frame_queue: VecDeque::new(),
            eof_sent: false,
            finished: false,
            frames_yielded: 0,
            frame_limit: None,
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

    /// Drena todos los frames disponibles del decoder tras un send_packet/send_eof
    /// y los empuja ya convertidos a `Frame` en la cola interna.
    fn drain_decoder(&mut self) -> Result<(), AforaError> {
        let mut decoded = FfmpegVideoFrame::empty();
        while self.decoder.receive_frame(&mut decoded).is_ok() {
            let mut rgb_frame = FfmpegVideoFrame::empty();
            self.scaler
                .run(&decoded, &mut rgb_frame)
                .map_err(|e| AforaError::MediaError(e.to_string()))?;

            let (pts, repaired) =
                resolve_pts(decoded.timestamp(), self.time.prev_pts, self.time.frame_duration);
            self.time.repaired += repaired as u64;
            self.time.prev_pts = Some(pts);
            let start = *self.time.start.get_or_insert(pts);

            let index = self.time.next_index;
            self.time.next_index += 1;

            self.frame_queue.push_back(ffmpeg_frame_to_frame(
                &rgb_frame,
                index,
                pts,
                ts_to_us(pts - start, self.time.time_base),
            ));
        }
        Ok(())
    }
}

/// Copia respetando el linesize/stride real del plane RGB24 de FFmpeg,
/// que casi nunca coincide con width * 3.
fn ffmpeg_frame_to_frame(rgb_frame: &FfmpegVideoFrame, index: u64, pts: i64, pts_us: i64) -> Frame {
    let width = rgb_frame.width();
    let height = rgb_frame.height();
    let stride = rgb_frame.stride(0);
    let plane = rgb_frame.data(0);
    let row_bytes = width as usize * 3;

    let mut data = Vec::with_capacity(row_bytes * height as usize);
    for y in 0..height as usize {
        let start = y * stride;
        data.extend_from_slice(&plane[start..start + row_bytes]);
    }

    Frame { index, pts, pts_us, width, height, data }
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
