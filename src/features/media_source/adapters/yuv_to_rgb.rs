//! Conversión YUV 4:2:0 de 8 bits → RGB24 repartida en franjas horizontales que se convierten
//! en paralelo, escribiendo directo en el búfer del `Frame`.
//!
//! Cada franja usa su propio `SwsContext` y se convierte como una imagen completa. A igual
//! tamaño, swscale usa el conversor sin escalado: cada fila RGB depende solo de su fila de luma
//! y de su fila de croma, así que el resultado es idéntico al de convertir el frame entero de
//! una vez (lo comprueba el test). Con un solo hilo, la conversión a 2560x1440 costaba ~3 ms
//! por frame en el hilo lector.

use ffmpeg_next as ffmpeg;
use ffmpeg::ffi;
use ffmpeg::format::Pixel;
use ffmpeg::software::scaling::flag::Flags;
use rayon::prelude::*;

use crate::core::afora_error::AforaError;

/// Franjas por frame; con 1440 filas son 180 filas por franja.
const BANDS: u32 = 8;

/// Planos de origen: puntero y stride de Y, U y V.
#[derive(Clone, Copy)]
pub struct Planes {
    pub y: (*const u8, usize),
    pub u: (*const u8, usize),
    pub v: (*const u8, usize),
}

// SAFETY: solo se leen, y quien llama mantiene vivos los planos mientras dura `convert`.
unsafe impl Send for Planes {}
unsafe impl Sync for Planes {}

/// Croma intercalada (NV12, como la entrega NVDEC) que cada franja separa en U y V.
#[derive(Clone, Copy)]
pub struct Interleaved {
    pub y: (*const u8, usize),
    pub uv: (*const u8, usize),
}

// SAFETY: igual que `Planes`.
unsafe impl Send for Interleaved {}
unsafe impl Sync for Interleaved {}

struct Band {
    y0: u32,
    height: u32,
    ctx: *mut ffi::SwsContext,
    /// Croma separada de esta franja, solo para NV12.
    u: Vec<u8>,
    v: Vec<u8>,
}

// SAFETY: cada contexto lo usa una sola tarea a la vez (par_iter_mut) y se libera en Drop.
unsafe impl Send for Band {}

impl Drop for Band {
    fn drop(&mut self) {
        unsafe { ffi::sws_freeContext(self.ctx) }
    }
}

pub struct BandConverter {
    width: u32,
    height: u32,
    bands: Vec<Band>,
}

impl BandConverter {
    /// `format` debe ser YUV420P o YUVJ420P (rango completo).
    pub fn new(format: Pixel, width: u32, height: u32) -> Result<Self, AforaError> {
        // Franjas de altura par: así la fila de croma de cada franja empieza en y0 / 2.
        let band_h = height.div_ceil(BANDS).next_multiple_of(2).max(2);
        let mut bands = Vec::new();
        let mut y0 = 0;
        while y0 < height {
            let h = band_h.min(height - y0);
            let ctx = unsafe {
                ffi::sws_getContext(
                    width as i32, h as i32, format.into(),
                    width as i32, h as i32, Pixel::RGB24.into(),
                    Flags::BILINEAR.bits(),
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(),
                )
            };
            if ctx.is_null() {
                return Err(AforaError::MediaError("no se pudo crear el conversor YUV→RGB".into()));
            }
            bands.push(Band { y0, height: h, ctx, u: Vec::new(), v: Vec::new() });
            y0 += h;
        }
        Ok(Self { width, height, bands })
    }

    pub fn matches(&self, width: u32, height: u32) -> bool {
        self.width == width && self.height == height
    }

    /// Convierte un frame con croma planar.
    pub fn convert(&mut self, planes: Planes) -> Vec<u8> {
        self.run(move |band| {
            // Usar la estructura entera hace que el closure la capture completa (es Sync), no sus punteros.
            let planes = planes;
            let cy = (band.y0 / 2) as usize;
            [
                unsafe { planes.y.0.add(band.y0 as usize * planes.y.1) },
                unsafe { planes.u.0.add(cy * planes.u.1) },
                unsafe { planes.v.0.add(cy * planes.v.1) },
            ]
        }, [planes.y.1, planes.u.1, planes.v.1])
    }

    /// Convierte un frame NV12: cada franja separa su croma antes de convertir.
    pub fn convert_nv12(&mut self, src: Interleaved) -> Vec<u8> {
        let chroma_w = self.width.div_ceil(2) as usize;
        self.run(move |band| {
            let src = src;
            let rows = band.height.div_ceil(2) as usize;
            band.u.resize(rows * chroma_w, 0);
            band.v.resize(rows * chroma_w, 0);
            for r in 0..rows {
                let line = unsafe {
                    std::slice::from_raw_parts(
                        src.uv.0.add((band.y0 as usize / 2 + r) * src.uv.1),
                        chroma_w * 2,
                    )
                };
                let (u, v) = (&mut band.u[r * chroma_w..][..chroma_w], &mut band.v[r * chroma_w..][..chroma_w]);
                for (x, pair) in line.chunks_exact(2).enumerate() {
                    u[x] = pair[0];
                    v[x] = pair[1];
                }
            }
            [
                unsafe { src.y.0.add(band.y0 as usize * src.y.1) },
                band.u.as_ptr(),
                band.v.as_ptr(),
            ]
        }, [src.y.1, chroma_w, chroma_w])
    }

    fn run<F>(&mut self, src_of: F, strides: [usize; 3]) -> Vec<u8>
    where
        F: Fn(&mut Band) -> [*const u8; 3] + Sync,
    {
        let row = self.width as usize * 3;
        let total = row * self.height as usize;
        let mut out: Vec<u8> = Vec::with_capacity(total);
        let dst = SendPtr(out.as_mut_ptr());
        let src_strides = strides.map(|s| s as i32);

        self.bands.par_iter_mut().for_each(|band| {
            let src = src_of(band);
            let dst_ptr = unsafe { dst.get().add(band.y0 as usize * row) };
            let dst_planes = [dst_ptr, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
            let src_planes = [src[0], src[1], src[2], std::ptr::null()];
            let src_strides = [src_strides[0], src_strides[1], src_strides[2], 0];
            let dst_strides = [row as i32, 0, 0, 0];
            unsafe {
                ffi::sws_scale(
                    band.ctx,
                    src_planes.as_ptr(), src_strides.as_ptr(),
                    0, band.height as i32,
                    dst_planes.as_ptr(), dst_strides.as_ptr(),
                );
            }
        });

        // SAFETY: las franjas cubren todas las filas y RGB24 escribe width * 3 bytes por fila.
        unsafe { out.set_len(total) };
        out
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);

impl SendPtr {
    fn get(self) -> *mut u8 {
        self.0
    }
}

// SAFETY: cada franja escribe solo sus propias filas.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[cfg(test)]
mod tests {
    use super::*;
    use ffmpeg::software::scaling::context::Context;
    use ffmpeg::util::frame::video::Video;

    fn synthetic(format: Pixel, w: u32, h: u32) -> Video {
        let mut f = Video::new(format, w, h);
        for p in 0..3 {
            let stride = f.stride(p);
            for (i, b) in f.data_mut(p).iter_mut().enumerate() {
                let (x, y) = (i % stride, i / stride);
                *b = ((x * 7 + y * 13 + p * 50) % 256) as u8;
            }
        }
        f
    }

    fn reference(frame: &Video) -> Vec<u8> {
        let (w, h) = (frame.width(), frame.height());
        let mut ctx = Context::get(frame.format(), w, h, Pixel::RGB24, w, h, Flags::BILINEAR).unwrap();
        let mut rgb = Video::empty();
        ctx.run(frame, &mut rgb).unwrap();
        let row = w as usize * 3;
        (0..h as usize)
            .flat_map(|y| rgb.data(0)[y * rgb.stride(0)..][..row].to_vec())
            .collect()
    }

    fn planes(f: &Video) -> Planes {
        Planes {
            y: (f.data(0).as_ptr(), f.stride(0)),
            u: (f.data(1).as_ptr(), f.stride(1)),
            v: (f.data(2).as_ptr(), f.stride(2)),
        }
    }

    #[test]
    fn bands_match_whole_frame_conversion() {
        ffmpeg::init().unwrap();
        for format in [Pixel::YUVJ420P, Pixel::YUV420P] {
            let frame = synthetic(format, 2560, 1440);
            let mut conv = BandConverter::new(format, 2560, 1440).unwrap();
            assert!(conv.convert(planes(&frame)) == reference(&frame), "{format:?}");
        }
    }

    #[test]
    fn nv12_bands_match_planar_conversion() {
        ffmpeg::init().unwrap();
        let (w, h) = (640, 362);
        let frame = synthetic(Pixel::YUVJ420P, w, h);
        let (cw, ch) = (w as usize / 2, h as usize / 2);
        let mut uv = vec![0u8; cw * 2 * ch];
        for y in 0..ch {
            for x in 0..cw {
                uv[y * cw * 2 + x * 2] = frame.data(1)[y * frame.stride(1) + x];
                uv[y * cw * 2 + x * 2 + 1] = frame.data(2)[y * frame.stride(2) + x];
            }
        }
        let mut conv = BandConverter::new(Pixel::YUVJ420P, w, h).unwrap();
        let out = conv.convert_nv12(Interleaved {
            y: (frame.data(0).as_ptr(), frame.stride(0)),
            uv: (uv.as_ptr(), cw * 2),
        });
        assert!(out == reference(&frame));
    }
}
