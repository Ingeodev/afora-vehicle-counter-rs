use std::io::Read;
use std::path::Path;

use ffmpeg_next as ffmpeg;
use sha2::{Digest, Sha256};

use crate::core::afora_error::AforaError;
use crate::shared::domain::video_info::VideoInfo;

/// Lee los metadatos del stream de video y el SHA-256 del archivo.
pub fn probe_video(path: &Path) -> Result<VideoInfo, AforaError> {
    let media_err = |e: ffmpeg::Error| AforaError::MediaError(format!("{}: {e}", path.display()));

    ffmpeg::init().map_err(media_err)?;
    let ictx = ffmpeg::format::input(path).map_err(media_err)?;
    let stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .ok_or(ffmpeg::Error::StreamNotFound)
        .map_err(media_err)?;

    let decoder = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .and_then(|ctx| ctx.decoder().video())
        .map_err(media_err)?;

    let time_base = stream.time_base();
    let fps = [stream.avg_frame_rate(), stream.rate()]
        .into_iter()
        .find(|r| r.numerator() > 0 && r.denominator() > 0)
        .map(|r| (r.numerator(), r.denominator()))
        .unwrap_or((0, 1));

    // Duración del stream en su time_base; si falta, la del contenedor (en microsegundos).
    let duration_us = if stream.duration() > 0 {
        ts_to_us(stream.duration(), (time_base.numerator(), time_base.denominator()))
    } else {
        ictx.duration().max(0)
    };

    Ok(VideoInfo {
        time_base: (time_base.numerator(), time_base.denominator()),
        fps,
        duration_us,
        width: decoder.width(),
        height: decoder.height(),
        sha256: sha256_file(path)?,
    })
}

/// Convierte un timestamp en unidades de `time_base` a microsegundos, redondeando.
pub fn ts_to_us(ts: i64, time_base: (i32, i32)) -> i64 {
    let (num, den) = (time_base.0 as i128, time_base.1 as i128);
    if den == 0 {
        return 0;
    }
    let scaled = ts as i128 * num * 1_000_000;
    // Redondeo al más cercano, simétrico para negativos.
    let rounded = if scaled >= 0 { (scaled + den / 2) / den } else { (scaled - den / 2) / den };
    rounded as i64
}

pub fn sha256_file(path: &Path) -> Result<String, AforaError> {
    let io_err = |e: std::io::Error| AforaError::MediaError(format!("{}: {e}", path.display()));
    let mut file = std::fs::File::open(path).map_err(io_err)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(io_err)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ts_to_us_handles_common_time_bases() {
        assert_eq!(ts_to_us(90_000, (1, 90_000)), 1_000_000);
        assert_eq!(ts_to_us(1001, (1, 30_000)), 33_367); // 1 frame a 29,97 fps
        assert_eq!(ts_to_us(1, (1, 15)), 66_667);
        assert_eq!(ts_to_us(-3, (1, 2)), -1_500_000);
        assert_eq!(ts_to_us(5, (1, 0)), 0);
    }

    #[test]
    fn sha256_of_known_content() {
        let path = std::env::temp_dir().join(format!("afora_vc_sha_{}", std::process::id()));
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
