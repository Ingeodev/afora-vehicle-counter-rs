// shared/domain/overlay.rs
use ab_glyph::{FontArc, PxScale};
use image::{Rgb, RgbImage};
use imageproc::{
    drawing::{draw_hollow_rect_mut, draw_line_segment_mut, draw_text_mut},
    rect::Rect,
};

use crate::features::tracker::domain::tracking_output::TrackingOutput;

/// Dibuja bboxes + ids sobre la imagen. Compartido entre ImageWriter y VideoWriter
/// para no duplicar la lógica de overlay ni recargar la fuente en cada frame.
pub fn draw_overlays(image: &mut RgbImage, tracks: &[TrackingOutput], font: &FontArc) {
    let scale = PxScale::from(18.0);
    for track in tracks {
        let bbox = &track.bbox;
        let x = bbox.x1.max(0.0).round() as i32;
        let y = bbox.y1.max(0.0).round() as i32;
        let w = (bbox.x2 - bbox.x1).max(1.0).round() as u32;
        let h = (bbox.y2 - bbox.y1).max(1.0).round() as u32;

        let color = track_color(track.id);
        draw_hollow_rect_mut(image, Rect::at(x, y).of_size(w, h), color);
        draw_text_mut(
            image,
            color,
            x,
            (y - 20).max(0),
            scale,
            font,
            &track.id.to_string(),
        );
    }
}

/// Dibuja la trayectoria de un track como una línea de 3 px que une sus puntos.
pub fn draw_trail(image: &mut RgbImage, points: impl IntoIterator<Item = (f32, f32)>, color: Rgb<u8>) {
    let mut prev: Option<(f32, f32)> = None;
    for p in points {
        if let Some(a) = prev {
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                draw_line_segment_mut(image, (a.0 + dx, a.1 + dy), (p.0 + dx, p.1 + dy), color);
            }
        }
        prev = Some(p);
    }
}

/// Color estable por id: tonos repartidos con la razón áurea, para que ids
/// consecutivos queden bien distintos.
pub fn track_color(id: u64) -> Rgb<u8> {
    let h = (id as f64 * 0.618_033_988_749_895).fract() * 6.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let (r, g, b) = match h as u32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    // Mínimo de 60 por canal: más claro sobre el asfalto.
    let c = |v: f64| (60.0 + v * 195.0).round() as u8;
    Rgb([c(r), c(g), c(b)])
}

const FONT_DATA: &[u8] =
    include_bytes!("../../../assets/fonts/Roboto/Roboto-VariableFont_wdth,wght.ttf");

pub fn load_default_font() -> Result<FontArc, crate::core::afora_error::AforaError> {
    FontArc::try_from_vec(FONT_DATA.to_vec())
        .map_err(|e| crate::core::afora_error::AforaError::PostprocessError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_color_is_stable_and_varies_between_ids() {
        assert_eq!(track_color(7), track_color(7));
        assert_ne!(track_color(1), track_color(2));
        assert_ne!(track_color(2), track_color(3));
    }
}
