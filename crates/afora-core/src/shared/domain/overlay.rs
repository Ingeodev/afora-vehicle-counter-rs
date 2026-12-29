// shared/domain/overlay.rs
//! Qué se dibuja sobre el video etiquetado y cómo, según `output.visualization`.

use std::collections::BTreeMap;

use ab_glyph::{FontArc, PxScale};
use image::{Rgb, RgbImage};
use imageproc::{
    drawing::{
        draw_filled_circle_mut, draw_hollow_rect_mut, draw_line_segment_mut, draw_polygon_mut, draw_text_mut,
        text_size,
    },
    point::Point,
    rect::Rect,
};
use serde::{Deserialize, Serialize};

use crate::features::detector::domain::detection::BoundingBox;
use crate::features::tracker::domain::tracking_output::TrackingOutput;

/// Variables que acepta `label_template`.
pub const LABEL_VARIABLES: [&str; 3] = ["$id", "$class", "$conf"];

/// Elementos del video etiquetado y su estilo (`output.visualization`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct VisualizationConfig {
    pub draw_bbox: bool,
    /// Punto en el centro de la caja.
    pub draw_center: bool,
    /// Estela del centro del borde inferior de la caja: el mismo punto que guarda el `.aftrk`.
    pub draw_trajectory: bool,
    /// Etiqueta de texto según `label_template`.
    pub draw_class_label: bool,
    /// Texto de la etiqueta; variables `$id`, `$class` y `$conf`.
    pub label_template: String,
    pub label_reference: LabelReference,
    pub label_anchor: LabelAnchor,
    pub label_font_size: FontSize,
    /// Distancia en píxeles entre el punto de referencia y la etiqueta.
    pub label_offset: i32,
    /// Color de cada track según su clase (`class_colors`); si no, un color por id.
    pub trajectory_class_colors: bool,
    /// Color por nombre de clase, como "#RRGGBB". Una clase sin color usa el de su id.
    pub class_colors: BTreeMap<String, String>,
    /// Grosor en píxeles de cajas y estelas.
    pub line_thickness: u32,
}

impl Default for VisualizationConfig {
    fn default() -> Self {
        Self {
            draw_bbox: true,
            draw_center: false,
            draw_trajectory: true,
            draw_class_label: true,
            label_template: "$id $class".into(),
            label_reference: LabelReference::TopCenter,
            label_anchor: LabelAnchor::Above,
            label_font_size: FontSize::S,
            label_offset: 4,
            trajectory_class_colors: false,
            class_colors: [
                ("car", "#4FC3F7"),
                ("bus", "#FFB300"),
                ("truck", "#E53935"),
                ("motorcycle", "#66BB6A"),
                ("bicycle", "#AB47BC"),
                ("person", "#FFFFFF"),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
            line_thickness: 3,
        }
    }
}

/// Punto de la caja desde el que se ubica la etiqueta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelReference {
    Center,
    TopCenter,
    BottomCenter,
    TopLeft,
}

/// Dónde queda la etiqueta respecto al punto de referencia.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelAnchor {
    Above,
    Below,
    Center,
}

/// Tamaño de letra relativo a la altura del video, para que se lea igual en 1080p y 1440p.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FontSize {
    Xs,
    S,
    M,
    L,
    Xl,
}

impl FontSize {
    /// Alto de letra en píxeles para un video de `height` píxeles (`s` = 18 px a 1080p).
    fn px(self, height: u32) -> f32 {
        let lines = match self {
            FontSize::Xs => 90.0,
            FontSize::S => 60.0,
            FontSize::M => 45.0,
            FontSize::L => 32.0,
            FontSize::Xl => 24.0,
        };
        (height as f32 / lines).max(10.0)
    }
}

impl VisualizationConfig {
    /// Errores de configuración; `labels` son los nombres de clase del modelo.
    pub fn validate(&self, labels: &[String]) -> Vec<String> {
        let mut errors = Vec::new();
        for var in template_variables(&self.label_template) {
            if !LABEL_VARIABLES.contains(&var) {
                errors.push(format!(
                    "output.visualization.label_template: variable '{var}' desconocida (disponibles: {})",
                    LABEL_VARIABLES.join(", ")
                ));
            }
        }
        for (class, color) in &self.class_colors {
            if !labels.contains(class) {
                errors.push(format!(
                    "output.visualization.class_colors: la clase '{class}' no está en detection.labels"
                ));
            }
            if parse_hex_color(color).is_none() {
                errors.push(format!("output.visualization.class_colors.{class}: '{color}' no es un color #RRGGBB"));
            }
        }
        if !(1..=20).contains(&self.line_thickness) {
            errors.push(format!(
                "output.visualization.line_thickness: {} fuera de rango (1 a 20)",
                self.line_thickness
            ));
        }
        errors
    }
}

/// Palabras que empiezan con `$` en la plantilla.
fn template_variables(template: &str) -> Vec<&str> {
    template
        .match_indices('$')
        .map(|(i, _)| {
            let rest = &template[i + 1..];
            let len = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
            &template[i..i + 1 + len]
        })
        .collect()
}

fn parse_hex_color(s: &str) -> Option<Rgb<u8>> {
    let hex = s.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(hex, 16).ok()?;
    Some(Rgb([(v >> 16) as u8, (v >> 8) as u8, v as u8]))
}

/// Dibuja tracks y estelas con un `VisualizationConfig` ya validado.
pub struct Overlay {
    cfg: VisualizationConfig,
    font: FontArc,
    labels: Vec<String>,
    /// Color por id de clase, de `class_colors`.
    class_colors: Vec<Option<Rgb<u8>>>,
}

impl Overlay {
    pub fn new(cfg: VisualizationConfig, labels: Vec<String>, font: FontArc) -> Self {
        let class_colors = labels.iter().map(|l| cfg.class_colors.get(l).and_then(|c| parse_hex_color(c))).collect();
        Self { cfg, font, labels, class_colors }
    }

    pub fn draws_trajectory(&self) -> bool {
        self.cfg.draw_trajectory
    }

    /// Color de un track: el de su clase si `trajectory_class_colors` y la clase tiene color;
    /// si no, uno estable por id. Se usa en todos los elementos del track.
    pub fn color(&self, id: u64, class_id: u32) -> Rgb<u8> {
        self.cfg
            .trajectory_class_colors
            .then(|| self.class_colors.get(class_id as usize).copied().flatten())
            .flatten()
            .unwrap_or_else(|| track_color(id))
    }

    /// Estela que une los puntos en orden.
    pub fn draw_trajectory(&self, image: &mut RgbImage, points: impl IntoIterator<Item = (f32, f32)>, color: Rgb<u8>) {
        let mut prev: Option<(f32, f32)> = None;
        for p in points {
            if let Some(a) = prev {
                draw_thick_line(image, a, p, color, self.cfg.line_thickness);
            }
            prev = Some(p);
        }
    }

    /// Caja, centro y etiqueta de cada track, según la configuración.
    pub fn draw_tracks(&self, image: &mut RgbImage, tracks: &[TrackingOutput]) {
        let scale = PxScale::from(self.cfg.label_font_size.px(image.height()));
        for track in tracks {
            let color = self.color(track.id, track.class_id);
            let b = &track.bbox;
            if self.cfg.draw_bbox {
                draw_thick_rect(image, b, color, self.cfg.line_thickness);
            }
            if self.cfg.draw_center {
                let (x, y) = ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0);
                let r = self.cfg.line_thickness as i32 + 2;
                draw_filled_circle_mut(image, (x.round() as i32, y.round() as i32), r, color);
            }
            if self.cfg.draw_class_label {
                let text = self.label_text(track);
                if !text.is_empty() {
                    self.draw_label(image, b, &text, scale, color);
                }
            }
        }
    }

    fn label_text(&self, t: &TrackingOutput) -> String {
        let class = self.labels.get(t.class_id as usize).map(String::as_str).unwrap_or("?");
        self.cfg
            .label_template
            .replace("$id", &t.id.to_string())
            .replace("$class", class)
            .replace("$conf", &format!("{:.2}", t.confidence))
            .trim()
            .to_string()
    }

    fn draw_label(&self, image: &mut RgbImage, b: &BoundingBox, text: &str, scale: PxScale, color: Rgb<u8>) {
        let (w, h) = text_size(scale, &self.font, text);
        let (w, h) = (w as i32, h as i32);
        let cx = (b.x1 + b.x2) / 2.0;
        let (px, py) = match self.cfg.label_reference {
            LabelReference::Center => (cx, (b.y1 + b.y2) / 2.0),
            LabelReference::TopCenter => (cx, b.y1),
            LabelReference::BottomCenter => (cx, b.y2),
            LabelReference::TopLeft => (b.x1, b.y1),
        };
        let (px, py) = (px.round() as i32, py.round() as i32);
        let x = if self.cfg.label_reference == LabelReference::TopLeft { px } else { px - w / 2 };
        let off = self.cfg.label_offset;
        let y = match self.cfg.label_anchor {
            LabelAnchor::Above => py - off - h,
            LabelAnchor::Below => py + off,
            LabelAnchor::Center => py - h / 2,
        };
        let x = x.clamp(0, (image.width() as i32 - w).max(0));
        let y = y.clamp(0, (image.height() as i32 - h).max(0));
        // Sombra oscura de 1 px: se lee sobre asfalto claro y oscuro.
        draw_text_mut(image, Rgb([0, 0, 0]), x + 1, y + 1, scale, &self.font, text);
        draw_text_mut(image, color, x, y, scale, &self.font, text);
    }
}

/// Segmento de `thickness` píxeles con extremos redondeados.
fn draw_thick_line(image: &mut RgbImage, a: (f32, f32), b: (f32, f32), color: Rgb<u8>, thickness: u32) {
    if thickness <= 1 {
        draw_line_segment_mut(image, a, b, color);
        return;
    }
    let r = thickness as f32 / 2.0;
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len >= 1.0 {
        let (nx, ny) = (-dy / len * r, dx / len * r);
        let p = |x: f32, y: f32| Point::new(x.round() as i32, y.round() as i32);
        let quad = [p(a.0 + nx, a.1 + ny), p(b.0 + nx, b.1 + ny), p(b.0 - nx, b.1 - ny), p(a.0 - nx, a.1 - ny)];
        // draw_polygon_mut rechaza polígonos con el primer y último punto iguales.
        if quad[0] != quad[3] {
            draw_polygon_mut(image, &quad, color);
        }
    }
    let rr = (r - 0.5).max(0.0).round() as i32;
    draw_filled_circle_mut(image, (b.0.round() as i32, b.1.round() as i32), rr, color);
}

/// Rectángulo hueco de `thickness` píxeles hacia adentro de la caja.
fn draw_thick_rect(image: &mut RgbImage, b: &BoundingBox, color: Rgb<u8>, thickness: u32) {
    let x = b.x1.max(0.0).round() as i32;
    let y = b.y1.max(0.0).round() as i32;
    let w = (b.x2 - b.x1).max(1.0).round() as i32;
    let h = (b.y2 - b.y1).max(1.0).round() as i32;
    for i in 0..thickness as i32 {
        if w - 2 * i < 1 || h - 2 * i < 1 {
            break;
        }
        draw_hollow_rect_mut(image, Rect::at(x + i, y + i).of_size((w - 2 * i) as u32, (h - 2 * i) as u32), color);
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
    include_bytes!("../../../../../assets/fonts/Roboto/Roboto-VariableFont_wdth,wght.ttf");

pub fn load_default_font() -> Result<FontArc, crate::core::afora_error::AforaError> {
    FontArc::try_from_vec(FONT_DATA.to_vec())
        .map_err(|e| crate::core::afora_error::AforaError::PostprocessError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::job::domain::job_config::COCO_LABELS;

    fn labels() -> Vec<String> {
        ["person", "bicycle", "car"].map(String::from).to_vec()
    }

    fn track(id: u64, class_id: u32) -> TrackingOutput {
        TrackingOutput {
            id,
            bbox: BoundingBox { x1: 10.0, y1: 20.0, x2: 50.0, y2: 60.0 },
            class_id,
            confidence: 0.875,
            predicted: false,
        }
    }

    #[test]
    fn track_color_is_stable_and_varies_between_ids() {
        assert_eq!(track_color(7), track_color(7));
        assert_ne!(track_color(1), track_color(2));
        assert_ne!(track_color(2), track_color(3));
    }

    #[test]
    fn validation_reports_unknown_variables_classes_colors_and_thickness() {
        let mut cfg = VisualizationConfig { label_template: "$zones $id".into(), line_thickness: 0, ..Default::default() };
        cfg.class_colors = [("car".into(), "#12345".into()), ("tren".into(), "#000000".into())].into();
        let errors = cfg.validate(&labels());
        assert_eq!(errors.len(), 4, "{errors:#?}");
        assert!(errors[0].contains("$zones"));
        let coco: Vec<String> = COCO_LABELS.iter().map(|s| s.to_string()).collect();
        assert!(VisualizationConfig::default().validate(&coco).is_empty());
    }

    #[test]
    fn label_and_color_follow_the_config() {
        let font = load_default_font().unwrap();
        let cfg = VisualizationConfig { label_template: "#$id $class ($conf)".into(), ..Default::default() };
        let overlay = Overlay::new(cfg.clone(), labels(), font.clone());
        assert_eq!(overlay.label_text(&track(7, 2)), "#7 car (0.88)");
        assert_eq!(overlay.color(7, 2), track_color(7));

        let mut by_class_cfg = VisualizationConfig { trajectory_class_colors: true, ..cfg };
        by_class_cfg.class_colors.remove("person");
        let by_class = Overlay::new(by_class_cfg, labels(), font);
        assert_eq!(by_class.color(7, 2), Rgb([0x4F, 0xC3, 0xF7]));
        assert_eq!(by_class.color(8, 2), by_class.color(7, 2), "mismo color para la misma clase");
        assert_eq!(by_class.color(9, 0), track_color(9), "clase sin color: color por id");
    }

    #[test]
    fn drawing_respects_the_enabled_elements() {
        let font = load_default_font().unwrap();
        let blank = RgbImage::new(100, 100);
        let off = VisualizationConfig { draw_bbox: false, draw_center: false, draw_class_label: false, ..Default::default() };
        let mut img = blank.clone();
        Overlay::new(off.clone(), labels(), font.clone()).draw_tracks(&mut img, &[track(1, 2)]);
        assert_eq!(img, blank, "sin elementos activos no se dibuja nada");

        let mut img = blank.clone();
        let center_only = VisualizationConfig { draw_center: true, ..off };
        Overlay::new(center_only, labels(), font).draw_tracks(&mut img, &[track(1, 2)]);
        assert_ne!(*img.get_pixel(30, 40), Rgb([0, 0, 0]), "el centro de la caja");
        assert_eq!(*img.get_pixel(10, 20), Rgb([0, 0, 0]), "sin caja");
    }
}
