//! Salidas de una muestra de profiling: `events.csv`, `trace.json` (Perfetto),
//! `summary.json`, `timeline.png` y una fila en `history.csv`.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_line_segment_mut, draw_text_mut};
use imageproc::rect::Rect;

use super::Event;
use crate::shared::domain::overlay::{load_default_font, track_color};

/// Lo que la muestra no sabe de sí misma.
pub struct SampleMeta {
    /// Sin descripción no se agrega fila al histórico.
    pub description: Option<String>,
    /// Nombre del archivo de configuración (sin extensión); vacío si no hubo archivo.
    pub config: String,
    pub backend: String,
    pub family: String,
    pub model: String,
    pub video: String,
    pub batch: u32,
    pub start_frame: u64,
    /// fps del video como fracción (num, den).
    pub fps: (i32, i32),
    /// Frames de la muestra que el pipeline procesó.
    pub frames: u64,
    /// Frames procesados en toda la corrida (calentamiento + muestra) y su tiempo real.
    pub frames_total: u64,
    pub elapsed_total_s: f64,
    pub gpu: String,
    /// Columnas del histórico a renombrar: (viejo, nuevo), sin el sufijo `_ms`.
    pub renames: Vec<(String, String)>,
}

pub struct SampleReport {
    pub run_dir: PathBuf,
    pub frames: u64,
    pub speed_x: f64,
    pub history_row: bool,
}

/// Columnas fijas: las de bench/README.md y luego las del PLAN.
const FIXED_COLUMNS: [&str; 15] = [
    "fecha", "descripcion", "git_commit", "config", "backend", "familia", "modelo", "batch_size",
    "frames_muestra", "frames_totales", "fps_total", "video", "frame_inicio", "velocidad_x", "gpu",
];

struct ProcessStats {
    count: usize,
    total_us: u64,
    p50_us: u32,
    p95_us: u32,
}

/// Escribe las salidas de la muestra en `output_dir/runs/<fecha>_<video>/` y, si hay
/// descripción, agrega su fila a `output_dir/history.csv`.
pub fn write_report(
    events: Vec<Event>,
    threads: &[(u32, String)],
    meta: &SampleMeta,
    output_dir: &Path,
) -> io::Result<SampleReport> {
    // La muestra va del primer al último evento con frame; los eventos sin frame cuentan
    // si empiezan dentro de ese intervalo.
    let framed = events.iter().filter(|e| e.frame.is_some());
    let span_start = framed.clone().map(|e| e.start_us).min();
    let span_end = framed.clone().map(|e| e.start_us + e.dur_us as u64).max();
    let (Some(t0), Some(t1)) = (span_start, span_end) else {
        return Err(io::Error::other(
            "la muestra no registró frames: ¿el video tiene menos frames que profiling.start_frame?",
        ));
    };
    let events: Vec<Event> = events.into_iter().filter(|e| e.start_us >= t0 && e.start_us <= t1).collect();
    let frames = meta.frames;

    let real_s = (t1 - t0) as f64 / 1e6;
    let (num, den) = meta.fps;
    let video_s = if num > 0 { frames as f64 * den as f64 / num as f64 } else { 0.0 };
    let speed_x = if real_s > 0.0 { video_s / real_s } else { 0.0 };

    let stats = process_stats(&events);
    let now = SystemTime::now();
    let stamp = humantime::format_rfc3339_seconds(now).to_string();
    // "2026-12-23T00:06:49Z" -> "20261223-000649"
    let compact: String = stamp.chars().filter(|c| c.is_ascii_digit() || *c == 'T').collect::<String>().replace('T', "-");
    let label = if meta.config.is_empty() { &meta.video } else { &meta.config };
    let run_dir = output_dir.join("runs").join(format!("{compact}_{label}"));
    std::fs::create_dir_all(&run_dir)?;

    write_events_csv(&run_dir.join("events.csv"), &events, t0)?;
    write_trace_json(&run_dir.join("trace.json"), &events, threads, t0)?;
    let summary = serde_json::json!({
        "fecha": stamp,
        "descripcion": meta.description,
        "config": meta.config,
        "backend": meta.backend,
        "familia": meta.family,
        "modelo": meta.model,
        "video": meta.video,
        "lote": meta.batch,
        "frame_inicio": meta.start_frame,
        "frames": frames,
        "segundos_video": video_s,
        "segundos_reales": real_s,
        "velocidad_x": speed_x,
        "gpu": meta.gpu,
        "procesos": stats.iter().map(|(name, s)| (name.to_string(), serde_json::json!({
            "eventos": s.count,
            "total_ms": s.total_us as f64 / 1e3,
            "promedio_por_frame_ms": per_frame_ms(s, frames),
            "p50_ms": s.p50_us as f64 / 1e3,
            "p95_ms": s.p95_us as f64 / 1e3,
        }))).collect::<serde_json::Map<_, _>>(),
    });
    std::fs::write(run_dir.join("summary.json"), serde_json::to_vec_pretty(&summary).map_err(io::Error::other)?)?;
    draw_timeline(&run_dir.join("timeline.png"), &events, threads, t0, t1)?;

    let history_row = match &meta.description {
        Some(desc) if !desc.trim().is_empty() => {
            let commit = git_commit();
            let fps_total = meta.frames_total as f64 / meta.elapsed_total_s.max(1e-9);
            let mut row: BTreeMap<String, String> = [
                ("fecha", stamp.clone()),
                ("descripcion", desc.replace(['\n', '\r'], " ")),
                ("git_commit", commit.clone()),
                ("config", meta.config.clone()),
                ("backend", meta.backend.clone()),
                ("familia", meta.family.clone()),
                ("modelo", meta.model.clone()),
                ("batch_size", meta.batch.to_string()),
                ("frames_muestra", frames.to_string()),
                ("frames_totales", meta.frames_total.to_string()),
                ("fps_total", format!("{fps_total:.3}")),
                ("video", meta.video.clone()),
                ("frame_inicio", meta.start_frame.to_string()),
                ("velocidad_x", format!("{speed_x:.3}")),
                ("gpu", meta.gpu.clone()),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
            for (name, s) in &stats {
                row.insert(format!("{name}_ms"), format!("{:.3}", per_frame_ms(s, frames)));
            }
            append_history(&output_dir.join("history.csv"), &row, &meta.renames)?;
            append_renames(&output_dir.join("renames.csv"), &meta.renames, &stamp, &commit)?;
            true
        }
        _ => false,
    };

    Ok(SampleReport { run_dir, frames, speed_x, history_row })
}

fn per_frame_ms(s: &ProcessStats, frames: u64) -> f64 {
    s.total_us as f64 / 1e3 / frames.max(1) as f64
}

fn process_stats(events: &[Event]) -> BTreeMap<&'static str, ProcessStats> {
    let mut durations: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    for e in events {
        durations.entry(e.name).or_default().push(e.dur_us);
    }
    durations
        .into_iter()
        .map(|(name, mut d)| {
            d.sort_unstable();
            let pct = |p: f64| d[((d.len() - 1) as f64 * p).round() as usize];
            let stats = ProcessStats {
                count: d.len(),
                total_us: d.iter().map(|&x| x as u64).sum(),
                p50_us: pct(0.5),
                p95_us: pct(0.95),
            };
            (name, stats)
        })
        .collect()
}

fn write_events_csv(path: &Path, events: &[Event], t0: u64) -> io::Result<()> {
    let mut out = String::from("proceso,categoria,hilo,frame,inicio_us,duracion_us\n");
    for e in events {
        let frame = e.frame.map(|f| f.to_string()).unwrap_or_default();
        out.push_str(&format!("{},{},{},{frame},{},{}\n", e.name, e.cat, e.tid, e.start_us - t0, e.dur_us));
    }
    std::fs::write(path, out)
}

fn write_trace_json(path: &Path, events: &[Event], threads: &[(u32, String)], t0: u64) -> io::Result<()> {
    let mut trace: Vec<serde_json::Value> = threads
        .iter()
        .map(|(tid, name)| serde_json::json!({"name": "thread_name", "ph": "M", "pid": 1, "tid": tid, "args": {"name": name}}))
        .collect();
    trace.extend(events.iter().map(|e| {
        serde_json::json!({
            "name": e.name, "cat": e.cat, "ph": "X", "ts": e.start_us - t0, "dur": e.dur_us,
            "pid": 1, "tid": e.tid, "args": {"frame": e.frame},
        })
    }));
    let doc = serde_json::json!({ "traceEvents": trace, "displayTimeUnit": "ms" });
    std::fs::write(path, serde_json::to_vec(&doc).map_err(io::Error::other)?)
}


/// Cascada como el panel Performance de Chrome: una franja por hilo, una barra por evento
/// coloreada por proceso, eje en milisegundos y una línea vertical al inicio de cada lote.
fn draw_timeline(path: &Path, events: &[Event], threads: &[(u32, String)], t0: u64, t1: u64) -> io::Result<()> {
    const W: u32 = 1800;
    const LABEL_W: u32 = 200;
    const TOP: u32 = 36;
    const LANE_H: u32 = 26;
    const LEGEND_ROW: u32 = 22;
    let font = load_default_font().map_err(|e| io::Error::other(e.to_string()))?;
    let scale = ab_glyph::PxScale::from(15.0);

    let lanes: Vec<(u32, &str)> = threads
        .iter()
        .filter(|(tid, _)| events.iter().any(|e| e.tid == *tid))
        .map(|(tid, name)| (*tid, name.as_str()))
        .collect();
    let names: BTreeSet<&str> = events.iter().map(|e| e.name).collect();
    // Color por posición en el orden de nombres: tonos bien separados entre procesos.
    let color_of = |name: &str| track_color(names.iter().position(|n| *n == name).unwrap_or(0) as u64 + 1);
    let legend_cols = 4u32;
    let legend_h = names.len().div_ceil(legend_cols as usize) as u32 * LEGEND_ROW + 16;
    let h = TOP + lanes.len() as u32 * LANE_H + 12 + legend_h;

    let mut img = RgbImage::from_pixel(W, h, Rgb([255, 255, 255]));
    let black = Rgb([30, 30, 30]);
    let grey = Rgb([200, 200, 200]);
    let plot_w = (W - LABEL_W - 20) as f64;
    let span = (t1 - t0).max(1) as f64;
    let x_of = |t: u64| LABEL_W as f32 + ((t.saturating_sub(t0)) as f64 / span * plot_w) as f32;

    // Eje: 10 marcas en milisegundos.
    for i in 0..=10 {
        let t = t0 + (span * i as f64 / 10.0) as u64;
        let x = x_of(t);
        draw_line_segment_mut(&mut img, (x, TOP as f32 - 6.0), (x, (TOP + lanes.len() as u32 * LANE_H) as f32), grey);
        draw_text_mut(&mut img, black, x as i32 - 10, 4, scale, &font, &format!("{:.0} ms", (t - t0) as f64 / 1e3));
    }
    for (i, (tid, name)) in lanes.iter().enumerate() {
        let y = TOP + i as u32 * LANE_H;
        draw_text_mut(&mut img, black, 6, y as i32 + 5, scale, &font, name);
        for e in events.iter().filter(|e| e.tid == *tid) {
            let x0 = x_of(e.start_us) as i32;
            let w = ((x_of(e.start_us + e.dur_us as u64) as i32) - x0).max(1) as u32;
            draw_filled_rect_mut(&mut img, Rect::at(x0, y as i32 + 3).of_size(w, LANE_H - 6), color_of(e.name));
        }
    }
    // shortcut: el inicio de lote se reconoce por el evento "detection" del pipeline secuencial;
    // revisar al llegar el pipeline por etapas (fase 8).
    for e in events.iter().filter(|e| e.name == "detection" && e.frame.is_some()) {
        let x = x_of(e.start_us);
        draw_line_segment_mut(&mut img, (x, TOP as f32), (x, (TOP + lanes.len() as u32 * LANE_H) as f32), black);
    }
    let legend_y = TOP + lanes.len() as u32 * LANE_H + 16;
    let col_w = W / legend_cols;
    for (i, name) in names.iter().enumerate() {
        let (cx, cy) = ((i as u32 % legend_cols) * col_w + 10, legend_y + (i as u32 / legend_cols) * LEGEND_ROW);
        draw_filled_rect_mut(&mut img, Rect::at(cx as i32, cy as i32 + 3).of_size(14, 14), color_of(name));
        draw_text_mut(&mut img, black, cx as i32 + 20, cy as i32 + 1, scale, &font, name);
    }
    img.save(path).map_err(io::Error::other)
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Agrega una fila al histórico: solo se agregan filas y columnas, nunca se borran; las
/// columnas renombradas conservan sus valores. Escribe a un temporal y lo renombra.
fn append_history(path: &Path, row: &BTreeMap<String, String>, renames: &[(String, String)]) -> io::Result<()> {
    let (mut header, mut rows) = if path.exists() {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines().filter(|l| !l.is_empty()).map(parse_csv_line);
        let header = lines.next().unwrap_or_default();
        (header, lines.collect::<Vec<_>>())
    } else {
        (FIXED_COLUMNS.iter().map(|s| s.to_string()).collect(), Vec::new())
    };
    for (old, new) in renames {
        let (old, new) = (format!("{old}_ms"), format!("{new}_ms"));
        if header.contains(&new) {
            continue;
        }
        if let Some(col) = header.iter_mut().find(|c| **c == old) {
            *col = new;
        }
    }
    // Columna nueva (fija que falte en un histórico viejo, o proceso nuevo): al final.
    let fixed = FIXED_COLUMNS.iter().map(|s| s.to_string());
    let processes = row.keys().filter(|k| k.ends_with("_ms")).cloned();
    for key in fixed.chain(processes) {
        if !header.contains(&key) {
            header.push(key);
        }
    }
    rows.push(header.iter().map(|c| row.get(c).cloned().unwrap_or_default()).collect());

    let mut out = String::new();
    for line in std::iter::once(&header).chain(rows.iter()) {
        let mut cells: Vec<String> = line.iter().map(|c| csv_field(c)).collect();
        cells.resize(header.len(), String::new());
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    let tmp = path.with_extension("csv.tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(tmp, path)
}

fn append_renames(path: &Path, renames: &[(String, String)], stamp: &str, commit: &str) -> io::Result<()> {
    if renames.is_empty() {
        return Ok(());
    }
    let mut out = if path.exists() { std::fs::read_to_string(path)? } else { "fecha,commit,viejo,nuevo\n".into() };
    for (old, new) in renames {
        out.push_str(&format!("{stamp},{commit},{},{}\n", csv_field(old), csv_field(new)));
    }
    let tmp = path.with_extension("csv.tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(tmp, path)
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                chars.next();
                cell.push('"');
            }
            ('"', _) => quoted = !quoted,
            (',', false) => cells.push(std::mem::take(&mut cell)),
            (c, _) => cell.push(c),
        }
    }
    cells.push(cell);
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_roundtrip_with_commas_and_quotes() {
        let cells = ["a", "b, c", "di \"jo\"", ""];
        let line = cells.iter().map(|c| csv_field(c)).collect::<Vec<_>>().join(",");
        assert_eq!(parse_csv_line(&line), cells);
    }

    fn row(desc: &str, procs: &[(&str, &str)]) -> BTreeMap<String, String> {
        let mut r: BTreeMap<String, String> = [("fecha", "f"), ("descripcion", desc), ("gpu", "cpu")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        for (k, v) in procs {
            r.insert(format!("{k}_ms"), v.to_string());
        }
        r
    }

    #[test]
    fn history_adds_columns_keeps_values_and_renames() {
        let dir = std::env::temp_dir().join(format!("afora_vc_hist_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.csv");

        // Un histórico viejo con menos columnas fijas: se le agregan las que faltan.
        std::fs::write(&path, "fecha,descripcion,config\n").unwrap();
        append_history(&path, &row("base, inicial", &[("get_frame", "9.8"), ("tracking", "0.4")]), &[]).unwrap();
        append_history(&path, &row("nuevo", &[("decode", "5.1"), ("detection", "8.0")]), &[("get_frame".into(), "decode".into())]).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Vec<String>> = text.lines().map(parse_csv_line).collect();
        let col = |name: &str| lines[0].iter().position(|c| c == name).unwrap();
        assert_eq!(lines.len(), 3);
        assert!(!lines[0].contains(&"get_frame_ms".to_string()));
        assert_eq!(lines[1][col("decode_ms")], "9.8", "el renombre conserva los valores");
        assert_eq!(lines[2][col("decode_ms")], "5.1");
        assert_eq!(lines[1][col("detection_ms")], "", "columna nueva: vacía en filas viejas");
        assert_eq!(lines[2][col("tracking_ms")], "", "proceso ausente: celda vacía");
        assert_eq!(lines[1][col("descripcion")], "base, inicial");
        assert_eq!(lines[1][col("gpu")], "cpu", "columna fija que faltaba");
        assert_eq!(&lines[0][..3], ["fecha", "descripcion", "config"], "las columnas viejas no se mueven");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
