use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use aftrk::{Aftrk, Point, RunInfo, VideoRecord, Writer};

use crate::core::afora_error::AforaError;
use crate::features::detector::domain::detection::BoundingBox;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::{
    FrameTracks, StreamEnd, TrackEnded,
};
use crate::features::tracking_suscribers::ports::tracking_subscriber::TrackingSubscriber;
use crate::shared::domain::video_info::VideoInfo;

/// Lo que el `.aftrk` de un video necesita y el núcleo no conoce.
pub struct AftrkWriterConfig {
    pub path: PathBuf,
    pub overwrite: bool,
    /// Clases que se conservan: (id del modelo, nombre).
    pub classes: Vec<(u8, String)>,
    pub run: RunInfo,
    pub video_file_name: String,
    pub video_size_bytes: i64,
    /// Guardado parcial cada tanto tiempo de video...
    pub partial_every_us: i64,
    /// ...o cada tantos puntos, lo que llegue primero.
    pub partial_max_points: u64,
}

/// Guarda las trayectorias de un video en un `.aftrk`. Hace un guardado parcial
/// periódico: si el proceso muere, el archivo queda válido hasta el último.
pub struct AftrkWriterSubscriber {
    cfg: AftrkWriterConfig,
    writer: Option<Writer>,
    last_commit_us: Option<i64>,
}

impl AftrkWriterSubscriber {
    pub fn new(cfg: AftrkWriterConfig) -> Self {
        Self { cfg, writer: None, last_commit_us: None }
    }

    fn writer(&mut self) -> Result<&mut Writer, AforaError> {
        self.writer
            .as_mut()
            .ok_or_else(|| AforaError::OutputError("aftrk: evento antes de StreamStarted".into()))
    }
}

fn err(e: aftrk::AftrkError) -> AforaError {
    AforaError::OutputError(format!("aftrk: {e}"))
}

fn now() -> String {
    humantime::format_rfc3339_seconds(SystemTime::now()).to_string()
}

/// Punto de una caja: x, y en el centro del borde inferior (donde el vehículo toca el piso).
fn to_point(frame: u64, pts_us: i64, t: &TrackingOutput) -> Point {
    let BoundingBox { x1, y1, x2, y2 } = t.bbox;
    Point {
        frame: frame as u32,
        pts_us,
        x: (x1 + x2) / 2.0,
        y: y2,
        w: x2 - x1,
        h: y2 - y1,
        conf: (t.confidence.clamp(0.0, 1.0) * 255.0).round() as u8,
        cls: t.class_id as u8,
        flags: if t.predicted { aftrk::FLAG_PREDICTED } else { 0 },
    }
}

impl TrackingSubscriber for AftrkWriterSubscriber {
    fn on_stream_started(&mut self, info: &VideoInfo) -> Result<(), AforaError> {
        let path = &self.cfg.path;
        if path.exists() && !self.cfg.overwrite {
            return Err(AforaError::OutputError(format!("{} ya existe", path.display())));
        }
        // Con el archivo van su -wal y -shm: un WAL viejo junto a un archivo nuevo lo corrompe.
        for suffix in ["", "-wal", "-shm"] {
            let mut p = path.clone().into_os_string();
            p.push(suffix);
            match std::fs::remove_file(&p) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(AforaError::OutputError(format!("no se pudo borrar {}: {e}", path.display())));
                }
                _ => {}
            }
        }
        let mut w = Aftrk::create(path).map_err(err)?;
        let classes: Vec<(u8, &str)> = self.cfg.classes.iter().map(|(id, n)| (*id, n.as_str())).collect();
        w.set_classes(&classes).map_err(err)?;
        w.begin_run(&self.cfg.run).map_err(err)?;
        w.begin_video(&VideoRecord {
            file_name: self.cfg.video_file_name.clone(),
            sha256: info.sha256.clone(),
            size_bytes: self.cfg.video_size_bytes,
            width: info.width,
            height: info.height,
            time_base: info.time_base,
            fps: info.fps,
            duration_us: info.duration_us,
            recorded_at: None,
            offset_us: 0,
        })
        .map_err(err)?;
        self.writer = Some(w);
        Ok(())
    }

    fn on_frame_tracks(&mut self, ft: Arc<FrameTracks>) -> Result<(), AforaError> {
        let (every_us, max_points) = (self.cfg.partial_every_us, self.cfg.partial_max_points);
        let last = *self.last_commit_us.get_or_insert(ft.pts_us);
        let w = self.writer()?;
        for t in &ft.tracks {
            w.push(t.id as i64, to_point(ft.frame_index, ft.pts_us, t)).map_err(err)?;
        }
        if ft.pts_us - last >= every_us || w.points_since_commit() >= max_points {
            w.commit_partial(ft.pts_us, &now()).map_err(err)?;
            self.last_commit_us = Some(ft.pts_us);
        }
        Ok(())
    }

    fn on_track_ended(&mut self, ended: TrackEnded) -> Result<(), AforaError> {
        self.writer()?.end_track(ended.id as i64).map_err(err)
    }

    fn on_stream_ended(&mut self, end: &StreamEnd) -> Result<(), AforaError> {
        let w = self
            .writer
            .take()
            .ok_or_else(|| AforaError::OutputError("aftrk: StreamEnded sin StreamStarted".into()))?;
        match end {
            StreamEnd::Completed { frames } => w.finish(*frames, &now(), None),
            StreamEnd::Failed { frames, .. } => w.fail(*frames, &now(), None),
        }
        .map_err(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_uses_bottom_center_and_scales_confidence() {
        let t = TrackingOutput {
            id: 1,
            bbox: BoundingBox { x1: 10.0, y1: 20.0, x2: 30.0, y2: 60.0 },
            class_id: 2,
            confidence: 0.5,
            predicted: false,
        };
        let p = to_point(7, 1000, &t);
        assert_eq!((p.x, p.y, p.w, p.h), (20.0, 60.0, 20.0, 40.0));
        assert_eq!((p.frame, p.pts_us, p.conf, p.cls, p.flags), (7, 1000, 128, 2, 0));
        let predicted = TrackingOutput { predicted: true, ..t };
        assert_eq!(to_point(7, 1000, &predicted).flags, aftrk::FLAG_PREDICTED);
    }
}
