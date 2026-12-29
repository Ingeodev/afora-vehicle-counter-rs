//! Prueba de cierre de la fase 8 del PLAN: el pipeline por etapas produce las mismas
//! trayectorias que el secuencial sobre el mismo video.
//!
//! Necesita el modelo de la familia compilada (tests/common) y el clip de prueba; si faltan, se omite.
#![cfg(feature = "aftrk")]

use std::path::{Path, PathBuf};

use afora_core::features::job::application::job_config_loader::{load_job_config, parse_override};
use afora_core::features::job::application::job_runner::JobRunner;
use afora_core::features::job::domain::job_report::VideoStatus;

mod common;
use common::{INPUT_SIZE, MODEL};
const CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/videos/clip_5m00_6s.mp4");

fn run(mode: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("afora_vc_it_{}_{mode}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let sets = [
        format!("input.path={CLIP}"),
        format!("output.dir={}", dir.display()),
        format!("detection.model={MODEL}"),
        format!("detection.input_size={INPUT_SIZE}"),
        "detection.batch_size=8".to_string(),
        format!("pipeline.mode={mode}"),
    ];
    let overrides: Vec<_> = sets.iter().map(|s| parse_override(s).unwrap()).collect();
    let cfg = load_job_config(None, &overrides).unwrap();
    let report = JobRunner::new(cfg, afora_cli::platform()).unwrap().run().unwrap();
    assert_eq!(report.videos[0].status, VideoStatus::Completed, "{:?}", report.videos[0].error);
    assert_eq!(report.videos[0].frames, 90);
    dir
}

/// Por trayectoria: id, clase, estado y sus puntos (frame, x, y).
type Trajectory = (i64, Option<i64>, Option<String>, Vec<(u32, f32, f32)>);

fn trajectories(path: &Path) -> Vec<Trajectory> {
    let reader = aftrk::Aftrk::open(path).unwrap();
    let video = reader.videos().unwrap()[0].id;
    reader
        .tracks(video)
        .unwrap()
        .into_iter()
        .map(|t| {
            let p = reader.points(t.id).unwrap();
            let points = (0..p.len()).map(|i| (p.frame[i], p.x[i], p.y[i])).collect();
            (t.id, t.class_id, t.state, points)
        })
        .collect()
}

#[test]
fn staged_pipeline_matches_sequential() {
    if !Path::new(MODEL).exists() || !Path::new(CLIP).exists() {
        eprintln!("omitida: falta {MODEL} o {CLIP}");
        return;
    }
    let sequential = run("sequential");
    let staged = run("staged");
    let a = trajectories(&sequential.join("clip_5m00_6s.aftrk"));
    let b = trajectories(&staged.join("clip_5m00_6s.aftrk"));
    assert!(!a.is_empty());
    assert_eq!(a, b);
    let _ = std::fs::remove_dir_all(&sequential);
    let _ = std::fs::remove_dir_all(&staged);
}
