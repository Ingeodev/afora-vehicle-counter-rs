//! Prueba de cierre de la fase 4 del PLAN: un video real produce un `.aftrk` que el lector
//! del crate `aftrk` abre y verifica (invariantes, clases filtradas, estados completados).
//!
//! Necesita el modelo de la familia compilada (tests/common) y el clip de prueba; si faltan, se omite.
#![cfg(feature = "aftrk")]

use std::path::Path;

use afora_core::features::job::application::job_config_loader::{load_job_config, parse_override};
use afora_core::features::job::application::job_runner::JobRunner;
use afora_core::features::job::domain::job_report::VideoStatus;

mod common;
use common::{INPUT_SIZE, MODEL};
const CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/videos/clip_5m00_6s.mp4");

#[test]
fn job_writes_a_valid_aftrk() {
    if !Path::new(MODEL).exists() || !Path::new(CLIP).exists() {
        eprintln!("omitida: falta {MODEL} o {CLIP}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("afora_vc_it_{}_aftrk", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let sets = [
        format!("input.path={CLIP}"),
        format!("output.dir={}", dir.display()),
        format!("detection.model={MODEL}"),
        format!("detection.input_size={INPUT_SIZE}"),
        "detection.batch_size=8".to_string(),
        "detection.classes=[car, bus, truck]".to_string(),
        // Corto a propósito: el clip dura 6 s, así hay varios guardados parciales.
        "output.partial.every_video_s=1".to_string(),
    ];
    let overrides: Vec<_> = sets.iter().map(|s| parse_override(s).unwrap()).collect();
    let cfg = load_job_config(None, &overrides).unwrap();
    let report = JobRunner::new(cfg, afora_cli::platform()).unwrap().run().unwrap();
    assert_eq!(report.videos[0].status, VideoStatus::Completed, "{:?}", report.videos[0].error);

    let path = dir.join("clip_5m00_6s.aftrk");
    assert!(report.videos[0].outputs.contains(&path));
    let reader = aftrk::Aftrk::open(&path).unwrap();

    let classes: Vec<i64> = reader.classes().unwrap().into_iter().map(|(id, _)| id).collect();
    assert_eq!(classes, vec![2, 5, 7]);

    let videos = reader.videos().unwrap();
    assert_eq!(videos[0].status.as_deref(), Some("completed"));
    assert_eq!(videos[0].frames, Some(90));
    assert_eq!(reader.runs().unwrap()[0].status.as_deref(), Some("completed"));

    let tracks = reader.tracks(videos[0].id).unwrap();
    assert!(!tracks.is_empty());
    for t in &tracks {
        assert_eq!(t.state.as_deref(), Some("closed"));
        assert!(classes.contains(&t.class_id.unwrap()));
        let points = reader.points(t.id).unwrap();
        assert_eq!(points.len() as i64, t.n_points);
        assert!(points.frame.iter().all(|&f| f < 90));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
