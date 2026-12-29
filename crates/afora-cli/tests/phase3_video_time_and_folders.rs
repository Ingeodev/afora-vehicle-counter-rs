//! Pruebas de cierre de la fase 3 del PLAN:
//! - los PTS de cada frame coinciden con los de `ffprobe` en un video de fps variable;
//! - una carpeta con un video corrupto termina con los demás procesados.
//!
//! Necesitan `ffmpeg` y `ffprobe` en el PATH para generar los videos; la segunda, además,
//! el modelo de la familia compilada (tests/common). Si falta algo, la prueba se omite con aviso.

use std::path::{Path, PathBuf};
use std::process::Command;

use afora_core::features::job::application::job_config_loader::{load_job_config, parse_override};
use afora_core::features::job::application::job_runner::{JOB_REPORT_FILE, JobRunner};
use afora_core::features::job::domain::job_report::VideoStatus;
use afora_core::features::media_source::adapters::video_source::VideoSource;
use afora_core::shared::utilities::video_probe::{probe_video, ts_to_us};

mod common;
use common::{INPUT_SIZE, MODEL};

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("afora_vc_it_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn has_tool(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().is_ok_and(|o| o.status.success())
}

fn ffmpeg(args: &[&str]) {
    let status = Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().unwrap();
    assert!(status.success(), "ffmpeg falló: {args:?}");
}

/// 1 s a 30 fps y luego 2 s a 15 fps: el paso entre PTS cambia a mitad del video.
fn make_vfr_video(path: &Path) {
    ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30", "-t", "3",
        "-vf", "setpts='if(lt(N,30),N/30,1+(N-30)/15)/TB'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", path.to_str().unwrap(),
    ]);
}

fn make_cfr_video(path: &Path, frames: u32) {
    ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15",
        "-frames:v", &frames.to_string(), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        path.to_str().unwrap(),
    ]);
}

/// PTS por frame según ffprobe, más el inicio del stream, en unidades de time_base.
fn ffprobe_pts(path: &Path) -> (Vec<i64>, i64) {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp",
               "-of", "csv=p=0"])
        .arg(path)
        .output()
        .unwrap();
    let pts = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().trim_end_matches(',').parse::<i64>().unwrap())
        .collect();

    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_pts", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .unwrap();
    let start = String::from_utf8(out.stdout).unwrap().trim().parse::<i64>().unwrap_or(0);
    (pts, start)
}

#[test]
fn pts_match_ffprobe_on_variable_frame_rate_video() {
    if !has_tool("ffmpeg") || !has_tool("ffprobe") {
        eprintln!("omitida: falta ffmpeg/ffprobe");
        return;
    }
    let dir = work_dir("vfr");
    let video = dir.join("vfr.mp4");
    make_vfr_video(&video);

    let info = probe_video(&video).unwrap();
    let (expected_pts, start) = ffprobe_pts(&video);

    let mut source = VideoSource::new(video.clone()).unwrap();
    let frames: Vec<_> = source.by_ref().map(|f| f.unwrap()).collect();

    assert_eq!(frames.len(), expected_pts.len(), "número de frames");
    for (i, (frame, &pts)) in frames.iter().zip(&expected_pts).enumerate() {
        assert_eq!(frame.index, i as u64);
        assert_eq!(frame.pts, pts, "PTS del frame {i}");
        assert_eq!(frame.pts_us, ts_to_us(pts - start, info.time_base), "pts_us del frame {i}");
    }
    assert!(frames.windows(2).all(|w| w[1].pts_us > w[0].pts_us), "pts_us estrictamente creciente");

    // El paso entre frames cambia: no se puede reconstruir el tiempo con index / fps.
    let first_step = frames[1].pts_us - frames[0].pts_us;
    let last_step = frames[frames.len() - 1].pts_us - frames[frames.len() - 2].pts_us;
    assert!(last_step > first_step + 20_000, "el video de prueba debe tener fps variable");

    use afora_core::features::media_source::domain::frame_source::FrameSource;
    assert!(source.warnings().is_empty(), "no debe haber PTS reparados: {:?}", source.warnings());
}

fn folder_job(tag: &str, on_error: &str) -> Option<(PathBuf, afora_core::features::job::domain::job_report::JobReport)> {
    if !has_tool("ffmpeg") || !Path::new(MODEL).is_file() {
        eprintln!("omitida: falta ffmpeg o {MODEL}");
        return None;
    }
    let dir = work_dir(tag);
    let input = dir.join("videos");
    std::fs::create_dir_all(&input).unwrap();
    // Orden por nombre: a_corrupto.mp4 va primero, para probar que no detiene a los demás.
    std::fs::write(input.join("a_corrupto.mp4"), b"esto no es un video").unwrap();
    make_cfr_video(&input.join("b_bueno.mp4"), 6);
    make_cfr_video(&input.join("c_bueno.mp4"), 4);

    let out = dir.join("out");
    let sets = [
        format!("input.path={}", input.display()),
        format!("output.dir={}", out.display()),
        format!("detection.model={MODEL}"),
        format!("detection.input_size={INPUT_SIZE}"),
        "detection.batch_size=2".to_string(),
        "output.video.enabled=true".to_string(),
        format!("on_error={on_error}"),
    ];
    let overrides: Vec<_> = sets.iter().map(|s| parse_override(s).unwrap()).collect();
    let cfg = load_job_config(None, &overrides).unwrap();
    let report = JobRunner::new(cfg, afora_cli::platform()).unwrap().run().unwrap();
    Some((out, report))
}

#[test]
fn folder_with_corrupt_video_continues_with_the_rest() {
    let Some((out, report)) = folder_job("continue", "continue") else { return };

    assert_eq!((report.completed, report.failed, report.skipped), (2, 1, 0));
    let statuses: Vec<_> = report.videos.iter().map(|v| v.status).collect();
    assert_eq!(statuses, [VideoStatus::Failed, VideoStatus::Completed, VideoStatus::Completed]);
    assert!(report.videos[0].error.is_some());
    assert_eq!(report.videos[1].frames, 6);
    assert_eq!(report.videos[2].frames, 4);
    assert_eq!(report.videos[1].info.as_ref().unwrap().fps, (15, 1));
    assert!(out.join("b_bueno.mp4").is_file());
    assert!(out.join("c_bueno.mp4").is_file());

    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join(JOB_REPORT_FILE)).unwrap()).unwrap();
    assert_eq!(saved["completed"], 2);
    assert_eq!(saved["videos"][0]["status"], "failed");
}

#[test]
fn folder_with_on_error_stop_skips_the_rest() {
    let Some((_, report)) = folder_job("stop", "stop") else { return };
    assert_eq!((report.completed, report.failed, report.skipped), (0, 1, 2));
}
