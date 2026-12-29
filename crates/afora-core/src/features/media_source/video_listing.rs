use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::core::afora_error::AforaError;

/// Orden en que se procesan los videos de una carpeta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoOrder {
    /// Por ruta, alfabético.
    Name,
    /// Por fecha de modificación; a igual fecha, por ruta (orden determinista).
    Mtime,
}

/// Videos a procesar: el archivo mismo, o los de la carpeta cuya extensión esté en
/// `extensions` (sin distinguir mayúsculas). Solo enumera y ordena; no abre ningún video.
pub fn list_videos(
    path: &Path,
    recursive: bool,
    extensions: &[String],
    order: VideoOrder,
) -> Result<Vec<PathBuf>, AforaError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }

    let mut videos = Vec::new();
    collect(path, recursive, extensions, &mut videos)?;

    match order {
        VideoOrder::Name => videos.sort(),
        VideoOrder::Mtime => {
            let mut keyed = videos
                .into_iter()
                .map(|p| Ok((modified(&p)?, p)))
                .collect::<Result<Vec<(SystemTime, PathBuf)>, AforaError>>()?;
            keyed.sort();
            videos = keyed.into_iter().map(|(_, p)| p).collect();
        }
    }
    Ok(videos)
}

fn collect(dir: &Path, recursive: bool, extensions: &[String], out: &mut Vec<PathBuf>) -> Result<(), AforaError> {
    let io_err = |e: std::io::Error| AforaError::MediaError(format!("{}: {e}", dir.display()));
    for entry in std::fs::read_dir(dir).map_err(io_err)? {
        let path = entry.map_err(io_err)?.path();
        if path.is_dir() {
            if recursive {
                collect(&path, recursive, extensions, out)?;
            }
        } else if has_extension(&path, extensions) {
            out.push(path);
        }
    }
    Ok(())
}

fn has_extension(path: &Path, extensions: &[String]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| extensions.iter().any(|wanted| wanted.eq_ignore_ascii_case(ext)))
}

fn modified(path: &Path) -> Result<SystemTime, AforaError> {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .map_err(|e| AforaError::MediaError(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("afora_vc_list_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("sub")).unwrap();
        for f in ["b.mp4", "a.MP4", "c.dav", "notas.txt", "sub/d.mkv"] {
            std::fs::write(root.join(f), b"").unwrap();
        }
        root
    }

    fn names(paths: &[PathBuf], root: &Path) -> Vec<String> {
        paths.iter().map(|p| p.strip_prefix(root).unwrap().to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn lists_by_extension_and_name() {
        let root = tree("flat");
        let exts: Vec<String> = ["mp4", "dav", "mkv"].iter().map(|s| s.to_string()).collect();
        let flat = list_videos(&root, false, &exts, VideoOrder::Name).unwrap();
        assert_eq!(names(&flat, &root), ["a.MP4", "b.mp4", "c.dav"]);
        let deep = list_videos(&root, true, &exts, VideoOrder::Name).unwrap();
        assert_eq!(names(&deep, &root), ["a.MP4", "b.mp4", "c.dav", "sub/d.mkv"]);
    }

    #[test]
    fn single_file_is_returned_as_is() {
        let root = tree("file");
        let file = root.join("notas.txt");
        assert_eq!(list_videos(&file, false, &[], VideoOrder::Name).unwrap(), vec![file]);
    }

    #[test]
    fn mtime_order_is_deterministic() {
        let root = tree("mtime");
        let exts = vec!["mp4".to_string()];
        let a = list_videos(&root, false, &exts, VideoOrder::Mtime).unwrap();
        let b = list_videos(&root, false, &exts, VideoOrder::Mtime).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
    }
}
