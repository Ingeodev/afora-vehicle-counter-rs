use std::sync::Arc;

pub use crate::features::tracker::domain::track_ended::TrackEnded;
use crate::features::tracker::domain::tracking_output::TrackingOutput;
use crate::shared::domain::frame::Frame;
use crate::shared::domain::video_info::VideoInfo;

/// Eventos que publica el núcleo. Es el contrato con los suscriptores: cambiarlo obliga a
/// actualizar la skill `afora-vc-arquitectura` y a todos los suscriptores.
pub enum TrackingSubscriberInput {
    /// Una vez por video, antes del primer frame.
    StreamStarted(Arc<VideoInfo>),
    /// Tracks activos de un frame, sin imagen.
    FrameTracks(Arc<FrameTracks>),
    /// El tracker eliminó una trayectoria: los suscriptores pueden liberar su estado.
    TrackEnded(TrackEnded),
    /// Imagen del frame; solo llega a los suscriptores que la piden, justo después de
    /// su `FrameTracks`.
    FrameImage(Arc<Frame>),
    /// Una sola vez por video, al final.
    StreamEnded(StreamEnd),
}

pub struct FrameTracks {
    pub frame_index: u64,
    pub pts_us: i64,
    pub tracks: Vec<TrackingOutput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEnd {
    Completed { frames: u64 },
    /// El núcleo falló a mitad del video; lo publicado hasta aquí es válido.
    Failed { frames: u64, error: String },
}
