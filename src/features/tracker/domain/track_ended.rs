/// Una trayectoria que el tracker dio por terminada.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackEnded {
    pub id: u64,
    /// Instante del último frame en que se vio la trayectoria.
    pub last_pts_us: i64,
}
