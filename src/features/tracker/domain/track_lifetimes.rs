use std::collections::BTreeMap;

use crate::features::tracker::domain::track_ended::TrackEnded;

/// Lleva cuándo se vio por última vez cada track y lo da por terminado cuando pasa más
/// frames sin verse de los que el algoritmo lo conserva: desde ahí su id no vuelve.
pub struct TrackLifetimes {
    max_lost: u64,
    /// Último frame (índice y pts_us) en que se vio cada track activo, por id.
    last_seen: BTreeMap<u64, (u64, i64)>,
    ended: Vec<TrackEnded>,
}

impl TrackLifetimes {
    pub fn new(max_lost: u64) -> Self {
        Self { max_lost, last_seen: BTreeMap::new(), ended: Vec::new() }
    }

    /// Registra los ids vistos en este frame y termina los que ya no pueden volver.
    pub fn observe(&mut self, ids: impl IntoIterator<Item = u64>, frame_index: u64, pts_us: i64) {
        for id in ids {
            self.last_seen.insert(id, (frame_index, pts_us));
        }
        let (max_lost, ended) = (self.max_lost, &mut self.ended);
        self.last_seen.retain(|&id, &mut (last_frame, last_pts_us)| {
            let alive = frame_index.saturating_sub(last_frame) <= max_lost;
            if !alive {
                ended.push(TrackEnded { id, last_pts_us });
            }
            alive
        });
    }

    pub fn take_ended(&mut self) -> Vec<TrackEnded> {
        std::mem::take(&mut self.ended)
    }

    /// Termina todos (fin del video), en orden de id.
    pub fn finish(&mut self) -> Vec<TrackEnded> {
        let mut ended = std::mem::take(&mut self.ended);
        ended.extend(
            std::mem::take(&mut self.last_seen)
                .into_iter()
                .map(|(id, (_, last_pts_us))| TrackEnded { id, last_pts_us }),
        );
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_ends_after_max_lost_frames_unseen_and_rest_at_finish() {
        let mut l = TrackLifetimes::new(2);
        l.observe([1, 2], 0, 0);
        l.observe([2], 1, 100);
        l.observe([2], 2, 200);
        assert!(l.take_ended().is_empty(), "1 lleva 2 frames sin verse: sigue vivo");
        l.observe([2], 3, 300);
        assert_eq!(l.take_ended(), vec![TrackEnded { id: 1, last_pts_us: 0 }]);
        assert_eq!(l.finish(), vec![TrackEnded { id: 2, last_pts_us: 300 }]);
    }
}
