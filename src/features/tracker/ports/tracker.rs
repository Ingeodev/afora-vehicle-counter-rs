use crate::core::afora_error::AforaError;
use crate::features::tracker::domain::track_ended::TrackEnded;
use crate::features::tracker::domain::tracking_input::TrackingInput;
use crate::features::tracker::domain::tracking_output::TrackingOutput;

/// Asocia detecciones entre frames y entrega ids crudos. NO reasigna ni une ids, ni guarda
/// historial más allá de lo que el algoritmo necesita.
///
/// No exige `Send` (BoostTrack de jamtrack-rs no lo es): un pipeline con hilos construye el
/// tracker dentro del hilo que lo usa, a partir de `TrackerChoice`, que sí es `Send`.
pub trait Tracker {
    fn update(&mut self, tracking_input: TrackingInput) -> Result<Vec<TrackingOutput>, AforaError>;

    /// Trayectorias eliminadas desde la última llamada, en orden de id.
    fn take_ended(&mut self) -> Vec<TrackEnded>;

    /// Termina todas las trayectorias activas (fin del video), en orden de id.
    fn finish(&mut self) -> Vec<TrackEnded>;
}
