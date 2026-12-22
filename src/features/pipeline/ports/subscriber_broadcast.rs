use std::sync::Arc;

use crate::core::afora_error::AforaError;
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::TrackingSubscriberInput;
use crate::features::tracking_suscribers::ports::tracking_subscriber::TrackingSubscriber;

pub type SubscriberBuilder = Box<dyn FnOnce() -> Result<Box<dyn TrackingSubscriber>, AforaError> + Send>;

/// Reparte los eventos del núcleo a los suscriptores.
pub trait SubscriberBroadcast: Send {
    /// Entrega el evento a cada suscriptor que lo necesita. Con archivos no se descarta nada:
    /// si un suscriptor se atrasa, espera. Falla si un suscriptor terminó con error.
    fn notify(&mut self, input: Arc<TrackingSubscriberInput>) -> Result<(), AforaError>;

    /// Si algún suscriptor pidió imágenes; si ninguno, el núcleo no publica `FrameImage`.
    fn wants_images(&self) -> bool;

    /// Cierra los canales y espera a que cada suscriptor termine. Devuelve el primer error
    /// de un suscriptor. Es idempotente.
    fn shutdown(&mut self) -> Result<(), AforaError>;
}
