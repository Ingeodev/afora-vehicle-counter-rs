use std::sync::Arc;
use std::thread::JoinHandle;

use flume::{Sender, bounded};

use crate::core::afora_error::AforaError;
use crate::features::pipeline::ports::subscriber_broadcast::{SubscriberBroadcast, SubscriberBuilder};
use crate::features::tracking_suscribers::domain::tracking_subscriber_input::TrackingSubscriberInput;

/// Un hilo y un canal con límite por suscriptor. La política es `block`: con videos
/// grabados ningún evento se descarta y el núcleo espera al suscriptor más lento.
pub struct ThreadedSubscriberBroadcaster {
    subscribers: Vec<SubscriberThread>,
}

struct SubscriberThread {
    sender: Option<Sender<Arc<TrackingSubscriberInput>>>,
    handle: Option<JoinHandle<Result<(), AforaError>>>,
    wants_images: bool,
}

impl ThreadedSubscriberBroadcaster {
    /// `builders`: cómo construir cada suscriptor (dentro de su hilo), si necesita imágenes
    /// y el nombre de su hilo.
    pub fn new(builders: Vec<(SubscriberBuilder, bool, &'static str)>, capacity: usize) -> Self {
        let subscribers = builders
            .into_iter()
            .map(|(builder, wants_images, name)| {
                let (tx, rx) = bounded::<Arc<TrackingSubscriberInput>>(capacity.max(1));
                // Igual que `std::thread::spawn`, que también entra en pánico si el SO no crea el hilo.
                #[allow(clippy::expect_used)]
                let handle = std::thread::Builder::new().name(name.into()).spawn(move || -> Result<(), AforaError> {
                    // Se construye dentro del hilo: el suscriptor no necesita ser Send.
                    let mut subscriber = builder()?;
                    while let Ok(event) = rx.recv() {
                        subscriber.notify_event(event)?;
                    }
                    Ok(())
                }).expect("no se pudo crear el hilo del suscriptor");
                SubscriberThread { sender: Some(tx), handle: Some(handle), wants_images }
            })
            .collect();
        Self { subscribers }
    }
}

impl SubscriberBroadcast for ThreadedSubscriberBroadcaster {
    fn notify(&mut self, input: Arc<TrackingSubscriberInput>) -> Result<(), AforaError> {
        let is_image = matches!(input.as_ref(), TrackingSubscriberInput::FrameImage(_));
        for sub in &self.subscribers {
            if is_image && !sub.wants_images {
                continue;
            }
            if let Some(sender) = &sub.sender {
                // Solo falla si el hilo del suscriptor ya terminó, es decir, con error:
                // `shutdown` devuelve ese error.
                sender.send(input.clone()).map_err(|_| {
                    AforaError::ConfigurationError("un suscriptor terminó antes de tiempo".into())
                })?;
            }
        }
        Ok(())
    }

    fn wants_images(&self) -> bool {
        self.subscribers.iter().any(|s| s.wants_images)
    }

    fn shutdown(&mut self) -> Result<(), AforaError> {
        for sub in &mut self.subscribers {
            sub.sender = None;
        }
        let mut first_error = None;
        for sub in &mut self.subscribers {
            if let Some(handle) = sub.handle.take() {
                let result = handle.join().unwrap_or_else(|_| {
                    Err(AforaError::ConfigurationError("el hilo de un suscriptor entró en pánico".into()))
                });
                if let Err(e) = result {
                    first_error.get_or_insert(e);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl Drop for ThreadedSubscriberBroadcaster {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
