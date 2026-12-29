//! Profiling por eventos (fase 7). `stacktrace!(nombre, categoría, bloque)` mide el bloque;
//! `stacktrace!(nombre, categoría, frame = n, bloque)` además lo asocia a un frame.
//! Sin la feature `profiling` el macro se reduce al bloque, sin costo.
//!
//! Solo se registra la muestra: desde que el pipeline llega al frame de inicio
//! (`reach_frame`) hasta que llega al frame final o a `end_sample`. Cada hilo escribe en su propio buffer.

#[cfg(feature = "profiling")]
pub mod report;

#[cfg(feature = "profiling")]
mod recorder {
    use std::cell::OnceCell;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    /// Un bloque medido. `start_us` cuenta desde el inicio del proceso.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Event {
        pub name: &'static str,
        pub cat: &'static str,
        pub tid: u32,
        pub frame: Option<u64>,
        pub start_us: u64,
        pub dur_us: u32,
    }

    type Buffer = Arc<Mutex<Vec<Event>>>;

    static T0: OnceLock<Instant> = OnceLock::new();
    static RECORDING: AtomicBool = AtomicBool::new(false);
    static SAMPLE_START: AtomicU64 = AtomicU64::new(u64::MAX);
    static SAMPLE_END: AtomicU64 = AtomicU64::new(u64::MAX);
    /// Instantes (µs) en que la última etapa entró y salió de la muestra; 0 si no ocurrió.
    static WINDOW_START: AtomicU64 = AtomicU64::new(0);
    static WINDOW_END: AtomicU64 = AtomicU64::new(0);
    static NEXT_TID: AtomicU32 = AtomicU32::new(1);
    /// Buffers de todos los hilos con su nombre; solo se bloquea al registrar un hilo y al exportar.
    static THREADS: Mutex<Vec<(u32, String, Buffer)>> = Mutex::new(Vec::new());

    thread_local! {
        static LOCAL: OnceCell<(u32, Buffer)> = const { OnceCell::new() };
    }

    /// Nunca 0: en las marcas de la ventana 0 significa "no ocurrió", y el reloj empieza
    /// en la primera lectura, que puede ser la propia marca.
    #[inline]
    pub fn now_us() -> u64 {
        T0.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
    }

    #[inline]
    pub fn is_recording() -> bool {
        RECORDING.load(Ordering::Relaxed)
    }

    pub fn record(name: &'static str, cat: &'static str, frame: Option<u64>, start_us: u64, end_us: u64) {
        LOCAL.with(|local| {
            let (tid, buf) = local.get_or_init(|| {
                let tid = NEXT_TID.fetch_add(1, Ordering::Relaxed);
                let thread = std::thread::current();
                let name = thread.name().map(str::to_string).unwrap_or_else(|| format!("hilo-{tid}"));
                let buf: Buffer = Arc::default();
                if let Ok(mut threads) = THREADS.lock() {
                    threads.push((tid, name, buf.clone()));
                }
                (tid, buf)
            });
            // Solo este hilo escribe en su buffer: el candado nunca está disputado.
            if let Ok(mut events) = buf.lock() {
                let dur_us = end_us.saturating_sub(start_us).min(u32::MAX as u64) as u32;
                events.push(Event { name, cat, tid: *tid, frame, start_us, dur_us });
            }
        });
    }

    /// Prepara una muestra de los frames `[start_frame, end_frame)`; descarta lo registrado antes.
    pub fn begin_sample(start_frame: u64, end_frame: u64) {
        let _ = now_us();
        RECORDING.store(false, Ordering::Relaxed);
        SAMPLE_START.store(start_frame, Ordering::Relaxed);
        SAMPLE_END.store(end_frame, Ordering::Relaxed);
        WINDOW_START.store(0, Ordering::Relaxed);
        WINDOW_END.store(0, Ordering::Relaxed);
        let _ = take_events();
    }

    /// La última etapa del pipeline va a procesar este frame: se registra mientras esté
    /// dentro de la muestra, en todos los hilos.
    #[inline]
    pub fn reach_frame(frame: u64) {
        let inside = frame >= SAMPLE_START.load(Ordering::Relaxed) && frame < SAMPLE_END.load(Ordering::Relaxed);
        if inside != is_recording() {
            let mark = if inside { &WINDOW_START } else { &WINDOW_END };
            mark.store(now_us(), Ordering::Relaxed);
            RECORDING.store(inside, Ordering::Relaxed);
        }
    }

    /// Intervalo (µs) de la muestra medido en la última etapa del pipeline: de su llegada al
    /// frame de inicio a su llegada al final (o a `end_sample`). `None` si no empezó.
    /// Con etapas en hilos, los eventos de otras etapas pueden salirse de él por los bordes.
    pub fn sample_window() -> Option<(u64, u64)> {
        let start = WINDOW_START.load(Ordering::Relaxed);
        let end = match WINDOW_END.load(Ordering::Relaxed) {
            0 => now_us(),
            end => end,
        };
        (start > 0 && end > start).then_some((start, end))
    }

    /// Cierra la muestra y devuelve sus eventos y el nombre de cada hilo.
    pub fn end_sample() -> (Vec<Event>, Vec<(u32, String)>) {
        RECORDING.store(false, Ordering::Relaxed);
        SAMPLE_START.store(u64::MAX, Ordering::Relaxed);
        SAMPLE_END.store(u64::MAX, Ordering::Relaxed);
        take_events()
    }

    fn take_events() -> (Vec<Event>, Vec<(u32, String)>) {
        let threads = THREADS.lock().map(|t| t.clone()).unwrap_or_default();
        let mut events = Vec::new();
        let mut names = Vec::new();
        for (tid, name, buf) in threads {
            if let Ok(mut b) = buf.lock() {
                events.append(&mut b);
            }
            names.push((tid, name));
        }
        events.sort_by_key(|e| (e.start_us, e.tid));
        (events, names)
    }
}

#[cfg(feature = "profiling")]
pub use recorder::*;

/// Sin la feature no hay muestra: el pipeline puede llamarlo igual.
#[cfg(not(feature = "profiling"))]
#[inline(always)]
pub fn reach_frame(_frame: u64) {}

#[cfg(feature = "profiling")]
#[macro_export]
macro_rules! stacktrace {
    ($name:expr, $cat:expr, frame = $frame:expr, $block:expr) => {{
        if $crate::shared::profiling::is_recording() {
            let __start = $crate::shared::profiling::now_us();
            let __result = $block;
            $crate::shared::profiling::record($name, $cat, Some($frame), __start, $crate::shared::profiling::now_us());
            __result
        } else {
            $block
        }
    }};
    ($name:expr, $cat:expr, $block:expr) => {{
        if $crate::shared::profiling::is_recording() {
            let __start = $crate::shared::profiling::now_us();
            let __result = $block;
            $crate::shared::profiling::record($name, $cat, None, __start, $crate::shared::profiling::now_us());
            __result
        } else {
            $block
        }
    }};
}

#[cfg(not(feature = "profiling"))]
#[macro_export]
macro_rules! stacktrace {
    // Solo se toma referencia al frame (variables locales) para no dejar variables sin usar.
    ($name:expr, $cat:expr, frame = $frame:expr, $block:expr) => {{
        let _ = &$frame;
        $block
    }};
    ($name:expr, $cat:expr, $block:expr) => {{ $block }};
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    use super::*;

    #[test]
    fn records_only_inside_the_sample_and_per_thread() {
        begin_sample(10, 20);
        reach_frame(5);
        let _ = crate::stacktrace!("antes", "test", 1 + 1);
        reach_frame(10);
        let v = crate::stacktrace!("dentro", "test", frame = 10, 2 + 2);
        std::thread::Builder::new()
            .name("otro".into())
            .spawn(|| crate::stacktrace!("hilo", "test", ()))
            .unwrap()
            .join()
            .unwrap();
        reach_frame(20);
        crate::stacktrace!("despues", "test", ());
        let (t0, t1) = sample_window().unwrap();
        assert!(t0 < t1);
        let (events, threads) = end_sample();
        assert_eq!(v, 4);
        let mine: Vec<_> = events.iter().filter(|e| e.cat == "test").collect();
        assert_eq!(mine.iter().map(|e| e.name).collect::<Vec<_>>(), vec!["dentro", "hilo"]);
        assert_eq!(mine[0].frame, Some(10));
        assert_ne!(mine[0].tid, mine[1].tid);
        assert!(threads.iter().any(|(t, n)| *t == mine[1].tid && n == "otro"));
    }
}
