//! Búferes f32 grandes reutilizados entre lotes. glibc sirve con mmap todo bloque de más de
//! 32 MB y lo devuelve al sistema al liberarlo, así que cada lote nuevo (78 MB de entrada y
//! 43 MB de salida con lote 16) pagaba otra vez los fallos de página: ~25 ms por lote en la
//! RTX 3090.

use std::sync::Mutex;

static POOL: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());
/// Búferes guardados como máximo (lotes en vuelo entre etapas más margen).
const MAX_KEPT: usize = 6;
/// Por debajo de esto el allocator ya reutiliza bien; no vale la pena guardarlos.
const MIN_KEPT_LEN: usize = 1 << 20;

/// Un búfer de `len` elementos. Si viene del pool trae restos de otro lote: quien lo pide
/// debe escribirlo entero.
pub fn take(len: usize) -> Vec<f32> {
    let reused = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= len)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i);
        best.map(|i| pool.swap_remove(i))
    };
    match reused {
        Some(mut v) => {
            v.truncate(len);
            v.resize(len, 0.0);
            v
        }
        None => vec![0.0; len],
    }
}

/// Devuelve un búfer para que lo use otro lote.
pub fn give(v: Vec<f32>) {
    if v.capacity() < MIN_KEPT_LEN {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MAX_KEPT {
        pool.push(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_given_buffer_is_reused_with_the_requested_length() {
        let len = MIN_KEPT_LEN + 7;
        let v = take(len);
        let ptr = v.as_ptr();
        give(v);
        let again = take(len - 3);
        assert_eq!(again.len(), len - 3);
        assert_eq!(again.as_ptr(), ptr, "debe reutilizar la misma memoria");
        give(again);
    }
}
