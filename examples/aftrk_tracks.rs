//! Resumen por track de un .aftrk en CSV, para medir la degradación frente a una referencia.
//! uso: cargo run --release --example aftrk_tracks --no-default-features --features onnx,ppyoloe,aftrk -- archivo.aftrk
fn main() {
    let path = std::env::args().nth(1).expect("uso: aftrk_tracks archivo.aftrk");
    let file = aftrk::Aftrk::open(std::path::Path::new(&path)).expect("no se pudo abrir el .aftrk");
    println!("track,clase,t_inicio_us,t_fin_us,puntos");
    for video in file.videos().expect("videos") {
        for t in file.tracks(video.id).expect("tracks") {
            let class = t.class_id.map_or(-1, i64::from);
            println!("{},{},{},{},{}", t.raw_id.unwrap_or(-1), class, t.t_start_us, t.t_end_us, t.n_points);
        }
    }
}
