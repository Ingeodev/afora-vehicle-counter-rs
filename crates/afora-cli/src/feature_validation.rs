#[cfg(all(feature = "yolo11", feature = "ppyoloe"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "yolo11", feature = "picodet"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "yolo11", feature = "rtdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "yolo11", feature = "rfdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "ppyoloe", feature = "picodet"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "ppyoloe", feature = "rtdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "ppyoloe", feature = "rfdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "picodet", feature = "rtdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "picodet", feature = "rfdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

#[cfg(all(feature = "rtdetr", feature = "rfdetr"))]
compile_error!("Solo puede habilitarse una familia de modelo.");

// `cuda` incluye `onnx`, así que esta regla cubre también rk3588 + cuda.
#[cfg(all(feature = "rk3588", feature = "onnx"))]
compile_error!("Solo puede habilitarse un backend: onnx (CPU), cuda o rk3588.");

#[cfg(not(any(feature = "onnx", feature = "rk3588")))]
compile_error!("Debe habilitarse un backend: onnx (CPU), cuda o rk3588.");

#[cfg(all(feature = "rk3588", feature = "rtdetr"))]
compile_error!("RT-DETR no está soportado en RK3588.");

#[cfg(all(feature = "rk3588", feature = "rfdetr"))]
compile_error!("RF-DETR no está soportado en RK3588.");
#[cfg(not(any(feature = "yolo11", feature = "ppyoloe", feature = "picodet", feature = "rtdetr", feature = "rfdetr")))]
compile_error!("Debe habilitarse una familia de modelo: yolo11, ppyoloe o picodet.");

#[cfg(any(feature = "rtdetr", feature = "rfdetr"))]
compile_error!("RT-DETR y RF-DETR todavía no tienen postprocesador.");
