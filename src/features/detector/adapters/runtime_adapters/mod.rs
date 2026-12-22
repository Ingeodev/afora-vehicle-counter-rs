#[cfg(feature = "onnx")]
pub mod onnx_runtime;
#[cfg(feature = "rk3588")]
pub mod rknn_runtime;

// `cuda` activa `onnx`: el mismo OnnxRuntime registra el proveedor CUDA.
#[cfg(feature = "onnx")]
pub use onnx_runtime::OnnxRuntime as RuntimeImpl;

#[cfg(feature = "rk3588")]
pub use rknn_runtime::RknnRuntime as RuntimeImpl;
