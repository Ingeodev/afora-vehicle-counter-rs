pub(crate) mod cpu;

#[cfg(feature = "rk3588")]
mod rknn_preprocessor;

#[cfg(feature = "rk3588")]
pub(crate) use rknn_preprocessor::RknnPreprocessor as PreprocessorImpl;

// CPU y CUDA usan el preprocesador CPU hasta que exista uno en GPU.
#[cfg(not(feature = "rk3588"))]
pub(crate) use cpu::CPUPreprocessor as PreprocessorImpl;
