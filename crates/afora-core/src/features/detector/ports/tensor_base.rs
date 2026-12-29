use std::borrow::Cow;
use std::fmt::Debug;
use std::sync::Arc;

use crate::features::detector::application::helpers::{bytes_to_f32, f32_slice_to_bytes};
use crate::shared::utilities::f32_pool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    U8,
    I8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLayout {
    Nchw,
    Nhwc,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantParams {
    pub scale: f32,
    pub zero_point: i32,
}

/// Describe forma y tipo de dato que un runtime espera o produce.
/// El pipeline consulta esto para producir bytes en el formato exacto
/// que el runtime necesita, sin que el pipeline conozca de antemano
/// si el runtime es ONNX (f32/NCHW) o RKNN (u8 cuantizado/NHWC).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSpec {
    pub shape: Vec<i64>, // ej. [1, 3, 640, 640]; -1 para dimensiones dinámicas
    pub dtype: TensorDType,
    pub layout: TensorLayout,
    pub quant: Option<QuantParams>,
}

impl TensorSpec {

    pub fn new(shape: Vec<i64>, dtype: TensorDType, layout: TensorLayout) -> Self {
        Self { shape: shape.to_vec(), dtype, layout, quant: None }
    }

    pub fn with_quant( mut self,   scale: f32, zero_point: i32,) -> Self {
        self.quant = Some(QuantParams{scale, zero_point});
        self
    }

    /// Verifica si un shape lógico (C, H, W) es compatible con este spec,
    /// contemplando tanto NCHW como NHWC con batch=1.
    pub fn matches_logical_shape(&self, b: u32, c: u32, h: u32, w: u32) -> bool {
        let nchw = [b as i64, c as i64, h as i64, w as i64];
        let nhwc = [b as i64, h as i64, w as i64, c as i64];

        fn matches(spec: &[i64], expected: &[i64]) -> bool {
            spec.len() == expected.len()
                && spec
                .iter()
                .zip(expected.iter())
                .all(|(&s, &e)| s == -1 || s == e)
        }

        matches(&self.shape, &nchw) || matches(&self.shape, &nhwc)
    }
}





/// Datos de un tensor. Los f32 viajan como f32: el lote de 16×3×640×640 pesa 78 MB y
/// pasarlo por bytes costaba una copia de ~40 ms en cada sentido.
#[derive(Debug, Clone)]
pub enum TensorData {
    F32(Vec<f32>),
    /// u8 o i8 crudos (RKNN).
    Bytes(Vec<u8>),
    /// En la memoria de un dispositivo (preprocesado en la GPU); lo lee el runtime con
    /// `device_ptr`, sin pasar por la CPU.
    Device(Arc<dyn DeviceBuffer>),
}

/// Búfer de un tensor en la memoria de un dispositivo, vivo mientras exista el `Arc`.
pub trait DeviceBuffer: Send + Sync + Debug {
    /// Puntero de dispositivo (CUdeviceptr en CUDA).
    fn device_ptr(&self) -> u64;
    fn device_id(&self) -> i32;
}

impl TensorData {
    /// Vista f32; solo copia si los datos son bytes.
    pub fn as_f32(&self) -> Cow<'_, [f32]> {
        match self {
            Self::F32(v) => Cow::Borrowed(v),
            Self::Bytes(b) => Cow::Owned(bytes_to_f32(b)),
            Self::Device(_) => panic!("tensor en dispositivo: el runtime lo lee con device_ptr"),
        }
    }

    /// Devuelve el búfer f32 al pool para el lote siguiente.
    pub fn recycle(self) {
        if let Self::F32(v) = self {
            f32_pool::give(v);
        }
    }

    /// Vista en bytes; solo copia si los datos son f32.
    pub fn as_bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::Bytes(b) => Cow::Borrowed(b),
            Self::F32(v) => Cow::Owned(f32_slice_to_bytes(v)),
            Self::Device(_) => panic!("tensor en dispositivo: el runtime lo lee con device_ptr"),
        }
    }
}
