// Mapa de máquinas: una entrada por máquina y perfil medido. Se edita a mano al terminar
// cada barrido (fuente: bench/vast/barridos/<carpeta>/). s_por_hora = segundos de máquina por
// hora de video (mediana de 3); horas y costo para 72 h salen de ahí en graficas.js.
window.DATOS = window.DATOS || {};
window.DATOS.maquinas = [
  { maquina: "RTX 3090 · CZ", host: 3497, gpu: "RTX 3090", cpu: "EPYC 7452", vcpu: 16, precio: 0.402, nvdec: false,
    etiqueta: "3090 base", posicion: "bottom right",
    perfil: "CPU, 2 videos, f32 (base)", preproceso: "cpu", s_por_hora: 196, degradacion_pct: 0, fuente: "superficie", seccion: 12 },
  { maquina: "RTX 3090 · CZ", host: 3497, gpu: "RTX 3090", cpu: "EPYC 7452", vcpu: 16, precio: 0.402, nvdec: false,
    etiqueta: "3090 TensorRT", posicion: "top left",
    perfil: "CPU, 2 videos, TensorRT FP16", preproceso: "cpu", s_por_hora: 168, degradacion_pct: 0.4, fuente: "validacion", seccion: 12 },
  { maquina: "L4 · IE", host: null, gpu: "L4", cpu: "EPYC 7282", vcpu: 12.8, precio: 0.35, nvdec: true,
    etiqueta: "L4 TensorRT", posicion: "bottom center",
    perfil: "NVDEC + CPU, 4 videos, TensorRT FP16 u8", preproceso: "cpu", s_por_hora: 182, degradacion_pct: null, fuente: "20261229-0847*", seccion: 3 },
  { maquina: "RTX 4090 · HU", host: 501595, gpu: "RTX 4090", cpu: "EPYC 7K62", vcpu: 24, precio: 0.669, nvdec: false,
    etiqueta: "4090 base", posicion: "top center",
    perfil: "CPU, 2 videos, f32 (base)", preproceso: "cpu", s_por_hora: 480, degradacion_pct: 0, fuente: "gpu_preprocess", seccion: 13 },
  { maquina: "RTX 4090 · HU", host: 501595, gpu: "RTX 4090", cpu: "EPYC 7K62", vcpu: 24, precio: 0.669, nvdec: false,
    etiqueta: "4090 GPU", posicion: "top center",
    perfil: "GPU, 3 videos, f32", preproceso: "gpu", s_por_hora: 101.3, degradacion_pct: 1.29, fuente: "gpu_cubico", seccion: 13 },
  { maquina: "RTX 3090 · CZ", host: 3497, gpu: "RTX 3090", cpu: "EPYC 7452", vcpu: 16, precio: 0.402, nvdec: false,
    etiqueta: "3090 GPU", posicion: "bottom center",
    perfil: "GPU, 4 videos, f32", preproceso: "gpu", s_por_hora: 140.5, degradacion_pct: 1.29, fuente: "hilos", seccion: 14 },
  { maquina: "RTX 3090 · CZ", host: 3497, gpu: "RTX 3090", cpu: "EPYC 7452", vcpu: 16, precio: 0.402, nvdec: false,
    etiqueta: "3090 GPU + TensorRT", posicion: "bottom center",
    perfil: "GPU, 4 videos, TensorRT FP16", preproceso: "gpu", s_por_hora: 101.5, degradacion_pct: 1.93, fuente: "hilos", seccion: 14 },
];
