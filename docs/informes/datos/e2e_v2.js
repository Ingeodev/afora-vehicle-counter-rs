window.DATOS = window.DATOS || {};
window.DATOS.e2e_v2 = {
 "carpeta": "gasolina-2009",
 "maquina": {
  "oferta": "46872553",
  "host_id": "3497",
  "gpu_name": "RTX_3090",
  "compute_cap": "860",
  "dph_total": "0.402",
  "geolocation": "Czechia,CZ"
 },
 "offset_reloj_s": 0,
 "tramos": [
  {
   "carril": "instancia",
   "etapa": "crear y bajar la imagen",
   "inicio_s": 2.8,
   "fin_s": 41.2
  },
  {
   "carril": "instancia",
   "etapa": "autoprueba",
   "inicio_s": 41.2,
   "fin_s": 41.9
  },
  {
   "carril": "instancia",
   "etapa": "motor TensorRT desde R2",
   "inicio_s": 41.9,
   "fin_s": 42.6
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "subida local → R2",
   "inicio_s": 0.4,
   "fin_s": 14.8
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 42.4,
   "fin_s": 54.9
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "procesamiento",
   "inicio_s": 55.0,
   "fin_s": 214.0
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "aftrk → R2",
   "inicio_s": 214.1,
   "fin_s": 215.9
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "espera de la instancia",
   "inicio_s": 14.8,
   "fin_s": 41.9
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "subida local → R2",
   "inicio_s": 14.8,
   "fin_s": 28.9
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 55.0,
   "fin_s": 68.4
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "procesamiento",
   "inicio_s": 68.4,
   "fin_s": 227.4
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "aftrk → R2",
   "inicio_s": 227.5,
   "fin_s": 229.6
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "espera de la instancia",
   "inicio_s": 28.9,
   "fin_s": 41.9
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "cola de descarga",
   "inicio_s": 41.9,
   "fin_s": 55.0
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "subida local → R2",
   "inicio_s": 28.9,
   "fin_s": 43.8
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 70.8,
   "fin_s": 87.9
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "procesamiento",
   "inicio_s": 87.9,
   "fin_s": 246.2
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "aftrk → R2",
   "inicio_s": 246.3,
   "fin_s": 248.6
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "cola de descarga",
   "inicio_s": 43.8,
   "fin_s": 70.8
  },
  {
   "carril": "instancia",
   "etapa": "verificar y destruir",
   "inicio_s": 251.1,
   "fin_s": 253.2
  }
 ],
 "resumen": {
  "videos": 3,
  "primer_aftrk_s": 215.9,
  "ultimo_aftrk_s": 248.6,
  "total_s": 253.2,
  "instancia_lista_para_procesar_s": 42.6,
  "por_video": {
   "22_04-12-2026_16.00.00.mp4": {
    "subida_s": 14.4,
    "descarga_s": 12.6,
    "proceso_s": 159.0,
    "aftrk_s": 1.7
   },
   "23_04-12-2026_16.30.00.mp4": {
    "subida_s": 14.1,
    "descarga_s": 13.4,
    "proceso_s": 159.0,
    "aftrk_s": 2.1
   },
   "24_04-12-2026_17.00.00.mp4": {
    "subida_s": 14.9,
    "descarga_s": 17.1,
    "proceso_s": 158.3,
    "aftrk_s": 2.2
   }
  },
  "fallos": []
 }
};
