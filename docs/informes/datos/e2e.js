window.DATOS = window.DATOS || {};
window.DATOS.e2e = {
 "carpeta": "dorsal-1809",
 "maquina": {
  "id": 68848864,
  "host_id": 3497,
  "gpu_name": "RTX 3090",
  "cpu_name": "AMD EPYC 7452 32-Core Processor",
  "cpu_cores_effective": 16.0,
  "dph_total": 0.4279111111111112,
  "geolocation": "Czechia, CZ",
  "inet_down": 874.4,
  "inet_up": 923.5
 },
 "offset_reloj_s": 1.539,
 "tramos": [
  {
   "carril": "instancia",
   "etapa": "crear y arrancar",
   "inicio_s": 0.0,
   "fin_s": 32.2
  },
  {
   "carril": "instancia",
   "etapa": "preparar entorno",
   "inicio_s": 32.2,
   "fin_s": 149.9
  },
  {
   "carril": "instancia",
   "etapa": "subir código",
   "inicio_s": 149.9,
   "fin_s": 191.0
  },
  {
   "carril": "instancia",
   "etapa": "compilar",
   "inicio_s": 564.3,
   "fin_s": 658.2
  },
  {
   "carril": "instancia",
   "etapa": "motor TensorRT",
   "inicio_s": 658.2,
   "fin_s": 1050.1
  },
  {
   "carril": "instancia",
   "etapa": "atasco del orquestador",
   "inicio_s": 191.0,
   "fin_s": 564.3
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "subida local → R2",
   "inicio_s": 0.0,
   "fin_s": 15.0
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "espera de la instancia",
   "inicio_s": 15.0,
   "fin_s": 1053.7
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 1052.1,
   "fin_s": 1063.9
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "procesamiento",
   "inicio_s": 1063.9,
   "fin_s": 1223.2
  },
  {
   "carril": "video 22 · 16:00",
   "etapa": "aftrk → R2",
   "inicio_s": 1223.3,
   "fin_s": 1226.7
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "subida local → R2",
   "inicio_s": 15.0,
   "fin_s": 30.0
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "espera de la instancia",
   "inicio_s": 30.0,
   "fin_s": 1057.0
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 1063.9,
   "fin_s": 1077.2
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "procesamiento",
   "inicio_s": 1077.2,
   "fin_s": 1238.6
  },
  {
   "carril": "video 23 · 16:30",
   "etapa": "aftrk → R2",
   "inicio_s": 1238.7,
   "fin_s": 1240.6
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "subida local → R2",
   "inicio_s": 30.0,
   "fin_s": 45.5
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "espera de la instancia",
   "inicio_s": 45.5,
   "fin_s": 1060.4
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "descarga R2 → instancia",
   "inicio_s": 1077.2,
   "fin_s": 1091.9
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "procesamiento",
   "inicio_s": 1091.9,
   "fin_s": 1251.6
  },
  {
   "carril": "video 24 · 17:00",
   "etapa": "aftrk → R2",
   "inicio_s": 1251.7,
   "fin_s": 1253.5
  }
 ],
 "resumen": {
  "videos": 3,
  "primer_aftrk_s": 1226.7,
  "ultimo_aftrk_s": 1253.5,
  "total_s": 1253.5,
  "instancia_lista_para_procesar_s": 1050.1,
  "por_video": {
   "22_04-12-2026_16.00.00.mp4": {
    "subida_s": 15.0,
    "descarga_s": 11.8,
    "proceso_s": 159.3,
    "aftrk_s": 3.4
   },
   "23_04-12-2026_16.30.00.mp4": {
    "subida_s": 14.9,
    "descarga_s": 13.2,
    "proceso_s": 161.4,
    "aftrk_s": 1.9
   },
   "24_04-12-2026_17.00.00.mp4": {
    "subida_s": 15.5,
    "descarga_s": 14.7,
    "proceso_s": 159.6,
    "aftrk_s": 1.8
   }
  },
  "fallos": []
 }
};
