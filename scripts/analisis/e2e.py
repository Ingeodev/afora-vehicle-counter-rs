"""Resume una prueba de punta a punta (scripts/e2e/aforo_r2.sh) en tramos para la línea de tiempo.

Sirve para las dos versiones: aforo_r2.sh (SSH, compilación en la instancia) y aforo_v2.sh
(imagen Docker; eventos arranque, autoprueba_ok, motor_descargado o motor_construido).
uso: python3 e2e.py bench/e2e/<carpeta> docs/informes/datos/e2e.js [CLAVE]   (CLAVE por defecto: e2e)

Une los eventos locales y los de la instancia (corrigiendo la diferencia de reloj de
reloj.json), y escribe window.DATOS.e2e = {carpeta, maquina, tramos, resumen}: cada tramo es
{carril, etapa, inicio_s, fin_s} en segundos desde el inicio de la prueba.
Solo biblioteca estándar.
"""
import csv
import json
import sys
from pathlib import Path

INSTANCIA = [("crear_inicio", "lista", "crear y arrancar"), ("lista", "preparacion_fin", "preparar entorno"),
             ("preparacion_fin", "codigo_fin", "subir código"), ("codigo_fin", "compilacion_fin", "compilar"),
             ("compilacion_fin", "calentamiento_fin", "motor TensorRT"),
             # aforo_v2.sh
             ("crear_inicio", "arranque", "crear y bajar la imagen"), ("arranque", "autoprueba_ok", "autoprueba"),
             ("motor_construccion_inicio", "motor_construido", "motor TensorRT"),
             ("trabajador_inicio", "motor_descargado", "motor TensorRT desde R2")]
VIDEO = [("subida_inicio", "subida_fin", "subida local → R2"), ("subida_fin", "encolado", "espera de la instancia"),
         ("descarga_inicio", "descarga_fin", "descarga R2 → instancia"), ("descarga_fin", "proceso_inicio", "espera del binario"),
         ("proceso_inicio", "proceso_fin", "procesamiento"), ("aftrk_subida_inicio", "aftrk_subida_fin", "aftrk → R2")]


def leer(path, offset=0.0):
    with open(path) as f:
        # "autoprueba_ok:GPU:cc..." -> "autoprueba_ok": el detalle va tras los dos puntos.
        return [(float(r["t_epoch"]) - offset, r["actor"], r["video"], r["evento"].split(":")[0]) for r in csv.DictReader(f)]


def carril(video):
    # "22_04-12-2026_16.00.00.mp4" -> "video 22 · 16:00"
    num, _, hora = video.split("_")[:3]
    return f"video {num} · {hora[:5].replace('.', ':')}"


def resumir(carpeta):
    d = Path(carpeta)
    offset = json.loads((d / "reloj.json").read_text())["offset_instancia_s"]
    eventos = leer(d / "eventos_local.csv") + leer(d / "instancia" / "eventos.csv", offset)
    t0 = min(e[0] for e in eventos if e[3] == "inicio")
    # Primera vez de cada evento (el trabajador puede haberse reiniciado).
    t = {}
    for ts, _, v, ev in sorted(eventos):
        t.setdefault((v, ev), ts - t0)
    tramos = []
    for a, b, etapa in INSTANCIA:
        if ("-", a) in t and ("-", b) in t:
            tramos.append({"carril": "instancia", "etapa": etapa, "inicio_s": round(t["-", a], 1), "fin_s": round(t["-", b], 1)})
    # El código está arriba cuando arranca el trabajador; si codigo_fin llegó mucho después,
    # el orquestador se quedó esperando (artefacto de la prueba, no un costo del proceso).
    ini, fin = t.get(("-", "trabajador_inicio")), t.get(("-", "codigo_fin"))
    if ini is not None and fin is not None and fin - ini > 5:
        for tr in tramos:
            if tr["etapa"] == "subir código":
                tr["fin_s"] = round(ini, 1)
        tramos.append({"carril": "instancia", "etapa": "atasco del orquestador", "inicio_s": round(ini, 1), "fin_s": round(fin, 1)})
    videos = sorted({v for _, _, v, _ in eventos if v != "-"})
    for v in videos:
        for a, b, etapa in VIDEO:
            if (v, a) in t and (v, b) in t and t[v, b] - t[v, a] >= 0.5:
                tramos.append({"carril": carril(v), "etapa": etapa, "inicio_s": round(t[v, a], 1), "fin_s": round(t[v, b], 1)})
        # aforo_v2.sh no encola: entre la subida y la descarga, el video espera a que la instancia arranque
        # y, después, a que termine la descarga del anterior (la instancia baja un video a la vez).
        if (v, "encolado") not in t and (v, "subida_fin") in t and (v, "descarga_inicio") in t:
            a, b, lista = t[v, "subida_fin"], t[v, "descarga_inicio"], t.get(("-", "trabajador_inicio"), t[v, "descarga_inicio"])
            for ini, fin, etapa in ((a, min(lista, b), "espera de la instancia"), (max(a, lista), b, "cola de descarga")):
                if fin - ini >= 0.5:
                    tramos.append({"carril": carril(v), "etapa": etapa, "inicio_s": round(ini, 1), "fin_s": round(fin, 1)})
    if ("-", "trabajador_terminado") in t and ("-", "instancia_destruida") in t:
        tramos.append({"carril": "instancia", "etapa": "verificar y destruir",
                       "inicio_s": round(t["-", "trabajador_terminado"], 1), "fin_s": round(t["-", "instancia_destruida"], 1)})
    fallos = sorted({f"{v}: {ev}" for _, _, v, ev in eventos if "fallo" in ev or ev == "aftrk_falta"})
    ultimo_aftrk = max((t[v, "aftrk_subida_fin"] for v in videos if (v, "aftrk_subida_fin") in t), default=None)
    dur = lambda v, a, b: round(t[v, b] - t[v, a], 1) if (v, a) in t and (v, b) in t else None
    resumen = {
        "videos": len(videos),
        "primer_aftrk_s": round(min((t[v, "aftrk_subida_fin"] for v in videos if (v, "aftrk_subida_fin") in t), default=0), 1),
        "ultimo_aftrk_s": round(ultimo_aftrk, 1) if ultimo_aftrk else None,
        "total_s": round(t.get(("-", "instancia_destruida"), ultimo_aftrk or 0), 1),
        "instancia_lista_para_procesar_s": round(next((t["-", e] for e in ("calentamiento_fin", "motor_descargado", "motor_construido") if ("-", e) in t), 0), 1),
        "por_video": {v: {"subida_s": dur(v, "subida_inicio", "subida_fin"), "descarga_s": dur(v, "descarga_inicio", "descarga_fin"),
                          "proceso_s": dur(v, "proceso_inicio", "proceso_fin"), "aftrk_s": dur(v, "aftrk_subida_inicio", "aftrk_subida_fin")}
                      for v in videos},
        "fallos": fallos,
    }
    maquina = json.loads((d / "instancia.json").read_text()) if (d / "instancia.json").exists() else {}
    return {"carpeta": d.name, "maquina": maquina, "offset_reloj_s": offset, "tramos": tramos, "resumen": resumen}


if __name__ == "__main__":
    datos = resumir(sys.argv[1])
    clave = sys.argv[3] if len(sys.argv) > 3 else "e2e"
    Path(sys.argv[2]).write_text(f"window.DATOS = window.DATOS || {{}};\nwindow.DATOS.{clave} = "
                                 + json.dumps(datos, ensure_ascii=False, indent=1) + ";\n")
    print(json.dumps(datos["resumen"], ensure_ascii=False, indent=1))
