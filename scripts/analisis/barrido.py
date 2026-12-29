"""Resume un barrido (scripts/vast/sweep.sh) en tiempo y degradación por combinación.

uso: python3 barrido.py CARPETA_DEL_BARRIDO REFERENCIA.aftrk SEGUNDOS_DE_VIDEO SALIDA.js

- tiempo: segundos de máquina por hora de video = 3600 * proceso_s / (videos * SEGUNDOS_DE_VIDEO),
  mediana de las repeticiones. proceso_s es el del proceso más lento, sin la carga del modelo.
- degradación: vehículos = tracks de al menos 1 s, por clase. Se compara con la referencia:
  degradacion_pct = sum_c |n_c - ref_c| / sum_c ref_c * 100; diferencia_pct = (N - ref) / ref * 100.
Escribe `window.DATOS["<carpeta>"] = {...}` para que el informe HTML lo cargue con <script src>.
Solo usa la biblioteca estándar; el .aftrk se lee con el ejemplo aftrk_tracks de Cargo.
"""
import csv
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN_US = 1_000_000


def vehicles(aftrk):
    out = subprocess.run(
        ["cargo", "run", "-q", "--release", "--example", "aftrk_tracks", "--no-default-features",
         "--features", "onnx,ppyoloe,aftrk", "--", str(aftrk)],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    rows = csv.DictReader(out.splitlines())
    return Counter(r["clase"] for r in rows if int(r["t_fin_us"]) - int(r["t_inicio_us"]) >= MIN_US)


def gpu_windows(dmon):
    """[(hh:mm:ss, sm%)] del nvidia-smi dmon; vacío si no hay GPU."""
    samples = []
    if dmon.exists():
        for line in dmon.read_text().splitlines():
            p = line.split()
            if len(p) > 2 and ":" in p[0] and p[2].isdigit():
                samples.append((p[0], int(p[2])))
    return samples


def degradation(counts, ref):
    total = sum(ref.values())
    l1 = sum(abs(counts[c] - ref[c]) for c in set(ref) | set(counts))
    return round(100 * l1 / total, 2), round(100 * (sum(counts.values()) - total) / total, 2)


def main(folder, ref_path, video_s, out_js):
    folder = Path(folder)
    ref = vehicles(ref_path)
    gpu = gpu_windows(folder / "gpu_dmon.txt")
    runs = defaultdict(list)
    for r in csv.DictReader(open(folder / "resultados.csv")):
        runs[r["id"]].append(r)
    result = {}
    for rid, reps in runs.items():
        ok = [r for r in reps if r["ok"] == "1" and r["proceso_s"]]
        if not ok:
            result[rid] = {"fallo": True}
            continue
        n = int(ok[0]["videos"])
        secs = [3600 * float(r["proceso_s"]) / (n * video_s) for r in ok]
        util = [u for r in ok for t, u in gpu if r["inicio"] <= t <= r["fin"]]
        item = {
            "videos": n,
            "s_por_hora": round(statistics.median(secs), 1),
            "s_por_hora_min": round(min(secs), 1),
            "s_por_hora_max": round(max(secs), 1),
            "velocidad": round(n * video_s / statistics.median(float(r["proceso_s"]) for r in ok), 2),
            "cpu_s_por_hora": round(statistics.median(
                3600 * (float(r["cpu_usuario_s"]) + float(r["cpu_sistema_s"])) / (n * video_s) for r in ok), 0),
            "gpu_pct": round(statistics.mean(util), 0) if util else None,
            "rss_gb": round(max(int(r["rss_max_kb"]) for r in ok) / 2**20, 2),
            "repeticiones": len(ok),
        }
        aftrk = folder / "aftrk" / f"{rid}.aftrk"
        if aftrk.exists():
            counts = vehicles(aftrk)
            item["vehiculos"] = sum(counts.values())
            item["degradacion_pct"], item["diferencia_pct"] = degradation(counts, ref)
        result[rid] = item
    payload = {"referencia_vehiculos": sum(ref.values()), "segundos_video": video_s, "filas": result}
    Path(out_js).write_text(
        "window.DATOS = window.DATOS || {};\n"
        f"window.DATOS[{json.dumps(folder.name)}] = {json.dumps(payload, ensure_ascii=False, indent=1)};\n")
    for rid, item in result.items():
        print(rid, item)


if __name__ == "__main__":
    # Autocomprobación de la métrica: una moto que pasa a auto cuenta 2 diferencias.
    assert degradation(Counter({"2": 11, "3": 9}), Counter({"2": 10, "3": 10})) == (10.0, 0.0)
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
