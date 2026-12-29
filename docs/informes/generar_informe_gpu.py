"""Genera el informe PDF de optimización GPU (RTX 3090 vs L4)."""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, KeepTogether)

REPO = "/mnt/INGEODEV_PRODUCTOS/afora-rust/afora_vc"
OUT = sys.argv[1]
import tempfile
TMP = tempfile.mkdtemp()


BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "/usr/share/fonts/truetype/dejavu/"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

def summary(folder):
    f = glob.glob(f"{REPO}/bench/vast/{folder}/profiling/runs/*/summary.json")[0]
    return json.load(open(f))["procesos"]

# ---------- datos medidos ----------
VIDEO_72H = 72 * 3600
PRICE = {"3090": 0.295, "L4": 0.35}
progresion = [  # (paso, velocidad x) RTX 3090, video de 30 min salvo el primero
    ("Base (clip 1 min)", 1.5), ("Hilos del decodificador", 3.2),
    ("Tensores f32 + memoria fijada\n+ postproceso fuera del detector", 9.3),
    ("Salidas reutilizadas\n+ etapa de preproceso", 10.8), ("Pool f32", 11.0),
    ("Conversión RGB por franjas\n(muestra)", 15.6), ("2 videos en paralelo", 19.9)]
l4 = [("Decodificación CPU, f32", 11.0), ("NVDEC, f32", 11.3), ("NVDEC, entrada u8", 11.5),
      ("2 en paralelo, f32", 13.8), ("4 en paralelo, f32", 15.5),
      ("TensorRT FP16, 1 video", 14.4), ("TensorRT FP16, 4 en paralelo", 19.8)]
s3090 = summary("20261229-003420_ppyoloe_s_cuda")
sl4 = summary("20261229-083548_ppyoloe_s_cuda")
strt = summary("20261229-084724_ppyoloe_s_trt_fp16")

def hours(speed): return VIDEO_72H / speed / 3600
escenarios = [  # (nombre, velocidad, precio/h, color)
    ("RTX 3090\n2 en paralelo, f32", 19.9, PRICE["3090"], BLUE),
    ("L4\n4 en paralelo, TensorRT FP16", 19.8, PRICE["L4"], ORANGE),
    ("L4\n4 en paralelo, f32", 15.5, PRICE["L4"], AQUA)]

# ---------- gráficas ----------
def save(fig, name):
    p = f"{TMP}/{name}.png"; fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); return p

def hbars(rows, color, name, xlabel, highlight_last=True, fmt="{:.1f}x"):
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 0.6))
    labels = [r[0] for r in rows][::-1]; vals = [r[1] for r in rows][::-1]
    ax.barh(labels, vals, color=color, height=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_xlabel(xlabel); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals) * 1.15)
    return save(fig, name)

g1 = hbars(progresion, BLUE, "g1", "Velocidad (segundos de video por segundo de proceso)")
g2 = hbars(l4, ORANGE, "g2", "Velocidad (segundos de video por segundo de proceso)")

# detector por lote de 16
fig, ax = plt.subplots(figsize=(7, 2.3))
det = [("RTX 3090, CUDA f32", s3090["ort_run"]["p50_ms"], BLUE),
       ("L4, CUDA f32", sl4["ort_run"]["p50_ms"], ORANGE),
       ("L4, TensorRT FP16", strt["ort_run"]["p50_ms"], AQUA)][::-1]
ax.barh([d[0] for d in det], [d[1] for d in det], color=[d[2] for d in det], height=0.55,
        edgecolor="white", linewidth=2)
for i, d in enumerate(det):
    ax.text(d[1] + 0.8, i, f"{d[1]:.1f} ms", va="center", color=INK)
ax.set_xlabel("ort_run p50 por lote de 16 imágenes (ms, menor es mejor)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(0, 70)
g3 = save(fig, "g3")

# decodificación NVDEC vs CPU (dos paneles, una escala cada uno)
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.2))
for axx, vals, title, unit in [(a, [208, 1050], "Frames por segundo (mayor es mejor)", ""),
                               (b, [58, 1.3], "Segundos de CPU consumidos (menor es mejor)", " s")]:
    axx.bar(["CPU (libavcodec)", "NVDEC"], vals, color=[INK2, ORANGE], width=0.55)
    for i, v in enumerate(vals):
        axx.text(i, v * 1.02, f"{v:g}{unit}", ha="center", va="bottom", color=INK)
    axx.set_title(title, fontsize=9, color=INK); axx.set_ylim(0, max(vals) * 1.2)
    axx.yaxis.grid(True, color=GRID); axx.set_axisbelow(True)
g4 = save(fig, "g4")

# escenario 72 h: horas y costo en paneles separados
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6))
names = [e[0] for e in escenarios]
hrs = [hours(e[1]) for e in escenarios]; cost = [h * e[2] for h, e in zip(hrs, escenarios)]
cols = [e[3] for e in escenarios]
for axx, vals, title, fmt in [(a, hrs, "Horas de máquina", "{:.2f} h"),
                              (b, cost, "Costo de GPU (USD)", "$ {:.2f}")]:
    axx.bar(range(3), vals, color=cols, width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        axx.text(i, v * 1.02, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=8.5)
    axx.set_xticks(range(3)); axx.set_xticklabels(["3090\nf32 ×2", "L4\nTRT FP16 ×4", "L4\nf32 ×4"], fontsize=7.5)
    axx.set_title(title, fontsize=9, color=INK); axx.set_ylim(0, max(vals) * 1.22)
    axx.yaxis.grid(True, color=GRID); axx.set_axisbelow(True)
g5 = save(fig, "g5")

# ---------- PDF ----------
pdfmetrics.registerFont(TTFont("DV", FONT + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", FONT + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVM", FONT + "DejaVuSansMono.ttf"))
from reportlab.lib.fonts import addMapping
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DVB"); addMapping("DV", 0, 1, "DV"); addMapping("DV", 1, 1, "DVB")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=9.5, leading=13.5,
                      textColor=colors.HexColor(INK), spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=11, textColor=colors.HexColor(INK2))
h1 = ParagraphStyle("h1", parent=body, fontName="DVB", fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=body, fontName="DVB", fontSize=11, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="DVB", fontSize=19, leading=24, spaceAfter=4)
cell = ParagraphStyle("c", parent=body, fontSize=8, leading=10.5, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="DVB")

def P(t, st=body): return Paragraph(t, st)
def fig(path, w=16.5, caption=None):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    out = [Image(path, width=w * cm, height=w * cm * ih / iw)]
    if caption: out.append(P(caption, small))
    return KeepTogether(out)
def table(rows, widths, bold_first=True):
    data = [[P(str(c), cellb if (i == 0 and bold_first) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t

s = []
s += [P("Optimización del procesamiento en GPU de afora_vc", title),
      P("Informe de investigación: RTX 3090 frente a NVIDIA L4 y elección de la máquina principal "
        "para 72 horas de video", small),
      P("Fecha: 29 de diciembre de 2026 · Rama <font name='DVM'>cuda</font> · "
        "Commits 2565c85 a c6d146c", small), Spacer(1, 8)]

s += [P("Resumen", h1),
      P("Partimos de 1,5x (1,5 segundos de video por cada segundo de proceso) y llegamos a "
        "<b>19,9x en la RTX 3090</b> y <b>19,8x en la L4</b>. Las dos máquinas tardarían lo mismo, "
        "unas <b>3,6 horas</b>, en procesar 72 horas de video en 144 archivos de 30 minutos. "
        "Con los precios medidos en Vast.ai, la 3090 cuesta <b>$1,07</b> y la L4 <b>$1,27</b>."),
      P("<b>Recomendación: usar la RTX 3090 como máquina principal</b>, porque es un 16 % más barata, "
        "da el mismo tiempo total y produce resultados idénticos a la referencia en precisión f32. "
        "La L4 queda como alternativa y como candidata a futuro: tiene NVDEC funcional y le sobra "
        "la mitad de la GPU, que se aprovecharía al mover el preprocesamiento a la GPU.")]

s += [P("1. Contexto y método", h1),
      table([["Elemento", "RTX 3090", "NVIDIA L4"],
             ["Proveedor y región", "Vast.ai, República Checa", "Vast.ai, Irlanda"],
             ["CPU disponible", "16 vCPU, EPYC 7452", "~12,8 núcleos efectivos, EPYC 7282"],
             ["Precio medido", "$0,295/h (puja interrumpible)", "$0,35/h (bajo demanda)"],
             ["NVDEC (decodificación por hardware)", "No disponible en ese host (error del driver en host multi-GPU)",
              "Funciona: 4 motores"],
             ["Video de prueba", "30 min, 2560x1440 HEVC, 27 016 frames", "Copia de 3 min del mismo video, 2 701 frames"]],
            [5, 5.75, 5.75]),
      Spacer(1, 6),
      P("Modelo PP-YOLOE+ s (COCO), lotes de 16 imágenes, pipeline por etapas de 4 hilos "
        "(lector, preproceso, detector y tracking) y sin escribir el video de salida. "
        "La <b>velocidad</b> es la duración del video dividida entre el tiempo de proceso. "
        "Los tiempos por etapa salen del perfilado integrado: la mediana (p50) sobre una muestra de 80 frames."),
      P("<b>Control de precisión.</b> Después de cada cambio comparamos el archivo de resultados "
        "<font name='DVM'>.aftrk</font> con la referencia: todos los tracks y todos sus puntos. "
        "En la 3090 todas las optimizaciones dieron un resultado byte a byte idéntico "
        "(3 735 tracks, 381 812 líneas). En la L4, NVDEC y la entrada u8 también son idénticos a la decodificación por CPU.")]

s += [PageBreak(), P("2. Optimizaciones aplicadas, con evidencia (RTX 3090)", h1),
      fig(g1, caption="Figura 1. Velocidad tras cada optimización en la RTX 3090, video de 30 minutos "
          "(la base se midió con un clip de 1 minuto). Carpetas de origen: bench/vast/20261229-*."),
      table([["Paso", "Qué cambió", "Evidencia"],
             ["Hilos del decodificador", "Se dejó que FFmpeg eligiera los hilos de decodificación HEVC (antes se usaba 1 solo).",
              "560 s para 30 min (3,2x)"],
             ["Tensores f32, memoria fijada e IoBinding", "Entrada y salida en memoria CUDA fijada; el postproceso pasa al hilo de tracking.",
              "193 s (9,3x)"],
             ["Salidas reutilizadas y etapa de preproceso", "El hilo detector solo hace inferencia; el preproceso es una etapa propia.",
              "167 s (10,8x)"],
             ["Pool f32", "Se reutilizan los bloques de más de 32 MB, que glibc devolvía al sistema en cada lote.",
              "164 s; el detector baja de 89 a 48,6 ms por lote"],
             ["Conversión RGB por franjas", "La conversión YUV a RGB se reparte en 8 franjas paralelas.",
              "Muestra a 15,6x; resultado idéntico"],
             ["Varios videos en paralelo", "Un proceso por video.",
              "2 videos: 181 s para 60 min (19,9x, GPU 64 %); 3 videos: 19,2x"]],
            [4, 7.5, 5]),
      Spacer(1, 4),
      P("Con 3 videos la velocidad no mejora: la CPU está saturada. Decodificar HEVC cuesta unos 10 ms "
        "de CPU por frame y redimensionar unos 5 ms, mientras la GPU queda al 63 %.")]

s += [P("3. NVDEC, entrada u8 y TensorRT (NVIDIA L4)", h1),
      fig(g4, caption="Figura 2. Decodificación del clip de 3 minutos con FFmpeg en la L4: "
          "NVDEC decodifica 5 veces más rápido y casi no usa CPU."),
      fig(g2, caption="Figura 3. Configuraciones medidas en la L4 con el clip de 3 minutos. Las filas "
          "en paralelo son el tiempo total de los procesos simultáneos."),
      P("<b>NVDEC</b> libera la CPU (58 s frente a 1,3 s), pero con un solo video apenas sube la velocidad (11,0x a 11,3x), "
        "porque el cuello de botella pasa al redimensionado en CPU. <b>La entrada u8</b> mueve a la GPU la conversión "
        "de cada píxel a f32 (con una tabla dentro del ONNX). El resultado es idéntico y la memoria baja de "
        "~3,1 a 2,66 GB. <b>TensorRT FP16</b> reduce la inferencia de 58 a 19 ms por lote, y con 4 videos alcanza "
        "19,8x con la GPU al 51 % y el decodificador al 5 %."),
      fig(g3, caption="Figura 4. Tiempo de inferencia por lote de 16 (ort_run, p50). "
          "La L4 en f32 es 1,7 veces más lenta que la 3090; con TensorRT FP16 la supera."),
      P("<b>Precisión de FP16.</b> No es byte a byte idéntico a f32: 392 tracks frente a 391 y "
        "37 790 puntos frente a 37 273 (+1,4 %). Hay 311 tracks de 15 puntos o más en los dos casos, "
        "y uno cambia de clase. Falta validarlo con los conteos por intersección.")]

s += [P("4. Comparación de las máquinas", h1),
      table([["Métrica", "RTX 3090", "L4"],
             ["Mejor velocidad medida", "19,9x (2 videos, f32 exacto)", "19,8x (4 videos, TensorRT FP16)"],
             ["Inferencia CUDA f32 por lote", f"{s3090['ort_run']['p50_ms']:.1f} ms", f"{sl4['ort_run']['p50_ms']:.1f} ms"],
             ["Inferencia TensorRT FP16 por lote", "Sin medir", f"{strt['ort_run']['p50_ms']:.1f} ms"],
             ["Uso de GPU con la mejor configuración", "63-64 %", "51 %"],
             ["NVDEC", "No en el host disponible", "Sí"],
             ["Límite actual", "CPU (decodificación HEVC y redimensionado)", "CPU (redimensionado ~7 ms por frame)"],
             ["Resultado frente a la referencia", "Idéntico", "Idéntico en f32; FP16 +1,4 % de puntos"],
             ["Precio por hora", "$0,295 (interrumpible)", "$0,35 (bajo demanda)"]],
            [5.5, 5.5, 5.5])]

s += [P("5. Escenario: 72 horas de video en archivos de 30 minutos", h1),
      P("Son 144 videos y 259 200 s de video. Horas = 259 200 / velocidad / 3 600, y costo = horas × precio por hora. "
        "Para la L4 con TensorRT se suma la carga del motor (~9 s por tanda de 4 videos). "
        "Con eso, cada tanda tarda 364 s para 2 horas de video."),
      fig(g5, caption="Figura 5. Tiempo y costo de GPU estimados para 72 horas de video."),
      table([["Configuración", "Velocidad", "Horas", "Costo", "USD por hora de video"]] +
            [[e[0].replace("\n", ", "), f"{e[1]:.1f}x", f"{h:.2f}", f"${c:.2f}", f"${c / 72:.4f}"]
             for e, h, c in zip(escenarios, hrs, cost)], [6, 2.4, 2, 2.2, 3.9]),
      Spacer(1, 4),
      P(f"Para empatar con la 3090, la L4 tendría que costar ${cost[0] / hrs[1]:.3f}/h o menos. "
        "En los dos casos el costo de la GPU es de poco más de un dólar: lo que más pesa en la práctica es "
        "<b>subir el video</b> (144 × ~400 MB ≈ 58 GB) y el disco de la instancia.")]

s += [P("6. Limitaciones del análisis", h1),
      P("• Las cifras de la 3090 salen del video de 30 minutos y las de la L4 del clip de 3 minutos. "
        "Dos corridas del clip difieren un 3 %, así que la comparación es razonable pero no exacta.<br/>"
        "• La 3090 corre en f32 exacto y la L4 en FP16, que todavía no está validado con los conteos.<br/>"
        "• El host de la 3090 era interrumpible y no tenía NVDEC; otro host 3090 podría tenerlo.<br/>"
        "• Los precios de Vast.ai cambian, y hay pocas ofertas de datacenter con una sola GPU.<br/>"
        "• No se midió TensorRT ni la entrada u8 en la 3090; se espera que le den margen adicional.", body)]

s += [P("7. Conclusión", h1),
      P("<b>Máquina principal: RTX 3090.</b> Procesa las 72 horas en unas 3,6 horas por $1,07, el mismo tiempo que la L4 "
        "y $0,20 menos, con resultados idénticos a la referencia. Hay que elegir un host de datacenter con una sola GPU "
        "y destruir la instancia al terminar, porque los videos contienen placas y rostros."),
      P("<b>Alternativa: L4.</b> Conviene si la 3090 no está disponible o si se necesita una tarifa bajo demanda. "
        "Es la mejor candidata para la siguiente fase: con NVDEC y el preprocesamiento en GPU (redimensionado en CUDA), "
        "la CPU deja de ser el límite y la L4 todavía tiene libre la mitad de la GPU."),
      P("<b>Siguientes pasos:</b> (1) preprocesamiento en GPU; (2) validar FP16 con los conteos por intersección; "
        "(3) varios videos por proceso, para pagar la carga de TensorRT una sola vez; (4) repetir la comparación con "
        "el video de 30 minutos en las dos máquinas.")]

def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.HexColor(INK2))
    c.drawString(2 * cm, 1.2 * cm, "afora_vc · Informe de optimización GPU")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Página {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Optimización GPU afora_vc: RTX 3090 vs L4",
                  author="afora_vc").build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
