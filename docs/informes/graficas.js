// Gráficas interactivas del informe (Plotly). Leen window.DATOS, que escriben los
// datos/*.js generados por scripts/analisis/barrido.py. No se edita a mano al llegar datos nuevos.
const COLOR = { tiempo: "#257de0", degradacion: "#f47230", texto: "#191919", texto2: "#666666", grid: "#e6e6e6" };
const BASE_LAYOUT = {
  font: { family: "system-ui, sans-serif", size: 12, color: COLOR.texto },
  margin: { l: 60, r: 20, t: 36, b: 48 },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false,
  xaxis: { gridcolor: COLOR.grid, zeroline: false }, yaxis: { gridcolor: COLOR.grid, zeroline: false, rangemode: "tozero" },
};
const CONFIG = { displaylogo: false, responsive: true };

// Variables del cribado: valor -> id de fila. La base aparece en cada variable con su valor.
const VARIABLES = [
  { nombre: "Videos en paralelo", puntos: [[1, "n1"], [2, "base"], [3, "n3"], [4, "n4"]] },
  { nombre: "Tamaño de entrada (px)", puntos: [[384, "s384"], [448, "s448"], [512, "s512"], [576, "s576"], [640, "base"], [704, "s704"], [768, "s768"]] },
  { nombre: "Salto de frames (1 de cada k)", puntos: [[1, "base"], [2, "k2"], [3, "k3"], [4, "k4"], [5, "k5"], [6, "k6"], [8, "k8"]] },
  { nombre: "Filtro de redimensionado", puntos: [["nearest", "f_nearest"], ["linear", "f_linear"], ["cubic", "base"], ["bilinear (área)", "f_bilinear"]] },
  { nombre: "Tamaño de batch", puntos: [[4, "b4"], [8, "base"], [16, "b16"]] },
  { nombre: "Hilos de ONNX Runtime", puntos: [[1, "t1"], [4, "base"], [8, "t8"]] },
  { nombre: "Capacidad de canales", puntos: [[8, "c8"], [32, "base"], [128, "c128"]] },
  { nombre: "Precisión de inferencia", puntos: [["CUDA f32", "base"], ["TensorRT FP16", "trt"]] },
];

function lineaConMinimo(div, titulo, x, y, err, color, unidad, ejeY) {
  const validos = y.map((v, i) => [v, i]).filter(([v]) => v != null);
  const [vmin, imin] = validos.reduce((a, b) => (b[0] < a[0] ? b : a));
  // Sin variación (p. ej. degradación 0 en todos los puntos) el mínimo no dice nada.
  const plano = validos.every(([v]) => v === vmin);
  const traces = [{
    x, y, type: "scatter", mode: "lines+markers", line: { color, width: 2 }, marker: { size: 8, color },
    error_y: err ? { type: "data", symmetric: false, array: err[1], arrayminus: err[0], color: COLOR.texto2, thickness: 1 } : undefined,
    hovertemplate: `%{x}: %{y} ${unidad}<extra></extra>`,
  }, {
    x: [x[imin]], y: [vmin], type: "scatter", mode: "markers",
    marker: { symbol: "star", size: 16, color: COLOR.texto, line: { color: "#fff", width: 1.5 } },
    hovertemplate: `mínimo: %{x}, %{y} ${unidad}<extra></extra>`,
  }];
  const layout = structuredClone(BASE_LAYOUT);
  layout.title = { text: titulo, font: { size: 13 }, x: 0 };
  layout.yaxis.title = { text: ejeY };
  if (typeof x[0] === "string") layout.xaxis.type = "category"; else layout.xaxis.tickvals = x;
  if (plano) { traces.pop(); Plotly.newPlot(div, traces, layout, CONFIG); return; }
  layout.annotations = [{ x: x[imin], y: vmin, text: `mín. ${vmin} ${unidad}`, showarrow: true, arrowhead: 0, ay: -28, font: { size: 11 } }];
  Plotly.newPlot(div, traces, layout, CONFIG);
}

// Dos gráficas por variable (tiempo y degradación) y la tabla de efecto de cada una.
// Una variable se queda si mueve el tiempo más del 8 % (el doble del ruido entre corridas).
function cribado(contenedor, tabla, carpeta) {
  const datos = window.DATOS?.[carpeta];
  if (!datos) { document.getElementById(contenedor).textContent = `Faltan los datos de ${carpeta}.`; return; }
  const filas = datos.filas;
  // Referencia de tiempo: mediana de las filas que solo cambian una variable sin efecto (base
  // incluida). La base sola fue la primera corrida del host y salió más lenta y ruidosa.
  const equivalentes = ["base", "b4", "b16", "t1", "t8", "c8", "c128"].map(id => filas[id]?.s_por_hora).filter(v => v).sort((a, b) => a - b);
  const base = equivalentes[Math.floor(equivalentes.length / 2)];
  // El punto base de cada variable usa esa referencia, con el rango de las filas equivalentes.
  const fila = id => id === "base"
    ? { ...filas.base, s_por_hora: base, s_por_hora_min: equivalentes[0], s_por_hora_max: equivalentes[equivalentes.length - 1] }
    : filas[id];
  const cuerpo = document.getElementById(tabla);
  VARIABLES.forEach((v, i) => {
    const pts = v.puntos.filter(([, id]) => filas[id] && !filas[id].fallo);
    const x = pts.map(([val]) => val), f = pts.map(([, id]) => fila(id));
    const par = document.createElement("div");
    par.className = "par";
    par.innerHTML = `<div id="cr_t${i}"></div><div id="cr_d${i}"></div>`;
    document.getElementById(contenedor).appendChild(par);
    lineaConMinimo(`cr_t${i}`, `${v.nombre}: tiempo`, x, f.map(r => r.s_por_hora),
      [f.map(r => r.s_por_hora - r.s_por_hora_min), f.map(r => r.s_por_hora_max - r.s_por_hora)],
      COLOR.tiempo, "s", "s de máquina por hora de video");
    lineaConMinimo(`cr_d${i}`, `${v.nombre}: degradación`, x, f.map(r => r.degradacion_pct ?? null), null,
      COLOR.degradacion, "%", "degradación (%)");
    const ts = f.map(r => r.s_por_hora), ds = f.map(r => r.degradacion_pct ?? 0);
    const efecto = 100 * (Math.max(...ts) - Math.min(...ts)) / base;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${v.nombre}</td><td class="n">${efecto.toFixed(1)} %</td><td class="n">${Math.max(...ds).toFixed(1)} %</td>
      <td>${efecto > 8 ? "<b>se queda</b>" : "sale: se fija en el valor que menos degrada"}</td>`;
    cuerpo.appendChild(tr);
  });
}

// ---------- Fase 3: superficies, líneas y Pareto (datos de superficie_modelo.js) ----------
// Escalas secuenciales de un solo tono, de claro a oscuro: azul para tiempo, naranja para degradación.
const ESCALA = {
  tiempo: [[0, "#dbe9fb"], [0.5, "#5b9de8"], [1, "#0d3f7a"]],
  degradacion: [[0, "#fde3d6"], [0.5, "#f47230"], [1, "#7a2c08"]],
};
const ETIQUETA = { n: "videos en paralelo", s: "tamaño de entrada (px)", k: "salto de frames (1 de cada k)" };
const EJE_3D = { n: "videos", s: "tamaño (px)", k: "salto k" };

function puntoDe(M, n, s, k) { return M.puntos.find(p => p.n === n && p.s === s && p.k === k); }
function valores(M, eje) { return [...new Set(M.puntos.map(p => p[eje]))].sort((a, b) => a - b); }
function parsear(id) { const [, n, s, k] = id.match(/n(\d+)_s(\d+)_k(\d+)/).map(Number); return { n, s, k }; }

// Superficie de `campo` sobre el par (ex, ey) con la tercera variable fija en `fijo`.
function superficie(div, M, ex, ey, fijo, campo, titulo, unidad) {
  const xs = valores(M, ex), ys = valores(M, ey);
  const z = ys.map(vy => xs.map(vx => puntoDe(M, ...["n", "s", "k"].map(e => e === ex ? vx : e === ey ? vy : fijo[e]))?.[campo] ?? null));
  let min = { v: Infinity };
  ys.forEach((vy, j) => xs.forEach((vx, i) => { if (z[j][i] != null && z[j][i] < min.v) min = { v: z[j][i], x: vx, y: vy }; }));
  const escala = campo === "s_por_hora" ? ESCALA.tiempo : ESCALA.degradacion;
  const traces = [{
    type: "surface", x: xs, y: ys, z, colorscale: escala, opacity: 0.95,
    colorbar: { title: { text: unidad, side: "right" }, thickness: 14, len: 0.75 },
    contours: { z: { show: true, usecolormap: true, project: { z: true } } },
    hovertemplate: `${ETIQUETA[ex]}: %{x}<br>${ETIQUETA[ey]}: %{y}<br>%{z} ${unidad}<extra></extra>`,
  }, {
    type: "scatter3d", mode: "markers+text", x: [min.x], y: [min.y], z: [min.v],
    marker: { size: 7, color: "#191919", symbol: "diamond", line: { color: "#fff", width: 2 } },
    text: [`mín. ${min.v} ${unidad}`], textposition: "top center", textfont: { size: 12, color: "#191919" },
    hovertemplate: `mínimo: %{x}, %{y} → %{z} ${unidad}<extra></extra>`,
  }];
  Plotly.newPlot(div, traces, {
    title: { text: titulo, font: { size: 13 }, x: 0 }, margin: { l: 0, r: 0, t: 36, b: 0 },
    font: BASE_LAYOUT.font, paper_bgcolor: "#fff", showlegend: false,
    scene: { xaxis: { title: { text: EJE_3D[ex] }, tickvals: xs }, yaxis: { title: { text: EJE_3D[ey] }, tickvals: ys },
             zaxis: { title: { text: unidad } }, camera: { eye: { x: 1.6, y: -1.6, z: 1.0 } } },
  }, CONFIG);
}

// Todas las gráficas de la fase 3 para la tolerancia elegida.
function fase3(tol) {
  const M = window.DATOS?.superficie_modelo;
  if (!M) { document.getElementById("f3_aviso").textContent = "Faltan los datos de la fase 3."; return; }
  const id = M.optimos[tol] ?? M.minimo_sin_restriccion, o = parsear(id), p = puntoDe(M, o.n, o.s, o.k);
  document.getElementById("f3_optimo").innerHTML =
    `Óptimo con degradación ≤ ${tol} %: <b>${o.n} videos en paralelo, entrada de ${o.s} px, ${o.k === 1 ? "todos los frames" : `1 de cada ${o.k} frames`}</b>: ` +
    `${p.s_por_hora} s de máquina por hora de video (${(3600 / p.s_por_hora).toFixed(1)}x) y ${p.degradacion_pct} % de degradación.`;
  superficie("f3_sk", M, "s", "k", o, "s_por_hora", `Tiempo según tamaño y salto (${o.n} videos)`, "s/h");
  superficie("f3_nk", M, "n", "k", o, "s_por_hora", `Tiempo según videos y salto (${o.s} px)`, "s/h");
  superficie("f3_ns", M, "n", "s", o, "s_por_hora", `Tiempo según videos y tamaño (k=${o.k})`, "s/h");
  superficie("f3_deg", M, "s", "k", o, "degradacion_pct", "Degradación según tamaño y salto (no depende de los videos en paralelo)", "%");
  ["n", "s", "k"].forEach(e => {
    const xs = valores(M, e), filas = xs.map(v => puntoDe(M, ...["n", "s", "k"].map(f => f === e ? v : o[f])));
    lineaConMinimo(`f3_lt_${e}`, `Tiempo según ${ETIQUETA[e]}`, xs, filas.map(r => r?.s_por_hora ?? null), null,
      COLOR.tiempo, "s", "s de máquina por hora");
    lineaConMinimo(`f3_ld_${e}`, `Degradación según ${ETIQUETA[e]}`, xs, filas.map(r => r?.degradacion_pct ?? null), null,
      COLOR.degradacion, "%", "degradación (%)");
  });
  pareto(M, tol);
}

function pareto(M, tol) {
  const frente = M.pareto.map(id => M.puntos.find(p => p.id === id));
  const texto = p => `${p.n} videos, ${p.s} px, k=${p.k}`;
  const traces = [{
    x: M.puntos.map(p => p.degradacion_pct), y: M.puntos.map(p => p.s_por_hora), type: "scatter", mode: "markers",
    marker: { size: 8, color: "#b7c9df" }, text: M.puntos.map(texto),
    hovertemplate: "%{text}<br>%{y} s/h, %{x} %<extra>combinación</extra>",
  }, {
    x: frente.map(p => p.degradacion_pct), y: frente.map(p => p.s_por_hora), type: "scatter", mode: "lines+markers",
    line: { color: COLOR.tiempo, width: 2, shape: "hv" }, marker: { size: 9, color: COLOR.tiempo }, text: frente.map(texto),
    hovertemplate: "%{text}<br>%{y} s/h, %{x} %<extra>frontera de Pareto</extra>",
  }];
  const elegido = M.puntos.find(p => p.id === M.optimos[tol]);
  if (elegido) traces.push({
    x: [elegido.degradacion_pct], y: [elegido.s_por_hora], type: "scatter", mode: "markers+text",
    marker: { symbol: "star", size: 18, color: "#191919", line: { color: "#fff", width: 1.5 } },
    text: [`óptimo ≤ ${tol} %`], textposition: "top right", hoverinfo: "skip",
  });
  const layout = structuredClone(BASE_LAYOUT);
  layout.title = { text: "Tiempo frente a degradación: cada punto es una combinación", font: { size: 13 }, x: 0 };
  layout.xaxis.title = { text: "degradación (%)" }; layout.yaxis.title = { text: "s de máquina por hora de video" };
  layout.yaxis.rangemode = "normal";
  layout.shapes = [{ type: "line", x0: tol, x1: tol, yref: "paper", y0: 0, y1: 1, line: { color: COLOR.texto2, dash: "dot", width: 1 } }];
  layout.showlegend = true; layout.legend = { orientation: "h", y: -0.2 };
  traces[0].name = "combinaciones"; traces[1].name = "frontera de Pareto"; if (traces[2]) traces[2].name = "óptimo";
  Plotly.newPlot("f3_pareto", traces, layout, CONFIG);
}

// ---- Secciones 13 a 15: preprocesado en GPU, hilos del decodificador y mapa de máquinas ----
const PREPRO = { cpu: { nombre: "preprocesado en CPU", color: "#8a8a8a" }, gpu: { nombre: "preprocesado en GPU", color: COLOR.tiempo } };

// Barras horizontales de s por hora de video (mediana, con mínimo y máximo) de filas de uno o
// más barridos. filas: [[carpeta, id, etiqueta, "cpu"|"gpu"], ...]. Escribe la tabla en `tabla`.
function barrasBarrido(div, tabla, filas, titulo) {
  const datos = filas.map(([c, id, et, p]) => ({ et, p, r: window.DATOS?.[c]?.filas?.[id] })).filter(d => d.r && !d.r.fallo);
  if (!datos.length) return;
  const traces = Object.entries(PREPRO).map(([p, { nombre, color }]) => {
    const d = datos.filter(x => x.p === p);
    return {
      type: "bar", orientation: "h", name: nombre, y: d.map(x => x.et), x: d.map(x => x.r.s_por_hora),
      marker: { color }, text: d.map(x => `${x.r.s_por_hora} s · ${x.r.velocidad}x`), textposition: "outside", cliponaxis: false,
      error_x: { type: "data", symmetric: false, array: d.map(x => x.r.s_por_hora_max - x.r.s_por_hora),
        arrayminus: d.map(x => x.r.s_por_hora - x.r.s_por_hora_min), color: COLOR.texto2, thickness: 1 },
      hovertemplate: "%{y}: %{x} s por hora de video<extra></extra>",
    };
  });
  const layout = structuredClone(BASE_LAYOUT);
  layout.title = { text: titulo, font: { size: 13 }, x: 0 };
  layout.showlegend = true; layout.legend = { orientation: "h", y: 1.0, yanchor: "bottom", x: 0 };
  layout.margin.t = 70; layout.margin.l = 230; layout.margin.r = 90; layout.bargap = 0.35;
  layout.xaxis.title = { text: "segundos de máquina por hora de video (menos es mejor)" };
  layout.yaxis = { autorange: "reversed", categoryorder: "array", categoryarray: datos.map(d => d.et) };
  document.getElementById(div).style.height = `${110 + 34 * datos.length}px`;
  Plotly.newPlot(div, traces, layout, CONFIG);
  const f = v => v == null ? "—" : v;
  for (const d of datos) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${d.et}</td><td>${PREPRO[d.p].nombre}</td><td class="n">${d.r.s_por_hora}</td><td class="n">${d.r.velocidad}x</td>
      <td class="n">${(72 * d.r.s_por_hora / 3600).toFixed(1)} h</td><td class="n">${f(d.r.cpu_s_por_hora)}</td><td class="n">${f(d.r.gpu_pct)} %</td>
      <td class="n">${d.r.vehiculos}</td><td class="n">${d.r.degradacion_pct} %</td>`;
    document.getElementById(tabla).appendChild(tr);
  }
}

// Mapa de máquinas: horas y costo de 72 h de video por perfil medido, y su tabla.
function mapaMaquinas(div, tabla) {
  const M = window.DATOS?.maquinas ?? [];
  const pt = m => ({ ...m, horas: 72 * m.s_por_hora / 3600, costo: 72 * m.s_por_hora / 3600 * m.precio });
  const P = M.map(pt);
  const traces = Object.entries(PREPRO).map(([p, { nombre, color }]) => {
    const d = P.filter(m => m.preproceso === p);
    return {
      type: "scatter", mode: "markers+text", name: nombre, x: d.map(m => m.horas), y: d.map(m => m.costo),
      text: d.map(m => m.etiqueta), textposition: d.map(m => m.posicion ?? "top center"), textfont: { size: 11, color: COLOR.texto2 },
      marker: { size: 12, color, line: { color: "#fff", width: 2 }, symbol: d.map(m => m.nvdec ? "diamond" : "circle") },
      customdata: d.map(m => [m.perfil, m.degradacion_pct == null ? "sin medir" : m.degradacion_pct + " %", m.maquina]),
      hovertemplate: "%{customdata[2]}<br>%{customdata[0]}<br>%{x:.1f} h · $%{y:.2f} · degradación %{customdata[1]}<extra></extra>",
    };
  });
  const layout = structuredClone(BASE_LAYOUT);
  layout.title = { text: "72 h de video: tiempo y costo por máquina y perfil (abajo a la izquierda es mejor)", font: { size: 13 }, x: 0 };
  layout.showlegend = true; layout.legend = { orientation: "h", y: 1.0, yanchor: "bottom", x: 0 };
  layout.margin.t = 70;
  layout.xaxis.title = { text: "horas de máquina" }; layout.xaxis.rangemode = "tozero";
  layout.yaxis.title = { text: "costo en Vast.ai (US$)" };
  Plotly.newPlot(div, traces, layout, CONFIG);
  for (const m of P) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${m.maquina}${m.host ? ` <span class="note">(host ${m.host})</span>` : ""}</td><td>${m.cpu}, ${m.vcpu} vCPU</td>
      <td>${m.nvdec ? "sí" : "no"}</td><td>${m.perfil}</td><td class="n">${m.s_por_hora}</td><td class="n">${(3600 / m.s_por_hora).toFixed(1)}x</td>
      <td class="n">${m.horas.toFixed(1)} h</td><td class="n">$${m.precio.toFixed(3)}</td><td class="n">$${m.costo.toFixed(2)}</td>
      <td class="n">${m.degradacion_pct == null ? "—" : m.degradacion_pct + " %"}</td><td class="n">${m.seccion}</td>`;
    document.getElementById(tabla).appendChild(tr);
  }
}

// ---- Sección 16: prueba de punta a punta con R2 (línea de tiempo) ----
const ETAPA_COLOR = {
  "subida local → R2": "#257de0", "descarga R2 → instancia": "#00b894", "procesamiento": "#f47230", "aftrk → R2": "#8e44ad",
  "espera de la instancia": "#d0d0d0", "espera del binario": "#d0d0d0",
  "crear y arrancar": "#5c5c5c", "preparar entorno": "#7a7a7a", "subir código": "#999999", "compilar": "#5c5c5c",
  "motor TensorRT": "#7a7a7a", "verificar y destruir": "#999999", "atasco del orquestador": "#e3a3a3",
  "cola de descarga": "#d0d0d0", "crear y bajar la imagen": "#5c5c5c", "autoprueba": "#999999", "motor TensorRT desde R2": "#7a7a7a",
};

// Línea de tiempo: un carril por video y uno para la instancia; cada tramo es una barra
// que empieza en su segundo de inicio. Las etapas de la instancia llevan su nombre dentro.
function lineaDeTiempo(div, tabla, clave = "e2e") {
  const E = window.DATOS?.[clave];
  if (!E) return;
  const carriles = ["instancia", ...[...new Set(E.tramos.map(t => t.carril))].filter(c => c !== "instancia")];
  const etapas = [...new Set(E.tramos.map(t => t.etapa))];
  const traces = etapas.map(etapa => {
    const T = E.tramos.filter(t => t.etapa === etapa);
    const inst = T[0].carril === "instancia";
    return {
      type: "bar", orientation: "h", name: etapa, showlegend: !inst,
      y: T.map(t => t.carril), base: T.map(t => t.inicio_s), x: T.map(t => t.fin_s - t.inicio_s),
      // La cola de descarga es una espera como la gris, pero con rayas para distinguir su causa.
      marker: { color: ETAPA_COLOR[etapa] ?? "#8a8a8a", line: { color: "#fff", width: 1 },
                pattern: etapa === "cola de descarga" ? { shape: "/", fgcolor: "#8a8a8a", size: 6 } : undefined },
      text: inst ? T.map(() => etapa) : undefined, textposition: "inside", insidetextanchor: "middle",
      textfont: { color: "#fff", size: 10 },
      hovertemplate: `${etapa}<br>%{base:.0f} s → %{customdata:.0f} s (%{x:.0f} s)<extra>%{y}</extra>`,
      customdata: T.map(t => t.fin_s),
    };
  });
  const layout = structuredClone(BASE_LAYOUT);
  layout.title = { text: `Prueba de punta a punta "${E.carpeta}": ${E.resumen.videos} videos de 30 min`, font: { size: 13 }, x: 0 };
  layout.barmode = "overlay"; layout.bargap = 0.3;
  layout.showlegend = true; layout.legend = { orientation: "h", y: 1.0, yanchor: "bottom", x: 0 };
  layout.margin.t = 95; layout.margin.l = 130;  // la leyenda ocupa dos filas en pantallas angostas
  layout.xaxis.title = { text: "segundos desde el inicio de la prueba" }; layout.xaxis.rangemode = "tozero";
  layout.yaxis = { autorange: "reversed", categoryorder: "array", categoryarray: carriles };
  document.getElementById(div).style.height = `${175 + 46 * carriles.length}px`;
  Plotly.newPlot(div, traces, layout, CONFIG);
  const f = v => v == null ? "—" : `${v} s`;
  for (const [v, r] of Object.entries(E.resumen.por_video)) {
    const tr = document.createElement("tr");
    const n = v.split("_");
    tr.innerHTML = `<td>${n[0]} (${n[2].slice(0, 5).replace(".", ":")})</td><td class="n">${f(r.subida_s)}</td><td class="n">${f(r.descarga_s)}</td>
      <td class="n">${f(r.proceso_s)}</td><td class="n">${f(r.aftrk_s)}</td>`;
    document.getElementById(tabla).appendChild(tr);
  }
}
