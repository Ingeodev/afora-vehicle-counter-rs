#!/usr/bin/env bash
# Corre en la instancia una matriz de combinaciones (ver sweep.sh). Se puede retomar: salta
# las (fila, repetición) que ya están en resultados.csv. Pensado para correr con nohup.
#
# uso: sweep_remote.sh MATRIZ VIDEO SALIDA REPETICIONES
# MATRIZ: una fila por combinación, "id|config|videos_en_paralelo|--set a=b --set c=d".
# En los --set, PERFIL se cambia por la carpeta del proceso: con
# "--set profiling.enabled=true --set profiling.output_dir=PERFIL" se guarda el perfil de la
# repetición 1 en SALIDA/perfil/<id>/.
set -uo pipefail
MATRIX="$1" VIDEO="$2" OUT="$3" REPS="$4"
source ~/.cargo/env 2>/dev/null || true
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH=$PWD/target/release:${LD_LIBRARY_PATH:-}
BIN=target/release/afora-cli
BASE="--set pipeline.mode=staged --set output.video.enabled=false --set output.partial.every_video_s=60 \
--set profiling.enabled=false --set input.nvdec=false --set detection.batch_size=8"
mkdir -p "$OUT/aftrk" "$OUT/logs"
R="$OUT/resultados.csv"
[[ -f $R ]] || echo "id,rep,videos,muro_ms,proceso_s,cpu_usuario_s,cpu_sistema_s,rss_max_kb,inicio,fin,ok" > "$R"
nvidia-smi dmon -s u -o T >> "$OUT/gpu_dmon.txt" 2>&1 & DMON=$!
trap 'kill $DMON 2>/dev/null || true' EXIT

while IFS='|' read -r ID CFG N SETS; do
  [[ -z "$ID" || "$ID" == \#* ]] && continue
  for REP in $(seq 1 "$REPS"); do
    grep -q "^$ID,$REP," "$R" && continue
    W="$OUT/tmp/$ID"; rm -rf "$W"; mkdir -p "$W"
    INI=$(date +%H:%M:%S); T0=$(date +%s%N); OK=1; PIDS=()
    for P in $(seq 1 "$N"); do
      # shellcheck disable=SC2086
      /usr/bin/time -f "%U %S %M" -o "$W/p$P.time" timeout 900 $BIN run --config "$CFG" --input "$VIDEO" \
        --output "$W/p$P" $BASE ${SETS//PERFIL/$W/perfil$P} > "$W/p$P.log" 2>&1 &
      PIDS+=($!)
    done
    for PID in "${PIDS[@]}"; do wait "$PID" || OK=0; done
    MURO=$(( ($(date +%s%N) - T0) / 1000000 ))
    # "OK    video (2701 frames, 17.7 s)": tiempo de proceso sin la carga del modelo.
    PROC=$(grep -hoE 'frames, [0-9.]+ s\)' "$W"/p*.log | grep -oE '[0-9.]+ s' | tr -d ' s' | sort -g | tail -1)
    read -r CU CS RSS < <(tail -qn1 "$W"/p*.time | awk '{u+=$1; s+=$2; if ($3>m) m=$3} END {print u, s, m}')
    echo "$ID,$REP,$N,$MURO,${PROC:-},$CU,$CS,$RSS,$INI,$(date +%H:%M:%S),$OK" >> "$R"
    [[ $REP == 1 ]] && { cp "$W"/p1/*.aftrk "$OUT/aftrk/$ID.aftrk" 2>/dev/null; cp "$W/p1.log" "$OUT/logs/$ID.log"
      [[ -d $W/perfil1 ]] && { mkdir -p "$OUT/perfil"; cp -r "$W/perfil1" "$OUT/perfil/$ID"; }; }
    [[ $OK == 1 ]] || cp "$W/p1.log" "$OUT/logs/$ID.rep$REP.fallo.log"
    rm -rf "$W"
  done
done < "$MATRIX"
echo "barrido terminado" >> "$OUT/estado.txt"
