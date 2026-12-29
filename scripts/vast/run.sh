#!/usr/bin/env bash
# Ciclo completo en Vast.ai (fase 11 de PLAN-v2.md): enciende o crea la instancia, sube código,
# modelo y video, compila con CUDA, mide una muestra con profiling, procesa el video completo
# y descarga todo a bench/vast/<fecha>_<config>/. Al terminar (o si falla) detiene la instancia,
# salvo --keep. Con varios --input, la muestra usa el primero y luego se procesan todos a la
# vez en la misma GPU (un proceso por video), para medir el rendimiento conjunto.
#
# uso: scripts/vast/run.sh --config bench/configs/ppyoloe_s_cuda.yaml --input video.mp4 [--input otro.mp4 ...] \
#        [--desc "descripción"] [--keep] [-- --set clave=valor ...]
set -euo pipefail

VAST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=vast.sh
source "$VAST_DIR/vast.sh"

CONFIG="" INPUTS=() DESC="" KEEP=0 EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --input) INPUTS+=("$2"); shift 2 ;;
    --desc) DESC="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "opción desconocida: $1" ;;
  esac
done
[[ -f "$CONFIG" ]] || die "falta --config (archivo existente)"
[[ ${#INPUTS[@]} -gt 0 ]] || die "falta --input (video existente)"
for f in "${INPUTS[@]}"; do [[ -f "$f" ]] || die "no existe el video $f"; done

CONFIG_REL="$(realpath --relative-to="$ROOT" "$CONFIG")"
FAMILY="$(sed -n 's/^[[:space:]]*family:[[:space:]]*\([a-z0-9_]*\).*/\1/p' "$CONFIG" | head -1)"
MODEL="$(sed -n 's/^[[:space:]]*model:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$CONFIG" | head -1)"
MODEL="${MODEL#./}"
[[ -n "$FAMILY" && -f "$ROOT/$MODEL" ]] || die "no encontré detection.family o el modelo ($MODEL) en $CONFIG"
CFG_NAME="$(basename "$CONFIG" .yaml)"
DESC="${DESC:-$CFG_NAME vast}"
STAMP="$(date +%Y%m%d-%H%M%S)"
R="$VAST_REMOTE/results/${STAMP}_$CFG_NAME"
LOCAL_OUT="$ROOT/bench/vast/${STAMP}_$CFG_NAME"
VIDEOS=(); for f in "${INPUTS[@]}"; do VIDEOS+=("$VAST_REMOTE/videos/$(basename "$f")"); done
VIDEO="${VIDEOS[0]}"
VIDEOS_Q="$(printf '%q ' "${VIDEOS[@]}")"
EXTRA_Q=""; [[ ${#EXTRA[@]} -gt 0 ]] && EXTRA_Q="$(printf '%q ' "${EXTRA[@]}")"

# Las conexiones a Vast se cortan a veces; rsync --partial retoma donde quedó.
retry() { local i; for i in 1 2 3 4 5; do "$@" && return 0; echo "reintento $i: $1"; sleep 10; done; return 1; }

# Pase lo que pase, no dejar la GPU encendida (salvo --keep).
finish() { [[ $KEEP == 1 ]] && echo "instancia encendida (--keep): scripts/vast/vast.sh down" || cmd_down; }
trap finish EXIT

cmd_up
read -r HOST PORT < <(ssh_target "$(instance_id)")
RSH="ssh $(ssh_opts) -p $PORT"
DEST="root@$HOST:$VAST_REMOTE"

echo "== preparación"
remote 'bash -s' < "$VAST_DIR/setup.sh"

echo "== subida de código, modelo y video"
retry rsync -az --partial --delete -e "$RSH" --exclude /target --exclude /bench/output --exclude /bench/vast \
  --exclude /assets/videos --exclude /assets/models --exclude /.vast "$ROOT/" "$DEST/afora_vc/"
retry rsync -az --partial --delete -e "$RSH" --exclude /target "$ROOT/../aftrk/" "$DEST/aftrk/"
retry rsync -az --partial --relative -e "$RSH" "$ROOT/./$MODEL" "$DEST/afora_vc/"
remote mkdir -p "$VAST_REMOTE/videos" "$R/profiling"
# --copy-links: un enlace local se sube como el video al que apunta.
retry rsync -az --partial --copy-links -e "$RSH" "${INPUTS[@]}" "$DEST/videos/"

# El histórico viaja a la instancia, recibe la fila nueva y vuelve.
HIST="$ROOT/bench/profiling/history.csv"
HASH_BEFORE="$(sha256sum "$HIST" | cut -d' ' -f1)"
retry rsync -a -e "$RSH" "$HIST" "root@$HOST:$R/profiling/history.csv"

echo "== compilación y proceso"
RUN_OK=1
remote 'bash -s' <<REMOTE || RUN_OK=0
set -euo pipefail
source ~/.cargo/env
cd $VAST_REMOTE/afora_vc
cargo build --release -p afora-cli --no-default-features --features cuda,aftrk,profiling,$FAMILY > $R/build.log 2>&1 \\
  || { tail -40 $R/build.log; echo "la compilación falló"; exit 1; }
tail -1 $R/build.log
BIN=target/release/afora-cli
# ort enlaza las librerías CUDA de ONNX Runtime junto al binario; el cargador no busca ahí solo.
export LD_LIBRARY_PATH=\$PWD/target/release:\${LD_LIBRARY_PATH:-}
{ nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvcc --version | tail -1; lscpu | grep 'Model name'; echo "vCPU: \$(nproc)"
  ffmpeg -hide_banner -hwaccels; } > $R/env.txt 2>&1
# ffmpeg cae a CPU sin fallar si NVDEC no inicia (p. ej. sin la capacidad video en el
# contenedor): el aviso "Failed setup for format cuda" es lo que lo delata.
# -nostdin: si no, ffmpeg se come el resto de este script, que llega por la entrada de bash -s.
ffmpeg -nostdin -v warning -hwaccel cuda -hwaccel_output_format cuda -i $VIDEO -t 2 -f null - > $R/nvdec.txt 2>&1 || true
cat $R/nvdec.txt >> $R/env.txt
if grep -qiE 'failed setup|no cuda-capable' $R/nvdec.txt; then echo "NVDEC: falla" >> $R/env.txt; else echo "NVDEC: ok" >> $R/env.txt; fi
grep -E 'NVDEC|^NVIDIA|RTX|L4|A5000' $R/env.txt || true
nvidia-smi dmon -s um -o T > $R/gpu_dmon.txt 2>&1 & DMON=\$!
trap 'kill \$DMON 2>/dev/null || true' EXIT
echo "-- muestra de profiling"
\$BIN run --config $CONFIG_REL --input $VIDEO --output $R/profiling_output --profile \
  --profile-desc "$DESC" --set profiling.output_dir=$R/profiling $EXTRA_Q 2>&1 \
  | tee $R/profiling.log | { grep -E '^(OK|FALL)|profiling:|[Ee]rror' || true; }
if [[ ${#VIDEOS[@]} == 1 ]]; then
echo "-- video completo"
/usr/bin/time -f "tiempo total: %e s, RSS máx: %M KB" \$BIN run --config $CONFIG_REL --input $VIDEO \
  --output $R/output --set profiling.enabled=false $EXTRA_Q 2>&1 \
  | tee $R/full.log | { grep -E '^(OK|FALL)|tiempo total|[Ee]rror' || true; }
else
echo "-- ${#VIDEOS[@]} videos en paralelo"
T0=\$(date +%s%N); PIDS=()
for V in $VIDEOS_Q; do
  NAME=\$(basename "\$V" .mp4)
  /usr/bin/time -f "tiempo \$NAME: %e s, RSS máx: %M KB" \$BIN run --config $CONFIG_REL --input "\$V" \
    --output $R/output/"\$NAME" --set profiling.enabled=false $EXTRA_Q > $R/full_"\$NAME".log 2>&1 &
  PIDS+=(\$!)
done
FAIL=0; for P in "\${PIDS[@]}"; do wait "\$P" || FAIL=1; done
echo "tiempo total en paralelo: \$(( (\$(date +%s%N) - T0) / 1000000 )) ms"
grep -hE '^(OK|FALL)|^tiempo|[Ee]rror' $R/full_*.log || true
[[ \$FAIL == 0 ]]
fi
REMOTE

echo "== descarga"
mkdir -p "$LOCAL_OUT"
retry rsync -az --partial -e "$RSH" "root@$HOST:$R/" "$LOCAL_OUT/"
if [[ $RUN_OK == 1 && "$(sha256sum "$HIST" | cut -d' ' -f1)" == "$HASH_BEFORE" && -f "$LOCAL_OUT/profiling/history.csv" ]]; then
  cp "$LOCAL_OUT/profiling/history.csv" "$HIST"; echo "histórico actualizado: $HIST"
else
  echo "AVISO: el histórico local cambió o no hubo fila nueva; revisa $LOCAL_OUT/profiling/history.csv"
fi
echo "resultados en $LOCAL_OUT"
[[ $RUN_OK == 1 ]] || die "el proceso remoto falló: revisa los .log en $LOCAL_OUT"
