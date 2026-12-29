#!/usr/bin/env bash
# Barridos de parámetros en Vast.ai (plan en docs/informes/plan_superficie.md).
#
#   sweep.sh start MATRIZ VIDEO [REPETICIONES]   enciende, sube, compila y lanza en segundo plano
#   sweep.sh status MATRIZ                       filas hechas / total
#   sweep.sh pull MATRIZ                         descarga a bench/vast/barridos/<matriz>/
#
# La matriz tiene una fila por combinación: "id|config|videos_en_paralelo|--set a=b ...".
# El barrido sigue en la instancia aunque se corte el SSH, y si la instancia se reinicia
# basta con volver a correr start: retoma donde quedó. No apaga la instancia: vast.sh down.
set -euo pipefail
VAST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=vast.sh
source "$VAST_DIR/vast.sh"

CMD="${1:-}" MATRIX="${2:-}"
[[ -f "$MATRIX" ]] || die "uso: sweep.sh start|status|pull MATRIZ [VIDEO] [REPETICIONES]"
NAME="$(basename "$MATRIX" .txt)"
RDIR="$VAST_REMOTE/results/barridos/$NAME"

case "$CMD" in
  start)
    VIDEO="${3:-}" REPS="${4:-3}"
    [[ -f "$VIDEO" ]] || die "falta el video"
    cmd_up
    read -r HOST PORT < <(ssh_target "$(instance_id)")
    RSH="ssh $(ssh_opts) -p $PORT"; DEST="root@$HOST:$VAST_REMOTE"
    remote 'bash -s' < "$VAST_DIR/setup.sh"
    rsync -az --partial --delete -e "$RSH" --exclude /target --exclude /bench/output --exclude /bench/vast \
      --exclude /assets/videos --exclude /assets/models --exclude /.vast "$ROOT/" "$DEST/afora_vc/"
    rsync -az --partial --delete -e "$RSH" --exclude /target "$ROOT/../aftrk/" "$DEST/aftrk/"
    # Todos los modelos de la matriz: las rutas que aparecen en ella o en sus configs.
    mapfile -t MODELS < <(cd "$ROOT" && { cut -d'|' -f2 "$MATRIX" | grep -v '^#' | sort -u | xargs -r grep -hoE 'assets/models/[^ ]+\.onnx'
      grep -hoE 'assets/models/[^ ]+\.onnx' "$MATRIX"; } | sort -u)
    (cd "$ROOT" && rsync -az --partial --relative -e "$RSH" "${MODELS[@]/#/./}" "$DEST/afora_vc/")
    remote mkdir -p "$VAST_REMOTE/videos" "$RDIR"
    rsync -az --partial --copy-links -e "$RSH" "$VIDEO" "$DEST/videos/"
    rsync -az -e "$RSH" "$MATRIX" "$DEST/results/barridos/$NAME/matriz.txt"
    remote "source ~/.cargo/env && cd $VAST_REMOTE/afora_vc && cargo build --release -p afora-cli --no-default-features \
      --features cuda,aftrk,profiling,ppyoloe 2>&1 | tail -1"
    remote "nohup setsid bash $VAST_REMOTE/afora_vc/scripts/vast/sweep_remote.sh $RDIR/matriz.txt \
      $VAST_REMOTE/videos/$(basename "$VIDEO") $RDIR $REPS > $RDIR/sweep.out 2>&1 < /dev/null & echo lanzado"
    ;;
  status)
    TOTAL=$(grep -cvE '^(#|$)' "$MATRIX")
    remote "tail -n +2 $RDIR/resultados.csv | cut -d, -f1 | sort -u | wc -l; tail -2 $RDIR/resultados.csv; \
      cat $RDIR/estado.txt 2>/dev/null; grep -c ',0$' $RDIR/resultados.csv || true" | sed "1s|$| de $TOTAL filas|"
    ;;
  pull)
    LOCAL="$ROOT/bench/vast/barridos/$NAME"; mkdir -p "$LOCAL"
    read -r HOST PORT < <(ssh_target "$(instance_id)")
    rsync -az -e "ssh $(ssh_opts) -p $PORT" "root@$HOST:$RDIR/" "$LOCAL/"
    echo "resultados en $LOCAL"
    ;;
  *) die "uso: sweep.sh start|status|pull MATRIZ [VIDEO] [REPETICIONES]" ;;
esac
