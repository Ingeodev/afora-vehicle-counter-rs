#!/usr/bin/env bash
# Instancia de pruebas en Vast.ai: up | down | destroy | ssh | status
# Estado local en <afora_vc>/.vast/instance (id de la instancia).
set -euo pipefail

VAST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VAST_DIR/../.." && pwd)"
# shellcheck source=vast.env
source "$VAST_DIR/vast.env"
STATE="$ROOT/.vast/instance"

die() { echo "error: $*" >&2; exit 1; }
instance_id() { [[ -f "$STATE" ]] && cat "$STATE" || true; }
field() { vastai show instance "$1" --raw | python3 -c "import json,sys; print(json.load(sys.stdin).get('$2') or '')"; }

# Imprime "host port" para SSH.
ssh_target() {
  local url; url="$(vastai ssh-url "$1")"        # ssh://root@HOST:PORT
  url="${url#ssh://root@}"
  echo "${url%:*} ${url##*:}"
}

ssh_opts() {
  echo "-i $VAST_SSH_KEY -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$ROOT/.vast/known_hosts -o ConnectTimeout=10 -o ServerAliveInterval=30"
}

# Ejecuta un comando en la instancia (o una sesión si no hay argumentos).
remote() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || die "no hay instancia; corre: vast.sh up"
  read -r host port < <(ssh_target "$id")
  # shellcheck disable=SC2046
  ssh $(ssh_opts) -p "$port" "root@$host" "$@"
}

create() {
  local offer bid args
  offer="$(vastai search offers "$VAST_QUERY ${VAST_EXCLUDE:-}" --type="$VAST_TYPE" -o dph --raw | python3 -c "
import json,sys
d=json.load(sys.stdin)
if not d: sys.exit('sin ofertas para el filtro')
o=d[0]; print(o['id'], o.get('min_bid') or 0, round(o['dph_total'],3), o['gpu_name'].replace(' ','_'), o['cpu_cores_effective'], str(o.get('geolocation')).replace(' ',''))")"
  read -r oid minbid dph gpu cores geo <<<"$offer"
  echo "oferta $oid: $gpu, ${cores} vCPU, $geo, \$$dph/h ($VAST_TYPE)"
  args=(--image "$VAST_IMAGE" --disk "$VAST_DISK" --ssh --direct --env "$VAST_DOCKER_ENV" --raw)
  if [[ "$VAST_TYPE" == bid ]]; then
    bid="$(python3 -c "print(round($minbid*$VAST_BID_FACTOR, 4))")"
    args+=(--bid_price "$bid"); echo "puja: \$$bid/h"
  fi
  local out; out="$(vastai create instance "$oid" "${args[@]}")"
  local id; id="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['new_contract'])" "$out")" \
    || die "no se pudo crear la instancia: $out"
  mkdir -p "$ROOT/.vast"; echo "$id" > "$STATE"
  echo "instancia $id creada"
}

wait_ready() {
  local id="$1" status
  echo -n "esperando a la instancia $id"
  for _ in $(seq 1 120); do
    status="$(field "$id" actual_status)"
    if [[ "$status" == running ]] && remote true </dev/null 2>/dev/null; then echo " lista"; return 0; fi
    # Un start enviado mientras la instancia aún se detenía se ignora: se reintenta.
    [[ "$(field "$id" intended_status)" == running ]] || vastai start instance "$id" >/dev/null || true
    echo -n "."; sleep 10
  done
  echo; die "la instancia no quedó lista en 20 min (estado: $status)"
}

cmd_up() {
  local id; id="$(instance_id)"
  if [[ -z "$id" ]]; then create; id="$(instance_id)"
  elif [[ "$(field "$id" actual_status)" != running ]]; then
    echo "encendiendo la instancia $id"; vastai start instance "$id" >/dev/null
  fi
  wait_ready "$id"
}

cmd_down() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || { echo "no hay instancia"; return; }
  vastai stop instance "$id" >/dev/null; echo "instancia $id detenida (solo se paga el disco)"
}

cmd_destroy() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || { echo "no hay instancia"; return; }
  vastai destroy instance "$id" -y >/dev/null; rm -f "$STATE" "$ROOT/.vast/known_hosts"
  echo "instancia $id destruida"
}

cmd_status() {
  local id; id="$(instance_id)"; [[ -n "$id" ]] || { echo "no hay instancia"; return; }
  vastai show instance "$id" --raw | python3 -c "
import json,sys; d=json.load(sys.stdin)
print(f\"{d['id']}: {d.get('actual_status')} | {d.get('gpu_name')} | {d.get('cpu_cores_effective')} vCPU | \${d.get('dph_total',0):.3f}/h | {d.get('geolocation')}\")"
}

# Permite `source vast.sh` desde run.sh sin ejecutar nada.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  case "${1:-}" in
    up) cmd_up ;;
    down) cmd_down ;;
    destroy) cmd_destroy ;;
    ssh) shift; remote "$@" ;;
    status) cmd_status ;;
    *) echo "uso: vast.sh up|down|destroy|ssh [comando]|status"; exit 1 ;;
  esac
fi
