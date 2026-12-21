#!/usr/bin/env bash
set -u
SIM="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$HOME/paperb-runs/rev4}"
W="${WORKERS:-62}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$SIM" || exit 1
until [ -f "$OUT/B.done" ]; do sleep 30; done

arm() {
  local label=$1; shift
  echo "$(date '+%F %T') START $label: $*" >> "$OUT/grid.log"
  python3 -B scripts/run_paperb_rev4.py --out "$OUT/$label" --workers "$W" "$@" \
      > "$OUT/$label.log" 2>&1
  echo "$(date '+%F %T') END   $label exit=$?" >> "$OUT/grid.log"
}
arm a13_study2_driftdelay   --study study2   --search aware --drift-delay 0.25 --arms '^s2\|drift_symmetric\|'
arm a13_fastwide_driftdelay --study fastwide --search aware --drift-delay 0.25 --arms '^s2\|drift_symmetric\|'
touch "$OUT/C.done"
