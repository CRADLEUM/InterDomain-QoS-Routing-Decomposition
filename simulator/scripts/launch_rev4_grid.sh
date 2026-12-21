#!/usr/bin/env bash
set -u
SIM="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$HOME/paperb-runs/rev4}"
W="${WORKERS:-62}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$SIM" || exit 1
mkdir -p "$OUT"

python3 -B - "$SIM/runs/paperb_rev4/PLAN.md" <<'EOF' || exit 2
import os, re, sys
sys.path.insert(0, "scripts")
import run_paperb_rev4 as r
plan = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", open(sys.argv[1]).read(), re.M))
edits = os.path.join(os.path.dirname(sys.argv[1]), "SOURCE_EDITS.tsv")
if os.path.exists(edits):
    for line in open(edits).read().splitlines()[1:]:
        name, earlier, current = line.split("\t")
        assert plan[name] == earlier
        plan[name] = current
now = r.source_fingerprints()
bad = [f for f in now if plan.get(f) != now[f]] + [f for f in plan if f not in now]
if bad:
    sys.exit(f"source differs from PLAN.md and SOURCE_EDITS.tsv: {bad}")
print(f"sha256 of {len(now)} source files match PLAN.md and SOURCE_EDITS.tsv")
EOF

arm() {
  local label=$1; shift
  echo "$(date '+%F %T') START $label: $*" >> "$OUT/grid.log"
  python3 -B scripts/run_paperb_rev4.py --out "$OUT/$label" --workers "$W" "$@" \
      > "$OUT/$label.log" 2>&1
  echo "$(date '+%F %T') END   $label exit=$?" >> "$OUT/grid.log"
}

case "${1:-}" in
A)
  arm a01_study2_aware    --study study2   --search aware
  arm a02_fastwide_aware  --study fastwide --search aware
  touch "$OUT/A.done"
  ;;
B)
  until [ -f "$OUT/A.done" ]; do sleep 30; done
  arm a03_study5_aware    --study study5 --search aware --robustness-worlds 20
  arm a04_study3_aware    --study study3 --search aware
  arm a05_c1_triggers     --study c1     --search aware
  arm a06_c2_installer    --study c2     --search aware
  arm a07_c5_fresh        --study c5     --search aware
  arm a08_c6_load         --study c6load --search aware
  arm a09_c6_topologies   --study c6topo --search aware
  arm a10_study1_aware    --study study1 --search aware
  arm a10_study4_aware    --study study4 --search aware
  arm a11_study5_baseline --study study5 --search baseline --robustness-worlds 20
  arm a12_fastwide_baseline --study fastwide --search baseline
  touch "$OUT/B.done"
  ;;
*) echo "usage: $0 A|B"; exit 64 ;;
esac
