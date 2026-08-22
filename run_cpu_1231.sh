#!/usr/bin/env bash
# Cheap-first area-102 step: enumerate 25x1x1 simple-phase nets that fold
# onto 12x3x1 (paper: 81). One start state per invocation so the D=6
# prefix buffer stays bounded.
set -euo pipefail
export OMP_NUM_THREADS="$(nproc)"
cd /mnt/c/Users/guill/cuboid-nets
pkill -f './sp_search ' 2>/dev/null || true
sleep 1
make cpu
mkdir -p runs
OUT=runs/cpu_25_1231.out
: > "$OUT"
echo "=== N=25 12x3x1 all 102 starts, task-split ==="
for i in $(seq 0 101); do
  echo "=== start $i/102 ==="
  ./sp_search tables_12_3_1.txt 25 9 6 "$i" $((i+1)) >> "$OUT"
done
echo "=== dedupe (expect 81) ==="
python3 sp_dedupe.py "$OUT"
echo "=== fold-check 9x3x2 and 7x3x3 ==="
python3 check_3way.py "$OUT" 9 3 2
python3 check_3way.py "$OUT" 7 3 3
