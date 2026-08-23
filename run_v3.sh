#!/usr/bin/env bash
# V3: area-46 3-way ground truth (paper: no 3-box common net).
# --holes is on: H1 already showed identical deduped sets and fewer nodes.
set -euo pipefail
cd /mnt/c/Users/guill/cuboid-nets
mkdir -p runs/v3
export OMP_NUM_THREADS="$(nproc)"
run() {
  local tag=$1; shift
  echo "=== $tag ==="
  # sols on stdout, progress on stderr (also copied to .err so a stalled UI still has a log)
  # stderr to a file only — tee into the Cursor terminal can fill the pipe and stall the watcher
  echo "progress: tail -f runs/v3/${tag}.err"
  stdbuf -oL -eL "$@" > "runs/v3/${tag}.txt" 2> "runs/v3/${tag}.err"
  python3 sp_dedupe.py "runs/v3/${tag}.txt" | tee "runs/v3/${tag}.dedupe"
}

echo "=== V3 single 11 x 7x2x1 (expect 54), holes ON ==="
run n11_721 ./sp_search tables_7_2_1.txt 11 7 0 --holes

echo "=== V3 dual 11, 7x2x1 x 5x3x1, holes ON (expect empty) ==="
run dual46_on ./sp_search tables_7_2_1.txt 11 7 0 0 46 tables_5_3_1.txt --holes

echo "=== V3 DUAL ON DONE (holes-OFF is not auto-started; run it yourself if you want H2) ==="
