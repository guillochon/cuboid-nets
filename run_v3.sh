#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/guill/cuboid-nets
mkdir -p runs/v3
export OMP_NUM_THREADS="$(nproc)"
echo "=== V3 single 11 x 7x2x1 (expect 54) ==="
./sp_search tables_7_2_1.txt 11 7 0 > runs/v3/n11_721.txt
python3 sp_dedupe.py runs/v3/n11_721.txt | tee runs/v3/n11_721.dedupe
echo "=== V3 dual 11, 7x2x1 x 5x3x1, holes OFF ==="
./sp_search tables_7_2_1.txt 11 7 0 0 46 tables_5_3_1.txt > runs/v3/dual46_off.txt
python3 sp_dedupe.py runs/v3/dual46_off.txt | tee runs/v3/dual46_off.dedupe
echo "=== V3 dual 11, 7x2x1 x 5x3x1, holes ON ==="
./sp_search tables_7_2_1.txt 11 7 0 0 46 tables_5_3_1.txt --holes > runs/v3/dual46_on.txt
python3 sp_dedupe.py runs/v3/dual46_on.txt | tee runs/v3/dual46_on.dedupe
echo "=== V3 DUAL DONE ==="
