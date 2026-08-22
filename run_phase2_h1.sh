#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/guill/cuboid-nets
mkdir -p runs/phase2
echo "=== H1 N=5 holes ON ==="
./sp_search tables_3_2_1.txt 5 --holes > runs/phase2/n5_holes.txt
python3 sp_dedupe.py runs/phase2/n5_holes.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n5.txt'); b=load('runs/phase2/n5_holes.txt')
print(f'H1-n5 sets equal={a==b} sizes {len(a)} {len(b)}')
if a!=b: raise SystemExit(1)
PY
echo "=== H1 N=7 holes ON ==="
./sp_search tables_3_3_1.txt 7 --holes > runs/phase2/n7_holes.txt
python3 sp_dedupe.py runs/phase2/n7_holes.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n7.txt'); b=load('runs/phase2/n7_holes.txt')
print(f'H1-n7 sets equal={a==b} sizes {len(a)} {len(b)}')
if a!=b: raise SystemExit(1)
PY
echo "=== H1 V1 dual holes ON ==="
./sp_search tables_3_2_1.txt 5 7 0 0 22 tables_3_2_1.txt --holes > runs/phase2/v1_holes.txt
python3 sp_dedupe.py runs/phase2/v1_holes.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n5.txt'); b=load('runs/phase2/v1_holes.txt')
print(f'H1-V1 sets equal={a==b} sizes {len(a)} {len(b)}')
if a!=b: raise SystemExit(1)
PY
echo "=== H1 N=8 holes ON ==="
./sp_search tables_5_2_1.txt 8 --holes > runs/phase2/n8_holes.txt
python3 sp_dedupe.py runs/phase2/n8_holes.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n8.txt'); b=load('runs/phase2/n8_holes.txt')
print(f'H1-n8 sets equal={a==b} sizes {len(a)} {len(b)}')
if a!=b: raise SystemExit(1)
print('H1 small-case PASS')
PY
echo "=== PHASE2 H1 SMALL DONE ==="
