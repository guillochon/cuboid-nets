#!/usr/bin/env bash
# Phase 1 gates V1/V2 after the dual-engine rebuild.
set -euo pipefail
cd /mnt/c/Users/guill/cuboid-nets
make cpu test
mkdir -p runs/phase1
echo "=== V2 N=5 ==="
./sp_search tables_3_2_1.txt 5 > runs/phase1/n5.txt
python3 sp_dedupe.py runs/phase1/n5.txt
cmp runs/phase0/n5.txt runs/phase1/n5.txt && echo "V2-n5 BYTE-IDENTICAL"
echo "=== V2 N=7 ==="
./sp_search tables_3_3_1.txt 7 > runs/phase1/n7.txt
python3 sp_dedupe.py runs/phase1/n7.txt
cmp runs/phase0/n7.txt runs/phase1/n7.txt && echo "V2-n7 BYTE-IDENTICAL"
echo "=== V2 ENGINE ==="
./sp_host_test tables_3_2_1.txt 5 7 3 2>/dev/null | sort > runs/phase1/e1.txt
sort runs/phase1/n5.txt > runs/phase1/n5s.txt
cmp runs/phase0/e1.txt runs/phase1/e1.txt && echo "V2-engine BYTE-IDENTICAL"
cmp runs/phase1/n5s.txt runs/phase1/e1.txt && echo "V2 ENGINE-OK"
echo "=== V1 dual B==A N=5 ==="
./sp_search tables_3_2_1.txt 5 7 0 0 22 tables_3_2_1.txt > runs/phase1/v1_dual.txt
python3 sp_dedupe.py runs/phase1/v1_dual.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n5.txt'); b=load('runs/phase1/v1_dual.txt')
print(f'V1 set sizes {len(a)} {len(b)} equal={a==b}')
if a!=b:
    print('only single', len(a-b), 'only dual', len(b-a))
    raise SystemExit(1)
print('V1 PASS')
PY
echo "=== V1 host_test dual ==="
./sp_host_test tables_3_2_1.txt 5 7 0 0 22 tables_3_2_1.txt > runs/phase1/v1_host.txt 2>/tmp/v1_host.err
python3 sp_dedupe.py runs/phase1/v1_host.txt
python3 - << 'PY'
from sp_dedupe import load
a=load('runs/phase0/n5.txt'); b=load('runs/phase1/v1_host.txt')
print(f'V1-host set sizes {len(a)} {len(b)} equal={a==b}')
if a!=b: raise SystemExit(1)
print('V1-host PASS')
PY
echo "=== V2 N=8 (serial, slow) ==="
./sp_search tables_5_2_1.txt 8 > runs/phase1/n8.txt
python3 sp_dedupe.py runs/phase1/n8.txt
cmp runs/phase0/n8.txt runs/phase1/n8.txt && echo "V2-n8 BYTE-IDENTICAL"
echo "=== PHASE1 GATES DONE ==="
