#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/guill/cuboid-nets
mkdir -p runs/phase0
python3 gen_tables.py 3 2 1
python3 gen_tables.py 3 3 1
python3 gen_tables.py 5 2 1
make cpu test
echo "=== P0 N=5 ==="
./sp_search tables_3_2_1.txt 5 > runs/phase0/n5.txt
python3 sp_dedupe.py runs/phase0/n5.txt | tee runs/phase0/n5.dedupe
echo "=== P0 N=7 ==="
./sp_search tables_3_3_1.txt 7 > runs/phase0/n7.txt
python3 sp_dedupe.py runs/phase0/n7.txt | tee runs/phase0/n7.dedupe
echo "=== P0 N=8 ==="
./sp_search tables_5_2_1.txt 8 > runs/phase0/n8.txt
python3 sp_dedupe.py runs/phase0/n8.txt | tee runs/phase0/n8.dedupe
echo "=== P0 ENGINE ==="
./sp_host_test tables_3_2_1.txt 5 7 3 2>/dev/null | sort > runs/phase0/e1.txt
sort runs/phase0/n5.txt > runs/phase0/n5s.txt
cmp runs/phase0/n5s.txt runs/phase0/e1.txt && echo ENGINE-OK | tee runs/phase0/engine.ok
echo "=== P0 done ==="
