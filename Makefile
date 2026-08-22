# Cuboid common-net searchers
# Targets:
#   make cpu     - stacked + simple-phase CPU searchers (OpenMP)
#   make test    - engine equivalence test driver
#   make gpu     - CUDA build (requires nvcc)

CC=gcc
CFLAGS=-O3 -march=native

all: cpu test

cpu: search sp_search
search: search.c
	$(CC) $(CFLAGS) -o search search.c
sp_search: sp_search.c
	$(CC) $(CFLAGS) -fopenmp -pthread -o sp_search sp_search.c

test: sp_host_test
sp_host_test: sp_host_test.c sp_engine.h
	$(CC) $(CFLAGS) -o sp_host_test sp_host_test.c

gpu: sp_gpu
sp_gpu: sp_gpu.cu sp_engine.h
	nvcc -O3 -arch=native -Xptxas=-O3 -o sp_gpu sp_gpu.cu

clean:
	rm -f search sp_search sp_host_test sp_gpu

# ---------------------------------------------------------------------------
# Workflow for the open area-102 target (see RESULTS.md):
#   python3 gen_tables.py 12 3 1      # 25x1x1 partner boxes
#   python3 gen_tables.py 9 3 2
#   python3 gen_tables.py 7 3 3
#   ./sp_gpu tables_12_3_1.txt 25 9 7 > sp_25_1231.txt   # expect 81 nets
#   python3 sp_dedupe.py sp_25_1231.txt                   # validates vs paper
#   ./sp_gpu tables_9_3_2.txt  25 9 7 > sp_25_932.txt    # unfinished in paper
#   ./sp_gpu tables_7_3_3.txt  25 9 7 > sp_25_733.txt    # unfinished in paper
# then intersect canonical sets (see check_3way.py in RESULTS.md).
# CPU fallback: sp_search with D>=4 uses all cores via OpenMP.
# ---------------------------------------------------------------------------
