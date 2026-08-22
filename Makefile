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
# Dual-embedding 3-way search (see VALIDATION.md). GPU is not the production path.
#   ./sp_search tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]
#   W=7 for production. Dual mode: D ignored (run as 0); lo/hi slice A's starts;
#   inner loop is ALL states of B. --holes is dead-region pruning (default off).
#
# Area 106 ground truth (expect 40):
#   python3 gen_tables.py 17 2 1 && python3 gen_tables.py 8 5 1
#   ./sp_search tables_17_2_1.txt 26 7 0 0 106 tables_8_5_1.txt --holes > sols_106.txt
#
# Area 102 (three dual runs, cheapest first):
#   ./sp_search tables_12_3_1.txt 25 7 0 <lo> <hi> tables_9_3_2.txt --holes
#   ./sp_search tables_12_3_1.txt 25 7 0 <lo> <hi> tables_7_3_3.txt --holes
#   ./sp_search tables_9_3_2.txt  25 7 0 <lo> <hi> tables_7_3_3.txt --holes
# ---------------------------------------------------------------------------
