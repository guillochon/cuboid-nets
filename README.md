# Cuboid Common-Net Search Toolkit

Independent verification and extension of Demaine et al., *Polyomino Nets
Covering Three Different Boxes of Area 106 and Related Results*
(arXiv:2608.19910, CCCG 2026). Searches for polyomino nets of the N×1×1
cuboid ("stacked" and "simple-phase" families) that also fold onto a second
cuboid, with the goal of attacking the open area-102 question — a hit there
would be a new world record for the smallest net folding into three distinct
boxes. See `RESULTS.md` for everything verified so far and how it was tested.

## Requirements

- Linux or macOS, gcc (or clang) — that's all for CPU
- Python 3.8+ (standard library only) for table generation and dedup
- Optional GPU path: CUDA toolkit 11+ (`nvcc`)
- Optional: `numpy` — only needed for `transfer.py` (the transfer-matrix
  prototype), not for the searchers

## Install

    unzip cuboid-nets.zip && cd cuboid-nets
    make cpu test          # builds: search, sp_search, sp_host_test
    make gpu               # optional, requires nvcc

No dependencies to install beyond a C compiler. `sp_search` uses OpenMP
(bundled with gcc); on macOS/clang either install libomp or drop `-fopenmp`
from the Makefile (it still builds single-threaded).

## Smoke test (run this first, ~1 minute)

    python3 gen_tables.py 3 2 1
    python3 gen_tables.py 5 2 1
    ./sp_search tables_3_2_1.txt 5  > t1.txt 2>/dev/null
    python3 sp_dedupe.py t1.txt            # must print: 34 distinct nets
    ./sp_search tables_5_2_1.txt 8  > t2.txt 2>/dev/null
    python3 sp_dedupe.py t2.txt            # must print: 197 distinct nets
    ./sp_host_test tables_3_2_1.txt 5 7 3 2>/dev/null | sort > e1.txt
    sort t1.txt | cmp - e1.txt && echo ENGINE-OK   # kernel-logic equivalence

34 and 197 are the paper's appendix values. If `sp_gpu` is built, run it on
the same inputs — output after `sp_dedupe.py` must match exactly.

## Tools

| file            | what it does |
|-----------------|--------------|
| gen_tables.py   | builds fold-step lookup tables for a target box: `python3 gen_tables.py A B C` |
| search.c        | stacked-net searcher (family exhausted by the paper; useful for verification) |
| sp_search.c     | simple-phase searcher, OpenMP. `./sp_search tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]` |
| sp_engine.h     | shared host/device engine (iterative DFS) — the tested kernel body |
| sp_host_test.c  | runs the exact kernel logic on CPU; for equivalence checks |
| sp_gpu.cu       | CUDA port: host phase-1 → persistent-thread kernel with work-stealing |
| sp_dedupe.py    | dedupes raw solutions into free polyominoes; optional rendering arg |
| dedupe.py       | same, for search.c's stacked output format |
| stacked.py      | geometry library + canonicalization (imported by the dedupe scripts) |
| transfer.py     | transfer-matrix prototype (layer-state discovery, eigenvalue checks) |

Arguments: `N` = layers of the N×1×1 cuboid (area 4N+2 must equal the target
box's area). `W` = max layer-footprint span (default 7; production dual runs
use 7). `D` = frontier depth: 0 = plain DFS, ≥1 = two-phase with OpenMP
across prefixes (CPU) or work-stealing (GPU). `lo hi` = slice of box-A start
states. Optional `tablesB.txt` enables dual-target mode (fold onto A and B
together; `D` is ignored). `--holes` turns on dead-region pruning (off by
default). See `VALIDATION.md` for gates and the area-102 dual plan.

## The open target: area 102

Paper §6.1: the authors could not finish the simple-phase runs for
25×1×1 & 7×3×3 and 25×1×1 & 9×3×2, leaving open whether the area-102 boxes
(25×1×1, 12×3×1, 9×3×2, 7×3×3) share a 3-way net in this family.
Tables for all three targets are included. The cheap-first plan:

    # step 1: the finished cell, as validation (paper says 81 nets)
    ./sp_gpu tables_12_3_1.txt 25 9 7 > sp_25_1231.txt
    python3 sp_dedupe.py sp_25_1231.txt          # expect 81

    # step 2: the two unfinished cells (the actual open computation)
    ./sp_gpu tables_9_3_2.txt 25 9 7 > sp_25_932.txt
    ./sp_gpu tables_7_3_3.txt 25 9 7 > sp_25_733.txt

    # step 3: intersect (any non-empty intersection = NEW RECORD)
    python3 - << 'EOF'
    from sp_dedupe import load
    A=load('sp_25_1231.txt'); B=load('sp_25_932.txt'); C=load('sp_25_733.txt')
    print(len(A),len(B),len(C))
    for name,S in [('12x3x1&9x3x2',A&B),('12x3x1&7x3x3',A&C),('9x3x2&7x3x3',B&C)]:
        print(name, len(S), '<-- RECORD!' if S else '(empty)')
    EOF

The 9×3×2 cell is the sparse one (64 stacked nets known) and should finish
first; 7×3×3 is the monster (410,329 stacked nets known — expect a large
solution file and a long run; slice with lo/hi if needed).

## Notes and caveats

- Everything CPU-side is validated against the paper (see RESULTS.md).
  `sp_gpu.cu` wraps the host-verified engine but was written without access
  to a GPU: expect at most compile-level fixes. If output ever disagrees
  with `sp_host_test` on a small case, trust the CPU and tell me.
- Solution counts are deduped as free polyominoes (rotations+reflections),
  matching the paper's convention.
- Masks are 128-bit: areas up to 122 (N ≤ 30) are supported as-is.
- Raw stderr `nodes=` counts are comparable across runs; the CPU reference
  rate was ~91M nodes/s/core for the stacked searcher, less for simple-phase.
