# Independent verification & extension of Demaine et al. (arXiv:2608.19910)

Two computational projects, built from scratch (Python + C), no code from the
paper's Zenodo repositories.

## Project A — Stacked-net searcher

Method: DFS over stacked nets of the N×1×1 cuboid (cap + N overlapping 1×4
strips + cap) while *simultaneously* developing the net onto a target cuboid.
Each plane cell carries a state (surface cell, tangent frame); rolling steps
are precomputed as a 496-state lookup table; a 128-bit mask prunes any
placement that reuses a surface cell. Start placements reduced by the target
box's symmetry group; solutions deduped as free polyominoes.

### Validation against the paper's appendix (all exact matches)

| N×1×1 | partner box | paper | this code |
|-------|-------------|-------|-----------|
| 5     | 3×2×1       | 7     | 7 ✓       |
| 8     | 5×2×1       | 109   | 109 ✓     |
| 11    | 7×2×1       | 19    | 19 ✓      |
| 11    | 5×3×1       | 591   | 591 ✓     |

### Area 62 (open-window floor: 15×1×1, 7×3×1, 5×3×2)

* 15×1×1 & 7×3×1 : **9** stacked common nets (paper: 9) — 0.74 G nodes
* 15×1×1 & 5×3×2 : **184** stacked common nets (paper: 184) — 1.14 G nodes
* **Intersection: 0.** Independently confirms no stacked net of area 62
  folds all three cuboids.

### Area 70 (17×1×1, 11×2×1, 8×3×1, 5×5×1 — four cuboids)

* 17×1×1 & 8×3×1  : **17** (paper: 17) — 5.7 G nodes
* 17×1×1 & 11×2×1 : **29** (paper: 29) — 48 G nodes
* 17×1×1 & 5×5×1  : **28,817** (paper: 28,817) — 23.6 G nodes
* All three 3-way intersections: **0**. The 4-way intersection: **0**.
  The paper publishes the pair counts only; the emptiness of every 3-way and
  4-way combination at area 70 within the stacked family is verified here
  explicitly.

Net renderings: `nets_15_731.txt` (the 9), `nets_15_532.txt` (the 184).

## Project B — Transfer-matrix prototype (automated layer-state discovery)

Structural fact exploited: in a simple-phase net both 1×1 caps are leaves, so
the side surface develops with a globally consistent axis direction — ring i
occupies plane row i, columns ≡ circumferential position (mod 4). A net is
exactly a sequence of row configurations; planar overlap is impossible.
State = (normalized row footprint, partition of its 4 cells by connectivity
so far). Transitions and their multiplicities are *discovered automatically*
by BFS, not hand-classified.

Results:
* Discovered automaton (17 raw states at window W=7; 28 at W=9; 57 at W=11)
  reproduces the paper's F(n) = 16·(Mⁿ⁻¹)₀₀ **exactly for n = 1…14** at every
  window size — strong evidence the paper's hand-derived 7-state matrix is
  complete for the simple-phase family.
* Dominant eigenvalue of the discovered matrix = **9.495623**, identical to
  the paper's M and to the largest root of λ³ − 10λ² + 5λ − 2, to machine
  precision.
* Toward Conjecture 9.1 (all N×1×1 nets grow at the same rate): growth
  ratios of the paper's Table 1 (11, 723, …, 407,023,305) are
  65.7, 20.7, 15.3, 13.2, 12.0, 11.25 — monotonically falling; one Aitken
  Δ² pass gives 14.5, 11.9, 10.4, 9.97 and a second pass ≈ 9.8, converging
  toward ≈ 9.5 and consistent with the conjectured limit 9.4956.

The same state-discovery machinery is the natural starting point for the
paper's open question 9.1/9.2 (a larger matrix for *all* N×1×1 nets): the
missing ingredient is handling cap-degree > 1, which breaks the global axis
orientation and reintroduces planar-overlap constraints.

## Reproduce

```
python3 gen_tables.py 7 3 1          # fold tables for a target box
gcc -O3 -o search search.c
./search tables_7_3_1.txt 15 > raw.txt   # optional slice args: lo hi
python3 dedupe.py raw.txt 15 nets.txt
python3 transfer.py                  # Project B
```

## Project C - Simple-phase searcher (CPU validated) + CUDA port

`sp_search.c`: row-by-row DFS over layer footprints with connectivity
tracking and *deferred fold resolution* (pieces not touching the row above
stay unresolved until a later row glues up into them, then resolution floods
through with full consistency/collision checks). Two-phase frontier split
(`D` argument) + OpenMP for multicore.

Validation (all exact matches against the paper's appendix):

| pair              | paper | this code |
|-------------------|-------|-----------|
| 5x1x1 & 3x2x1     | 34    | 34  (4.97M nodes)   |
| 7x1x1 & 3x3x1     | 6     | 6   (269M nodes)    |
| 8x1x1 & 5x2x1     | 197   | 197 (1.62G nodes)   |

Additional checks: W=9 window produces byte-identical raw solutions to W=7;
two-phase (D=2) output byte-identical to plain DFS; stacked solution sets are
subsets of the simple-phase sets (7 of 34, 109 of 197).

`sp_engine.h` + `sp_host_test.c`: the engine refactored into host/device-
qualified code with the *iterative* explicit-stack DFS the GPU needs. The
host driver runs the exact kernel body on CPU: byte-identical output and
identical node counts (4,972,500 and 269,474,048) vs sp_search.c.

`sp_gpu.cu`: persistent-thread kernel, atomic work-stealing over the phase-1
prefix buffer, compact solution records replayed host-side for printing.
Untested here (no GPU in this environment); the kernel body is the
host-verified e_search/e_replay, so expected fixes are compile-level only.

### The open target (paper section 6.1)

The authors could not finish the simple-phase runs for 25x1x1 & 7x3x3 and
25x1x1 & 9x3x2, leaving OPEN whether the area-102 cuboids (25x1x1, 12x3x1,
9x3x2, 7x3x3) share a 3-way simple-phase net. A hit = new record (102 < 106).
Plan in the Makefile: run 25x1x1 & 12x3x1 first (expect 81; validates), check
those 81 against the other two boxes instantly, then the full 9x3x2 run.
