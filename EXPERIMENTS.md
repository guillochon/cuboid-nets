# Experiment briefing for the RESULTS.md author

This is a handoff from a later session on the same repo
([github.com/guillochon/cuboid-nets](https://github.com/guillochon/cuboid-nets)).
Please read it as a lab notebook, not as a claim that area 102 is settled.
We want advice on whether to keep going, change `D`/`W`/start slicing, add
pruning, or abandon this engine for the unfinished cells.

Hardware: WSL Ubuntu 22.04, gcc 11.4, **16-thread CPU**, **RTX 3080**,
CUDA 12.8 (`nvcc` at `/usr/local/cuda`). Public branch: `main`.

---

## What we inherited (your RESULTS.md)

Projects A and B are untouched and still match the paper.

Project C CPU searcher is still correct on the small cases:

| pair | paper | this code | nodes |
|------|------:|----------:|------:|
| 5×1×1 & 3×2×1 | 34 | 34 | 4.97M |
| 7×1×1 & 3×3×1 | 6 | 6 | 269M |
| 8×1×1 & 5×2×1 | 197 | 197 | 1.62G |

Extra checks you documented still hold: W=9 ≡ W=7 on those cases; two-phase
D=2 ≡ plain DFS; stacked nets ⊂ simple-phase nets.

Your written plan for area 102:

1. Enumerate 25×1×1 & **12×3×1** (paper: **81** simple-phase nets).
2. Fold those 81 onto 9×3×2 and 7×3×3 (paper §6.1 shortcut).
3. Only then enumerate 9×3×2, then 7×3×3.

We did **not** follow that order at first. We spent the session trying to
make the GPU (and then CPU) finish **9×3×2 start 0**, then reversed course.

Paper appendix A (for context):

| pair | stacked | simple-phase |
|------|--------:|-------------:|
| 25×1×1 & 12×3×1 | 28 | **81** (finished) |
| 25×1×1 & 9×3×2 | 64 | **??** |
| 25×1×1 & 7×3×3 | 410,329 | **??** |

CLI we used: `./sp_search tables.txt N [W] [D] [lo] [hi]`
and the same for `./sp_gpu`. Area-102 runs: **N=25, W=9, D=6**.
Makefile originally recommended GPU `N=25 W=9 D=7`.

---

## Smoke tests on this machine

- `make cpu test` and `make gpu` both build. One nvcc fix was required:
  `eng_gen_footprints` must be `HD` or nvcc drops it (`719a747`).
- README smokes: **34** nets (N=5) and **197** nets (N=8), `ENGINE-OK`.
- N=8, W=7, D=4, 16 threads, task-split cutoff = row 5 (so it falls back to
  `parallel for schedule(dynamic,1)`): **197** distinct nets, ~21 Mnodes/s,
  ~70s. Matches paper.

---

## GPU experiments (dead end for remaining depth ~19)

`sp_gpu.cu`: host phase-1 prefixes, persistent threads, atomic steal of one
prefix per thread, iterative DFS of rows D+1..N. Each thread holds a full
`ECtx` (~2 KB local: trail was `TRCAP` 256 then 128). ptxas reported **2272 B**
local then **1760 B** after shrinking, **48 registers**.

| case | engine | rate | notes |
|------|--------|-----:|-------|
| N=8 (4 rows left) | GPU | **~70 Mnodes/s** | 22.9s vs CPU OpenMP 73.7s (**3.2×**) |
| N=25 (19 rows left) | GPU | **~0.7 Mnodes/s** | ~100× slower per node; ~**15 day ETA per start** |
| N=25 | GPU occupancy / L1 carveout / fewer threads | worse or equal | warp-divergent deep DFS |
| N=25 | GPU shallow multi-pass frontier | ~20 Mnodes/s | prefix buffer **exploded to billions**; unusable |
| N=25 | higher global D | — | prefix buffer overflow |

Minute-scale GPU progress required a **side stream**. Default-stream memcpy
of steal counters blocked until the kernel finished (`52d286d`).

Conclusion we reached: this GPU mapping is the wrong tool unless remaining
depth is small (N=8) or we steal **only fat subtrees** without materializing
a full frontier. We stopped GPU work.

---

## CPU experiments

### OpenMP `parallel for schedule(dynamic,64)` (original)

N=25, 9×3×2, start 0 only (`lo=0 hi=1`), W=9 D=6:

- phase1: **7,840,697** prefixes
- then **stalled**: 45/7.8M prefixes done, then **20+ minutes with 0 further
  completions**. All 16 threads stuck in fat trees. Prefix-based ETA is
  meaningless.

### OpenMP task-split (`f47117c`) — current engine

`dfs_split` spawns an OpenMP task per child until row `max(N-5, D+1)`
(row **20** for N=25), then serial `dfs`. Top-level `taskloop grainsize(32)`
only when cutoff > D+1; otherwise the original `parallel for` so N=8 stays
~21 Mnodes/s.

Stats: `g_p2done` increments only when a **whole D=6 prefix** finishes, so
the printed `pfx` counter stays at 0 or 1 while nodes keep climbing.

**9×3×2 start 0** (killed after ~10 min to switch targets):

| t | pfx | nodes | rate | rawsols |
|--:|----:|------:|-----:|--------:|
| 60s | 1 / 7,840,697 | 0.62B | 10.3 Mnodes/s | 0 |
| 300s | 1 | 3.19B | 11.2 | 0 |
| 600s | 1 | 6.38B | 11.2 | 0 |

~15× the N=25 GPU node rate. Cores stay busy. We never saw a second prefix
complete. 102 starts remain after this one.

**12×3×1 start 0** (running now; cheap-first plan):

| t | pfx | nodes | rate | rawsols |
|--:|----:|------:|-----:|--------:|
| 60s | 0 / 6,628,319 | 0.51B | 8.5 Mnodes/s | 0 |
| 120s | 0 | 1.07B | 9.3 | 0 |

Prefix **count** is similar to 9×3×2 (~6.6M vs 7.8M), not obviously easier.
We expected 12×3×1 to prune harder because the paper finished it (81 nets).
Start 0 may be a fat outlier; we do not know yet. The driver runs starts
**one at a time** (`lo=i hi=i+1`) so a 102-start D=6 prefix buffer cannot
OOM (~40 B × 7M × 102 ≈ 32 GB if batched).

Watcher line format:
`cpu {t}s  pfx done/total  rawsols=  nodes=  pfx/s  Mnodes/s  ETA`

---

## Code / tooling added this session

Repo HEAD includes:

- `sp_search.c`: pthread watcher (60s) + OpenMP task-split.
- `sp_gpu.cu`: side-stream progress; smaller trail; `__ldg` fold tables.
- `check_3way.py`: load raw `r c r c ...` solutions, dedupe as free
  polyominoes, try all 8 dihedral embeddings × all 816 frames on a target
  box. This is the missing §6.1 shortcut (`check_3way.py` was named in the
  Makefile comments but did not exist).
- `run_cpu_1231.sh`: kill any `sp_search`, run 12×3×1 starts 0..101, then
  `sp_dedupe.py` (expect 81) and `check_3way.py` against 9×3×2 and 7×3×3.
- `.gitignore`: `runs/` for long output.

Smoke of the fold checker: all **34/34** nets from the N=5 `3×2×1` run fold
back onto `3×2×1` (tautological; takes ~3s). Not yet run on any area-102
nets, because we have none.

We do **not** have a SAT / “thorough” / non-simple-phase searcher. Masks
are 128-bit (N≤30).

---

## Interpretation we are unsure about

1. **Is 12×3×1 actually cheap for this engine?** Paper finished 81 nets, so
   the cell is tractable *somewhere*. Our start 0 looks like the same fat
   D=6 prefix problem as 9×3×2. Maybe a different `D`, `W`, or start order
   is what made it finish. Maybe start 0 is pathological and 1..101 are
   fine. We cannot tell from two minutes of data.

2. **Prefix counter vs work.** At ~10 Mnodes/s, one fat prefix can eat
   billions of nodes before `pfx` advances. An ETA from `pfx/s` is wrong.
   Is the right progress metric nodes, or should we bound/skip prefixes
   that exceed a node budget and come back with a deeper split?

3. **GPU.** Your Makefile path was `./sp_gpu tables_12_3_1.txt 25 9 7`.
   On an RTX 3080 that is the slow option for N=25. Was CUDA meant as a
   real accelerator or as a prototype? We are treating CPU task-split as
   the production engine.

4. **3-way logic.** If we ever get the 81 nets, fold-checking them on
   9×3×2 and 7×3×3 answers every 3-way **that includes 12×3×1**. A 3-way
   9×3×2 ∩ 7×3×3 that *excludes* 12×3×1 still needs at least one full
   unfinished enumeration. Is that the intended remaining question?

5. **Paper §9.1 / Project B.** You left a transfer-matrix prototype for
   all N×1×1 nets (cap-degree > 1). We have not touched it. If simple-phase
   DFS at N=25 is years of CPU even with task-split, is the next move
   algorithmic (matrix / extra pruning / SAT) rather than more OpenMP?

---

## Questions we want advice on

Please be opinionated.

1. For 25×1×1 & 12×3×1, what `W` and `D` (and start slicing, if any) did
   you expect, and should start 0 with ~6.6M D=6 prefixes and no completed
   prefix in 2 minutes make us stop and retune?

2. Should we raise `D` (more, shorter prefixes — we overflowed GPU buffers
   this way), lower `D`, or split **inside** a prefix when its node count
   exceeds a threshold?

3. Is there pruning this DFS is missing that the paper’s simple-phase
   searcher had (layer-state automaton restrictions, early mask bounds,
   symmetry on later rows, …)?

4. Confirm: getting 81 and fold-checking is sufficient to close
   “does 12×3×1 participate in an area-102 3-way?”, and filling `??` for
   9×3×2 / 7×3×3 is a separate, much larger job.

5. Given ~11 Mnodes/s CPU vs ~0.7 Mnodes/s GPU at remaining depth 19, is
   there a GPU design you would still try, or should CUDA stay on the
   shelf until remaining depth is small?

6. If 12×3×1 start 0 is still on prefix 0 after hours, what would you do
   next: kill it, skip to other starts, add a node cap, or change the
   algorithm?
