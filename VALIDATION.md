# Dual-embedding validation log

Production engine: OpenMP task-split CPU `sp_search`. Dual target and
`--holes` are behind flags; single-box default path is unchanged.
`TRCAP` in `sp_engine.h` is 256 (was 128). CPU `CTX` trail is 1024.
`W=7` (8 footprints) for every numbered run below.

## Phase 0 — regression oracle (pre-change binary)

| run | nodes | rawsols | distinct | paper |
|-----|------:|--------:|---------:|------:|
| `./sp_search tables_3_2_1.txt 5` | 4,972,500 | 130 | **34** | 34 |
| `./sp_search tables_3_3_1.txt 7` | 269,474,048 | 48 | **6** | 6 |
| `./sp_search tables_5_2_1.txt 8` | 1,624,385,952 | 744 | **197** | 197 |

`./sp_host_test tables_3_2_1.txt 5 7 3 | sort` vs sorted `sp_search` N=5: **ENGINE-OK**.

Oracle files: `runs/phase0/`.

## Phase 1 — dual-target engine

CLI: `./sp_search tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]`

- `tablesB` present → NB=2. `lo`/`hi` slice A's reduced starts. Inner loop
  is **all** B states (not B's reduced starts). `D` is forced to 0.
- Dual parallel: `omp for schedule(dynamic,1)` over root pairs; task-split
  inside each root until row `max(N-5, 1)`.
- Progress: `roots done/total`; ETA only after ≥500 completed pairs.

### Gates

| gate | result |
|------|--------|
| V2 N=5 | byte-identical to Phase 0, nodes=4,972,500, 34 nets |
| V2 N=7 | byte-identical, nodes=269,474,048, 6 nets |
| V2 N=8 | byte-identical, nodes=1,624,385,952, 197 nets |
| V2 engine | host_test N=5 D=3 byte-identical to Phase 0 ENGINE-OK |
| V1 dual B==A (5, 3×2×1, 3×2×1) | 3,872 root pairs, 455,123,296 nodes, 1104 raw, **34** nets, set equal to single-box |
| V1 host_test dual | **34**, set equal to single-box |

## Phase 2 — `--holes` (default off)

v1: prune when an uncovered cell first reaches `covcnt==4` and has no
escape as specified (placed-unresolved / future row / bottom cap). No
residue-mod-4 filters. Independent per box in dual mode.

### H1 (identical deduped sets; holes-ON nodes ≤ holes-OFF)

| run | holes OFF nodes | holes ON nodes | ON/OFF | distinct |
|-----|----------------:|---------------:|-------:|----------|
| N=5 3×2×1 | 4,972,500 | 3,543,028 | 71.3% | 34=34 |
| N=7 3×3×1 | 269,474,048 | 170,459,412 | 63.3% | 6=6 |
| dual V1 B==A | 455,123,296 | 320,401,096 | 70.4% | 34=34 |
| N=8 5×2×1 | 1,624,385,952 | 964,513,922 | 59.4% | 197=197 |

H1 small cases **PASS**. Dual V1 rawsols 1104 → 1072 with holes ON; the
deduped set is unchanged (extra embeddings of the same 34 nets).

### H2 — node reduction

- Single (8, 5×2×1): **40.6% fewer nodes** with holes (well above 10%).
- Dual (11, 7×2×1, 5×3×1): see Phase 1 V3 below (run in progress / logged
  when finished).

## Phase 1 V3 / Phase 3–4 status

| item | status |
|------|--------|
| V3 single (11, 7×2×1) expect 54 | running (`run_v3.sh`), D=0 OpenMP over 46 starts |
| V3 single (11, 5×3×1) expect 1401 | not started (multi-hour); do after dual-46 |
| V3 dual (11, 7×2×1, 5×3×1) expect empty | queued after the 54 run |
| Phase 3 area 106 dual expect 40 | **not launched** — wait for V3 empty-at-46 and a 3–4 day time estimate |
| Phase 4 area 102 three duals | **not launched** — blocked on Phase 3 |

## Reproduce

```
make cpu test
./sp_search tables_3_2_1.txt 5                       # 34
./sp_search tables_3_2_1.txt 5 7 0 0 22 tables_3_2_1.txt   # V1 dual, 34
./sp_search tables_5_2_1.txt 8 --holes               # 197, fewer nodes
```
