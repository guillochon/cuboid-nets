#!/usr/bin/env python3
"""Fold-check simple-phase nets from sp_search against another cuboid.

Usage:
  python3 check_3way.py nets.txt 9 3 2
  python3 check_3way.py nets.txt 7 3 3

Loads raw 'r c r c ...' solutions, dedupes as free polyominoes, then for each
net tries all 8 dihedral embeddings and all fold frames on the target box.
This is the paper §6.1 shortcut: finished-run nets checked on an unfinished
partner, without enumerating that partner's search tree.
"""
import sys
from stacked import build_tables, canonical_poly

RIGHT, LEFT, DOWN, UP = 0, 1, 2, 3
# (r,c) = (row, col); row increases downward, matching sp_search emit().
NEI = ((0, 1, RIGHT), (0, -1, LEFT), (1, 0, DOWN), (-1, 0, UP))


def load_raw(path):
    sols = []
    with open(path) as f:
        for line in f:
            v = list(map(int, line.split()))
            if not v or len(v) % 2:
                continue
            sols.append([(v[i], v[i + 1]) for i in range(0, len(v), 2)])
    return sols


def dihedral(cells):
    out = []
    for k in range(8):
        if k == 0:   q = [(r, c) for r, c in cells]
        elif k == 1: q = [(-c, r) for r, c in cells]
        elif k == 2: q = [(-r, -c) for r, c in cells]
        elif k == 3: q = [(c, -r) for r, c in cells]
        elif k == 4: q = [(-r, c) for r, c in cells]
        elif k == 5: q = [(c, r) for r, c in cells]
        elif k == 6: q = [(r, -c) for r, c in cells]
        else:        q = [(-c, -r) for r, c in cells]
        out.append(q)
    return out


def adj_map(cells):
    s = set(cells)
    adj = {p: [] for p in cells}
    for r, c in cells:
        for dr, dc, d in NEI:
            q = (r + dr, c + dc)
            if q in s:
                adj[(r, c)].append((q, d))
    return adj


def folds(cells, STEP, CELL, nstates, ncells):
    full = (1 << ncells) - 1
    origin = cells[0]
    for shape in dihedral(cells):
        adj = adj_map(shape)
        o = shape[0]
        for si in range(nstates):
            assigned = {o: si}
            mask = 1 << CELL[si]
            stack = [o]
            ok = True
            while stack and ok:
                p = stack.pop()
                s = assigned[p]
                for q, d in adj[p]:
                    ns = STEP[s][d]
                    bit = 1 << CELL[ns]
                    if q in assigned:
                        if assigned[q] != ns:
                            ok = False
                            break
                        continue
                    if mask & bit:
                        ok = False
                        break
                    assigned[q] = ns
                    mask |= bit
                    stack.append(q)
            if ok and len(assigned) == ncells and mask == full:
                return True
    return False


def main():
    if len(sys.argv) != 5:
        print("usage: python3 check_3way.py nets.txt A B C", file=sys.stderr)
        sys.exit(2)
    path, a, b, c = sys.argv[1], *map(int, sys.argv[2:5])
    raw = load_raw(path)
    nets = {}
    for cells in raw:
        nets[canonical_poly(cells)] = cells
    _, STEP, CELL, _, ncells = build_tables(a, b, c)
    nstates = len(STEP)
    hits = 0
    for i, cells in enumerate(nets.values(), 1):
        if folds(cells, STEP, CELL, nstates, ncells):
            hits += 1
            print(f"hit {hits}  net {i}/{len(nets)}")
            sys.stdout.flush()
    print(f"{path}: {len(nets)} distinct nets, {hits} fold onto {a}x{b}x{c}")


if __name__ == "__main__":
    main()
