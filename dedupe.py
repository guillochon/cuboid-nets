#!/usr/bin/env python3
import sys
from stacked import canonical_poly, render

def load(path, N):
    sols = set()
    with open(path) as f:
        for line in f:
            v = list(map(int, line.split()))
            if len(v) != N+1: continue
            offs, j = v[:N], v[N]
            shape = [(0,0)]
            L=0
            for r,o in enumerate(offs):
                L+=o
                shape += [(r+1, L+t) for t in range(4)]
            shape.append((N+1, L+j))
            sols.add(canonical_poly(shape))
    return sols

if __name__=="__main__":
    path, N = sys.argv[1], int(sys.argv[2])
    s = load(path, N)
    print(f"{path}: {len(s)} distinct free-polyomino nets")
    if len(sys.argv)>3:
        with open(sys.argv[3],"w") as f:
            for i,sh in enumerate(sorted(s)):
                f.write(f"--- net {i+1} ---\n{render(set(sh))}\n\n")
