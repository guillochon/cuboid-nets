#!/usr/bin/env python3
import sys
from stacked import canonical_poly, render

def load(path):
    sols=set()
    with open(path) as f:
        for line in f:
            v=list(map(int,line.split()))
            if not v or len(v)%2: continue
            cells=[(v[i],v[i+1]) for i in range(0,len(v),2)]
            sols.add(canonical_poly(cells))
    return sols

if __name__=="__main__":
    s=load(sys.argv[1])
    print(f"{sys.argv[1]}: {len(s)} distinct free-polyomino nets")
    if len(sys.argv)>2:
        with open(sys.argv[2],"w") as f:
            for i,sh in enumerate(sorted(s)):
                f.write(f"--- net {i+1} ---\n{render(set(sh))}\n\n")
