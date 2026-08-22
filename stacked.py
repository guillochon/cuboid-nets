#!/usr/bin/env python3
"""
Search for 'stacked' nets of the Nx1x1 cuboid that also fold onto a target
cuboid a x b x c (same surface area 4N+2 = 2(ab+bc+ca)).

Model (following Demaine et al., arXiv:2608.19910):
  A stacked net = top 1x1 cap (degree 1) + N horizontal 1x4 strips (one per
  ring of the Nx1x1 cuboid), consecutive strips overlapping in >=1 column
  (offset d in -3..3), + bottom cap. Caps attach vertically above/below any
  of the 4 columns of the first/last strip.

We enumerate all such nets by DFS over (cap col, offsets, cap col) while
simultaneously developing the net onto the TARGET cuboid surface:
  - each plane cell carries a state = (surface cell, tangent frame ex,ey)
  - stepping to a plane neighbour rolls the frame over cuboid edges
  - prune when a surface cell is reused or two paths disagree.

A net is a solution iff some placement covers all cells exactly once.
Solutions are deduped as free polyominoes (canonical over 8 dihedral ops).
"""
import sys
from time import time

DIRS = [(1,0),(-1,0),(0,1),(0,-1)]  # plane: +x right, +y down
RIGHT, LEFT, DOWN, UP = 0,1,2,3

def neg(v): return (-v[0],-v[1],-v[2])

def build_surface(a,b,c):
    """Cells of the axis-aligned box [0,2a]x[0,2b]x[0,2c] (coords scaled x2).
    Returns pos->idx, pos->normal."""
    A,B,C = 2*a,2*b,2*c
    cells, normals = {}, {}
    def add(p,n):
        if p not in cells:
            cells[p]=len(cells); normals[p]=n
    for x in range(1,A,2):
        for y in range(1,B,2):
            add((x,y,0),(0,0,-1)); add((x,y,C),(0,0,1))
    for x in range(1,A,2):
        for z in range(1,C,2):
            add((x,0,z),(0,-1,0)); add((x,B,z),(0,1,0))
    for y in range(1,B,2):
        for z in range(1,C,2):
            add((0,y,z),(-1,0,0)); add((A,y,z),(1,0,0))
    return cells, normals

def cross(u,v):
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])

UNIT = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]

def geom_step(cells, normals, pos, ex, ey, d):
    """Roll one plane step d from cell pos with frame (ex,ey,n=normal)."""
    n = normals[pos]
    dx,dy = d
    t = (dx*ex[0]+dy*ey[0], dx*ex[1]+dy*ey[1], dx*ex[2]+dy*ey[2])
    p = (pos[0]+2*t[0], pos[1]+2*t[1], pos[2]+2*t[2])
    if p in cells and normals[p]==n:
        return p, ex, ey
    # fold over the edge
    p2 = (pos[0]+t[0]-n[0], pos[1]+t[1]-n[1], pos[2]+t[2]-n[2])
    assert p2 in cells and normals[p2]==t, (pos,ex,ey,d)
    if   d==(1,0):  ex2, ey2 = neg(n), ey
    elif d==(-1,0): ex2, ey2 = n,      ey
    elif d==(0,1):  ex2, ey2 = ex, neg(n)
    else:           ex2, ey2 = ex, n
    return p2, ex2, ey2

def build_tables(a,b,c):
    cells, normals = build_surface(a,b,c)
    # states: (pos, ex, ey) with ex,ey unit, perp to normal and each other
    states = []
    sid = {}
    for pos,n in normals.items():
        for ex in UNIT:
            if sum(ex[i]*n[i] for i in range(3)) != 0: continue
            base = cross(n,ex)
            for ey in (base, neg(base)):
                s = (pos,ex,ey)
                sid[s] = len(states)
                states.append(s)
    STEP = [[0]*4 for _ in states]
    CELL = [0]*len(states)
    for i,(pos,ex,ey) in enumerate(states):
        CELL[i] = cells[pos]
        for di,d in enumerate(DIRS):
            STEP[i][di] = sid[geom_step(cells,normals,pos,ex,ey,d)]
    # start states reduced by the box symmetry group (8 sign-flips)
    dims = (2*a,2*b,2*c)
    def canon(i):
        pos,ex,ey = states[i]
        best = i
        for s0 in (1,-1):
            for s1 in (1,-1):
                for s2 in (1,-1):
                    S=(s0,s1,s2)
                    p2 = tuple(S[k]*pos[k] + (0 if S[k]>0 else dims[k]) for k in range(3))
                    e2 = tuple(S[k]*ex[k] for k in range(3))
                    f2 = tuple(S[k]*ey[k] for k in range(3))
                    j = sid[(p2,e2,f2)]
                    if j < best: best = j
        return best
    starts = [i for i in range(len(states)) if canon(i)==i]
    return states, STEP, CELL, starts, len(cells)

def canonical_poly(cells_set):
    pts = list(cells_set)
    best = None
    for k in range(8):
        if   k==0: q=[( x, y) for x,y in pts]
        elif k==1: q=[(-y, x) for x,y in pts]
        elif k==2: q=[(-x,-y) for x,y in pts]
        elif k==3: q=[( y,-x) for x,y in pts]
        elif k==4: q=[(-x, y) for x,y in pts]
        elif k==5: q=[( y, x) for x,y in pts]
        elif k==6: q=[( x,-y) for x,y in pts]
        else:      q=[(-y,-x) for x,y in pts]
        mx=min(p[0] for p in q); my=min(p[1] for p in q)
        t = tuple(sorted((p[0]-mx,p[1]-my) for p in q))
        if best is None or t<best: best=t
    return best

def search(N, a, b, c, verbose=True):
    area = 4*N+2
    assert area == 2*(a*b+b*c+a*c), "surface areas differ"
    states, STEP, CELL, starts, ncells = build_tables(a,b,c)
    assert ncells == area
    FULL = (1<<ncells)-1
    sols = set()          # canonical free polyominoes
    nodes = 0

    def dfs(r, lo, row, mask, offsets):
        """row = list of 4 state ids for cols lo..lo+3 of plane row r."""
        nonlocal nodes
        if r == N:
            # bottom cap below any column of the last strip
            for j in range(4):
                cs = STEP[row[j]][DOWN]
                bit = 1 << CELL[cs]
                if mask & bit: continue
                assert (mask|bit)==FULL
                # reconstruct plane shape
                shape = [(0,0)]
                L = 0
                for rr,o in enumerate(offsets):
                    L += o
                    shape += [(rr+1, L+t) for t in range(4)]
                shape.append((N+1, L+j))
                sols.add(canonical_poly(shape))
            return
        for d in range(-3,4):
            nlo = lo+d
            aum = max(lo,nlo)          # anchor column
            s = STEP[row[aum-lo]][DOWN]
            bit = 1 << CELL[s]
            if mask & bit: continue
            nodes += 1
            nrow = [0,0,0,0]
            nrow[aum-nlo] = s
            m2 = mask | bit
            ok = True
            # extend left
            cur = s
            for cc in range(aum-1, nlo-1, -1):
                cur = STEP[cur][LEFT]
                b2 = 1 << CELL[cur]
                if m2 & b2: ok=False; break
                m2 |= b2; nrow[cc-nlo] = cur
            if not ok: continue
            cur = s
            for cc in range(aum+1, nlo+4):
                cur = STEP[cur][RIGHT]
                b2 = 1 << CELL[cur]
                if m2 & b2: ok=False; break
                m2 |= b2; nrow[cc-nlo] = cur
            if not ok: continue
            # consistency at remaining overlap columns
            for cc in range(max(lo,nlo), min(lo,nlo)+4):
                if cc == aum: continue
                if STEP[row[cc-lo]][DOWN] != nrow[cc-nlo]: ok=False; break
            if not ok: continue
            offsets.append(d)
            dfs(r+1, nlo, nrow, m2, offsets)
            offsets.pop()

    t0=time()
    for si in starts:
        capbit = 1 << CELL[si]
        for o1 in range(-3,1):
            # row 1: cols o1..o1+3, cap sits above col 0
            s0 = STEP[si][DOWN]
            b0 = 1 << CELL[s0]
            if capbit & b0: continue
            mask = capbit | b0
            row = [0,0,0,0]; row[0-o1] = s0
            ok=True
            cur=s0
            for cc in range(-1, o1-1, -1):
                cur = STEP[cur][LEFT]; bb=1<<CELL[cur]
                if mask&bb: ok=False; break
                mask|=bb; row[cc-o1]=cur
            if ok:
                cur=s0
                for cc in range(1, o1+4):
                    cur = STEP[cur][RIGHT]; bb=1<<CELL[cur]
                    if mask&bb: ok=False; break
                    mask|=bb; row[cc-o1]=cur
            if not ok: continue
            dfs(1, o1, row, mask, [o1])
    if verbose:
        print(f"target {a}x{b}x{c}, N={N}: {len(sols)} distinct stacked nets "
              f"(free polyominoes), {nodes} nodes, {time()-t0:.1f}s")
    return sols

def render(shape):
    xs=[p[1] for p in shape]; ys=[p[0] for p in shape]
    out=[]
    for y in range(min(ys),max(ys)+1):
        out.append(''.join('#' if (y,x) in shape else '.' for x in range(min(xs),max(xs)+1)))
    return '\n'.join(out)

if __name__ == "__main__":
    N,a,b,c = map(int, sys.argv[1:5])
    sols = search(N,a,b,c)
