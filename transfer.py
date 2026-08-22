#!/usr/bin/env python3
"""
Automated layer-state discovery for simple-phase Nx1x1 nets.

Key structural facts (simple-phase = both 1x1 caps have exactly one neighbour):
  * Caps are leaves, so the side-surface cells form a connected subgraph glued
    only ring-to-ring; the development therefore has a globally consistent
    axis direction. Ring i occupies plane row i, and a cell at circumferential
    position p sits at a column == p (mod 4). Hence rows never overlap and a
    net <-> a sequence of row configurations.
  * A row = 4 cells with pairwise distinct columns mod 4. Horizontally adjacent
    cells are automatically glued (circumferential neighbours); vertically
    aligned cells in adjacent rows are automatically glued (axial neighbours).
  * Caps contribute an independent factor 4 x 4 = 16.

State after row i = (normalized footprint of row i, partition of its 4 cells
into connected components of everything so far). A transition to row i+1 at
relative shift s is legal iff every current component touches the new row.
F(n) = 16 * #(paths of length n from an initial state to a fully-merged state).

We discover the reachable state space by BFS, build the transfer matrix, and
compare F(n) and the dominant eigenvalue against the paper's 7x7 matrix.
"""
import itertools, numpy as np
from collections import deque

def footprints(W):
    out=[]
    for comb in itertools.combinations(range(W+1),4):
        if comb[0]==0 and len({c%4 for c in comb})==4:
            out.append(comb)
    return out

def runs(cols):
    parts=[]; cur=[cols[0]]
    for c in cols[1:]:
        if c==cur[-1]+1: cur.append(c)
        else: parts.append(cur); cur=[c]
    parts.append(cur)
    return parts

def initial_state(fp):
    lab={}; part=[]
    for i,run in enumerate(runs(list(fp))):
        for c in run: lab[c]=i
    return (fp, tuple(lab[c] for c in fp))

def transitions(state, fps):
    """dict: next_state -> multiplicity (number of shifts realizing it)."""
    fp, part = state
    span = fp[-1]
    comp_cols = {}
    for c,p in zip(fp,part):
        comp_cols.setdefault(p,[]).append(c)
    ncomp = len(comp_cols)
    res = {}
    for fp2 in fps:
        for s in range(-fp2[-1], span+1):
            cols2 = [c+s for c in fp2]
            colset2 = set(cols2)
            # union-find over old components + new cells
            parent = {}
            def find(x):
                r=x
                while parent[r]!=r: r=parent[r]
                while parent[x]!=r: parent[x],x = r,parent[x]
                return r
            def union(a,b):
                ra,rb=find(a),find(b)
                if ra!=rb: parent[ra]=rb
            for p in comp_cols: parent[('o',p)]=('o',p)
            for c in cols2: parent[('n',c)]=('n',c)
            for run in runs(cols2):
                for a,b in zip(run,run[1:]): union(('n',a),('n',b))
            touched=set()
            for p,cs in comp_cols.items():
                for c in cs:
                    if c in colset2:
                        union(('o',p),('n',c)); touched.add(p)
            if len(touched)!=ncomp:
                continue   # a component of the past can never reconnect
            lab={}; newpart=[]
            for c in cols2:  # cols2 is sorted (fp2 sorted, same shift)
                r=find(('n',c))
                if r not in lab: lab[r]=len(lab)
                newpart.append(lab[r])
            key=(fp2, tuple(newpart))
            res[key]=res.get(key,0)+1
    return res

def build(W, verbose=True):
    fps = footprints(W)
    init = [initial_state(fp) for fp in fps]
    idx = {}
    order = []
    q = deque()
    for st in init:
        if st not in idx:
            idx[st]=len(order); order.append(st); q.append(st)
    trans = {}
    while q:
        st = q.popleft()
        tr = transitions(st, fps)
        trans[st]=tr
        for t in tr:
            if t not in idx:
                idx[t]=len(order); order.append(t); q.append(t)
    n=len(order)
    T = np.zeros((n,n))
    for st,tr in trans.items():
        for t,w in tr.items():
            T[idx[t], idx[st]] += w
    v0 = np.zeros(n)
    for st in init: v0[idx[st]] += 1.0
    accept = np.array([1.0 if len(set(st[1]))==1 else 0.0 for st in order])
    if verbose:
        n_init = len(set(init))
        print(f"W={W}: discovered {n} states ({n_init} initial footprint-states)")
    return T, v0, accept, order

def F_series(T, v0, accept, nmax):
    out=[]
    v=v0.copy()
    for n in range(1,nmax+1):
        out.append(round(16*float(accept@v)))
        v = T@v
    return out

PAPER_M = np.array([
 [7,2,1,2,2,1,2],
 [1,1,1,1,0,0,0],
 [2,1,1,1,0,0,0],
 [2,1,1,1,0,0,0],
 [1,0,0,0,1,1,1],
 [2,0,0,0,1,1,1],
 [2,0,0,0,1,1,1]], dtype=float)

def paper_F(nmax):
    out=[]
    M=np.eye(7)
    for n in range(1,nmax+1):
        out.append(round(16*M[0,0]))
        M = PAPER_M@M
    return out

if __name__=="__main__":
    NMAX=14
    print("paper 7x7 matrix:  F(n) =", paper_F(NMAX))
    lam_paper = max(np.linalg.eigvals(PAPER_M).real)
    print(f"paper matrix top eigenvalue = {lam_paper:.6f}")
    r = sorted(np.roots([1,-10,5,-2]).real)[-1]
    print(f"largest real root of x^3-10x^2+5x-2 = {r:.6f}")
    for W in (7, 9, 11):
        T,v0,acc,order = build(W)
        fs = F_series(T,v0,acc,NMAX)
        print("   F(n) =", fs)
        ev = np.linalg.eigvals(T)
        lam = max(ev.real)
        print(f"   top eigenvalue of discovered matrix = {lam:.6f}   "
              f"(matches paper: {abs(lam-lam_paper)<1e-9})")
        print(f"   F matches paper for n=1..{NMAX}: {fs==paper_F(NMAX)}")
