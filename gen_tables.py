#!/usr/bin/env python3
import sys, stacked

a,b,c = map(int, sys.argv[1:4])
states, STEP, CELL, starts, ncells = stacked.build_tables(a,b,c)
with open(f"tables_{a}_{b}_{c}.txt","w") as f:
    f.write(f"{len(states)} {ncells} {len(starts)}\n")
    for row in STEP:
        f.write(" ".join(map(str,row))+"\n")
    f.write(" ".join(map(str,CELL))+"\n")
    f.write(" ".join(map(str,starts))+"\n")
print(f"wrote tables_{a}_{b}_{c}.txt  ({len(states)} states, {ncells} cells, {len(starts)} starts)")
