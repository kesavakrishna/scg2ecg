"""Where does each layer-2 decision fire, relative to R, in the saved traces (first 2 min) of the left-out person?
usage: look12_where.py name1,name2,...   (names of decisions 0,1,2,3).  A good decision sits at +10 (fallback: about +15..+18)"""
import sys
import numpy as np
from common import *

names = sys.argv[1].split(",")
d = np.load("practice.npz")
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for used, p in LOPO:
    z = np.load(f"trace_{''.join(used)}.npz"); n = z[f"{p}_y"].size
    r = d[f"{p}_r"]; r = r[(r > 30) & (r < n - 90)]
    print(f"\n{p} (built from {''.join(used)}), {len(r)} beats. drawn amount per beat (sum of capped decision) by position")
    print("   position relative to R:      <-8   -8..+5    6    7    8    9   10   11   12   13   14  15..24 25..40  41..60 (2nd sound)")
    for i, nm in enumerate(names):
        h = z[f"{p}_h2"][2 * i] - z[f"{p}_h2"][2 * i + 1]
        a = np.stack([h[k - 25:k + 61] for k in r]).mean(0); g = lambda lo, hi: a[lo + 25:hi + 26].sum()
        print(f"   {nm:10s} " + " " * 14 + f"{g(-25,-9):6.2f} {g(-8,5):8.2f} " + " ".join(f"{g(j,j):4.2f}" for j in range(6, 15)) + f"  {g(15,24):6.2f} {g(25,40):6.2f} {g(41,60):7.2f}")
