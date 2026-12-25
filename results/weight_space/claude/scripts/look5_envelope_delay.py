"""If a person's wave shape is unknown, is the SIZE of the vibration (mean |x|) a steadier clock than the first swing?
Measures, per person, where the energy of the first heart sound sits relative to R (averages only)."""
import numpy as np
from common import *

d = np.load("practice.npz")
A = {}
for p in P:
    x, r = d[f"{p}_scg"], d[f"{p}_r"]
    r = r[(r > 60) & (r < len(x) - 80)]
    A[p] = np.abs(np.stack([x[k - 60:k + 80] for k in r])).mean(0)          # index 60 = R
t = np.arange(-60, 80)
print("centre of mass of mean |x| (minus resting level) between -6 and +24 samples, in ms after R; same for x^2-like weight (|x|^2)")
for p in P:
    m = (t >= -6) & (t <= 24); a = np.clip(A[p][m] - A[p][(t >= -24) & (t <= -8)].mean(), 0, None)
    print(p, f"{8 * (a * t[m]).sum() / a.sum():.0f} ms   {8 * (a**2 * t[m]).sum() / (a**2).sum():.0f} ms")
print("\nlag (samples) at which the OTHER four people's mean |x| (window -10..+22, mean removed) fits this person's best; fit heights at -4..+4")
for p in P:
    o = np.mean([A[q] for q in P if q != p], 0)[50:83]; o = o - o.mean()
    c = np.array([A[p][50 + l:83 + l] @ o for l in range(-12, 13)])
    print(p, "lag", c.argmax() - 12, " ", (c[8:17] / c.max()).round(2))
