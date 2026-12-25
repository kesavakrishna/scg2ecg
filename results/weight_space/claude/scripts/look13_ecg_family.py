"""Would it help to draw a different ECG beat for fast and slow people? Upper limits with the marked R-peaks (no network):
r when the drawn beat is the average of (a) everyone else, (b) everyone else of the same family, (c) half (a) + half (b)."""
import numpy as np
from common import *

d = np.load("practice.npz")
tot = []
for p in P:
    e, r = d[f"{p}_ecg"], d[f"{p}_r"]; r = r[(r > 60) & (r < len(e) - 80)]
    fam = FAST if p in FAST else SLOW
    a = np.mean([ecg(q, -38, 97) for q in P if q != p], 0)
    b = np.mean([ecg(q, -38, 97) for q in fam if q != p], 0)
    row = []
    for shape in (a, b, (a + b) / 2):
        y = np.zeros(len(e))
        for k in r:
            y[k - 38:k + 59] += shape
        row.append(np.corrcoef(y, e)[0, 1])
    tot.append(row)
    print(p, "everyone else %.3f   same family %.3f   half-half %.3f" % tuple(row), f"| R height {ecg(p, 0, 1)[0]:.1f}, T height {ecg(p, 20, 25).max():.1f}, RR {np.median(np.diff(r)) * 8:.0f} ms")
print("mean", np.mean(tot, 0).round(3))
