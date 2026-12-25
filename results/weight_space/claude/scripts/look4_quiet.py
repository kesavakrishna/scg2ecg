"""Measure the average size of the vibration (mean |x|) around R, to see how quiet it is before a beat compared with the moments
before the look-alikes (second swing, second heart sound). Also the time where the first big swing crosses zero, per person."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

d = np.load("practice.npz")
fig, ax = plt.subplots(figsize=(20, 7))
t = np.arange(-60, 80) * 8
A = {}
for p in P:
    x, r = d[f"{p}_scg"], d[f"{p}_r"]
    r = r[(r > 60) & (r < len(x) - 80)]
    A[p] = np.abs(np.stack([x[k - 60:k + 80] for k in r])).mean(0)
    ax.plot(t, A[p], ".-", label=p)
ax.grid(); ax.legend(); ax.set_xticks(range(-480, 640, 20)); ax.tick_params(axis="x", rotation=90)
plt.tight_layout(); plt.savefig("look4_quiet.png", dpi=55)

print("mean |x| in the 104 ms window that ends 56 ms before: the true R / a time 48-56 ms late (2nd swing) / 88 ms late / 344 ms late (2nd sound)")
for p in P:
    w = lambda late: A[p][60 + late - 20:60 + late - 7 + 1].mean()
    print(p, f"{w(0):.2f} / {w(6):.2f} / {w(7):.2f} / {w(11):.2f} / {w(43):.2f}")
print("\nzero crossing of the first big upward swing (samples after R, linear interpolation)")
for p in P:
    s = scg(p, 0, 12); k = next(i for i in range(12) if s[i] < 0 <= s[i + 1] and s[i + 1] - s[i] > 0.9)
    print(p, f"{k - s[k] / (s[k + 1] - s[k]):.2f} samples = {8 * (k - s[k] / (s[k + 1] - s[k])):.0f} ms")
