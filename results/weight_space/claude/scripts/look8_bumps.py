"""From the layer outputs saved by check_weights.py (first 2 minutes, left-out person of each leave-one-out run):
average 'beat here' signal of each detector around R, its width, and how the drawn beat compares with the real one."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

d = np.load("practice.npz")
tests = [("".join(q for q in P if q != p), p) for p in P] + [("BCE", "A"), ("BCE", "D"), ("AD", "B"), ("AD", "C"), ("AD", "E")]
fig, ax = plt.subplots(2, 5, figsize=(28, 11))
for a, (used, p) in zip(ax.ravel(), tests):
    z = np.load(f"trace_{used}.npz"); n = z[f"{p}_y"].size
    r = d[f"{p}_r"]; r = r[(r > 60) & (r < n - 80)]
    t = np.arange(-50, 75) * 8
    cut = lambda s: np.stack([s[k - 50:k + 75] for k in r])
    h2, y, e = z[f"{p}_h2"], z[f"{p}_y"], d[f"{p}_ecg"][:n]
    b = {c: cut(h2[2 * i] - h2[2 * i + 1]) for i, c in enumerate("FSG")}
    amp = sum(v[:, 50:72].sum(1) for v in b.values())
    q = lambda v: " ".join(f"{u:.1f}" for u in v)
    print(f"{used:5s}->{p}: r over these 2 min {np.corrcoef(y, e)[0,1]:.3f} | drawn amount per beat 5,25,50,75,95%: {q(np.percentile(amp, [5,25,50,75,95]))}"
          f" | mean F {q(b['F'].mean(0)[56:68])} | S {q(b['S'].mean(0)[56:68])} | G {q(b['G'].mean(0)[56:68])}")
    me, my = cut(e).mean(0), cut(y).mean(0)
    a.plot(t, (me - np.median(me)) / me.std(), "r", label="real ECG (average)"); a.plot(t, (my - np.median(my)) / my.std(), "b", label="drawn (average)")
    for (c, v), col in zip(b.items(), ("g", "m", "orange")):
        a.plot(t, v.mean(0) * 2 - 4, col, label=f"detector {c}")
    a.set_title(f"built from {used}, judged on {p}"); a.grid(); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=48)
