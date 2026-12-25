"""Look at the layer outputs that check_weights.py saved (first 2 minutes) for the left-out person of each run.
usage: look6_traces.py out.png start_second"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

d = np.load("practice.npz")
s0 = int(sys.argv[2]); n0, n1 = s0 * FS, (s0 + 14) * FS
fig, ax = plt.subplots(5, 1, figsize=(26, 26))
t = np.arange(n0, n1) / FS
for a, p in zip(ax, P):
    z = np.load(f"trace_{''.join(q for q in P if q != p)}.npz")
    x, e, r = d[f"{p}_scg"][n0:n1], d[f"{p}_ecg"][n0:n1], d[f"{p}_r"]
    y, h1, h2 = z[f"{p}_y"][n0:n1], z[f"{p}_h1"][:, n0:n1], z[f"{p}_h2"][:, n0:n1]
    a.plot(t, x / 2 - 4, "0.4", lw=1, label="vibration/2")
    a.plot(t, e / e.max() * 5, "r", lw=1, label="real ECG"); a.plot(t, y / y.max() * 5, "b", lw=1, label="output")
    for k, (c, col, nm) in enumerate(((0, "g", "F"), (2, "m", "S"), (4, "orange", "G"))):
        a.plot(t, h2[c] - 8 - 0 * k, col, lw=1.2, label=f"h2 {nm}")
    for c, col in ((0, "g"), (1, "m")):
        a.plot(t, h1[c] - 13, col, lw=1, ls="--")
    for k in r[(r >= n0) & (r < n1)]:
        a.axvline(k / FS, color="0.8", lw=0.8)
    a.set_title(f"{p} (built without {p})"); a.set_xlim(t[0], t[-1]); a.legend(loc="upper right", ncol=6)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=45)
