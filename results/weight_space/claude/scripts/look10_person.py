"""Close look at one judged person in a saved run: vibration, ECG, output, layer-1 matches and layer-2 decisions.
usage: look10_person.py <people used> <person> <start s> <out.png>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

used, p, s0, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
d, z = np.load("practice.npz"), np.load(f"trace_{used}.npz")
fig, ax = plt.subplots(4, 1, figsize=(26, 24))
for a, s in zip(ax, range(s0, s0 + 48, 12)):
    n0, n1 = s * FS, (s + 12) * FS
    t = np.arange(n0, n1) / FS
    x, e = d[f"{p}_scg"][n0:n1], d[f"{p}_ecg"][n0:n1]
    y, h1, h2 = z[f"{p}_y"][n0:n1], z[f"{p}_h1"][:, n0:n1], z[f"{p}_h2"][:, n0:n1]
    a.plot(t, e / 6 * 4 + 6, "r", lw=1, label="real ECG"); a.plot(t, y / np.percentile(y, 99.5) * 4 + 6, "b", lw=1, label="output"); a.plot(t, x, "0.3", lw=1, label="vibration")
    for c, col, nm in ((0, "g", "fast"), (1, "m", "slow"), (2, "orange", "swing")):
        a.plot(t, h1[c] - 10, col, lw=1, ls="--", label=f"layer 1 {nm}"); a.plot(t, h2[2 * c] - 16, col, lw=1.3, label=f"layer 2 {nm}")
    for k in d[f"{p}_r"]:
        if n0 <= k < n1:
            a.axvline(k / FS, color="0.8", lw=0.8)
    a.set_xlim(t[0], t[-1]); a.grid(alpha=0.3); a.set_title(f"{p}, built from {used}")
ax[0].legend(ncol=9, loc="upper right")
plt.tight_layout(); plt.savefig(out, dpi=42)
