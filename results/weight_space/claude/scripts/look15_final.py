"""Final weights: output against the real ECG, from the 2 minutes check_weights.py saved in last_run.npz; and what each filter looks like."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from v14 import F, S, M, G

d, z, w = np.load("practice.npz"), np.load("last_run.npz"), np.load("weights.npz")
fig, ax = plt.subplots(6, 1, figsize=(24, 24))
t = np.arange(90 * FS, 104 * FS)
for a, p in zip(ax, P):
    e, y = d[f"{p}_ecg"][t], z[f"{p}_y"][t]
    a.plot(t / FS, e, "r", lw=1.2, label="real ECG"); a.plot(t / FS, y / z[f"{p}_y"].std(), "b", lw=1.2, label="network"); a.set_title(p); a.legend(loc="upper right"); a.set_xlim(90, 104)
ms = (np.arange(33) - 6) * 8
for c, n in ((F, "fast shape"), (M, "middle shape"), (S, "slow shape")):
    ax[5].plot(ms, w["w1"][c, 0], ".-", label=n)
ax[5].plot((np.arange(13) - 6 + 3) * 8, w["w1"][G, 0, :13], "k--", label="first swing (fallback)"); ax[5].legend(); ax[5].grid(); ax[5].set_xlabel("ms after the R-peak")
plt.tight_layout(); plt.savefig("look15_final.png", dpi=48)
