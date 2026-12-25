"""Measure basic facts about the practice recordings: length, beat rate, average beats (SCG and ECG around the R-peak),
beat-to-beat spread, spectra. Plots to look1_*.png. No network involved."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

FS = 125
d = np.load("practice.npz")
print({k: (v.shape, v.dtype) for k, v in d.items()})
PRE, POST = 50, 110
tt = np.arange(-PRE, POST) * 8

fig, ax = plt.subplots(5, 3, figsize=(20, 22))
for i, p in enumerate("ABCDE"):
    x, e, r = d[f"{p}_scg"], d[f"{p}_ecg"], d[f"{p}_r"]
    rr = np.diff(r) * 8
    good = r[(r > PRE) & (r < len(x) - POST)]
    X = np.stack([x[k - PRE:k + POST] for k in good])
    E = np.stack([e[k - PRE:k + POST] for k in good])
    mx, me = X.mean(0), E.mean(0)
    print(f"{p}: {len(x)/FS/60:.1f} min, {len(r)} beats, RR median {np.median(rr):.0f} ms (5-95%: {np.percentile(rr,5):.0f}-{np.percentile(rr,95):.0f}), "
          f"scg sd {x.std():.2f} max|x| {np.abs(x).max():.1f}, ecg sd {e.std():.2f} mean {e.mean():.3f}, R height {me.max():.2f}, "
          f"scg average-beat rms {mx.std():.2f}, share of ecg window variance held by average beat {1-((E-me)**2).mean()/((E-E.mean())**2).mean():.2f}")
    a = ax[i, 0]
    a.plot(tt, np.percentile(X, [10, 25, 75, 90], axis=0).T, color="0.75", lw=1)
    a.plot(tt, mx, "b", lw=2); a.set_title(f"{p}: SCG around R (mean, 10/25/75/90%)"); a.grid(); a.set_xticks(range(-400, 900, 100))
    a = ax[i, 1]
    a.plot(tt, np.percentile(E, [10, 90], axis=0).T, color="0.75", lw=1)
    a.plot(tt, me, "r", lw=2); a.set_title(f"{p}: ECG around R"); a.grid(); a.set_xticks(range(-400, 900, 100))
    f, P = welch(x, FS, nperseg=1024)
    ax[i, 2].semilogy(f, P, "b", label="scg"); f, P = welch(e, FS, nperseg=1024); ax[i, 2].semilogy(f, P, "r", label="ecg")
    ax[i, 2].set_xlim(0, 45); ax[i, 2].set_ylim(1e-5, 1); ax[i, 2].grid(); ax[i, 2].legend()
plt.tight_layout(); plt.savefig("look1_average_beats.png", dpi=55)

fig, ax = plt.subplots(10, 1, figsize=(22, 28))
for i, p in enumerate("ABCDE"):
    x, e, r = d[f"{p}_scg"], d[f"{p}_ecg"], d[f"{p}_r"]
    for j, s in enumerate((60, 1500)):
        a = ax[2 * i + j]; n0, n1 = s * FS, (s + 10) * FS
        t = np.arange(n0, n1) / FS
        a.plot(t, x[n0:n1], "b", lw=1); a.plot(t, e[n0:n1] * 0.7 + 7, "r", lw=1)
        for k in r[(r >= n0) & (r < n1)]:
            a.axvline(k / FS, color="0.7", lw=0.8)
        a.set_title(f"{p} from {s}s"); a.set_xlim(t[0], t[-1])
plt.tight_layout(); plt.savefig("look1_raw.png", dpi=50)
