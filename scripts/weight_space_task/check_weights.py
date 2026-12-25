"""One scored run of weights.npz on the practice people. At most 100 runs in total.

    python check_weights.py "why I am making this run"

Prints one line per practice person and adds the run to runs.csv. Saves the first 2 minutes of the output and of every
layer to last_run.npz (A_y, A_h1, A_h2, ... for persons A-E), to look at.

r             the score: Pearson correlation of the output with the real ECG over the whole recording
best shift    the shift of the output (ms, positive = the output comes too late) that would give the highest r, and that r
beats         peaks in the output (above half its 99th percentile, at least 0.4 s apart) / real beats
hit           share of real beats with an output peak within 100 ms
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks

from net import load

HERE, LIMIT, FS = Path(__file__).parent, 100, 125


def r_of(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0


def main():
    assert len(sys.argv) == 2 and len(sys.argv[1]) > 10, 'say why: python check_weights.py "why I am making this run"'
    log = HERE / "runs.csv"
    done = max(0, len(list(csv.reader(open(log, encoding="utf-8")))) - 1) if log.exists() else 0
    if done >= LIMIT:
        sys.exit(f"All {LIMIT} runs are used up.")
    net, d, keep, rs = load(HERE / "weights.npz"), np.load(HERE / "practice.npz"), {}, []
    print("person      r   best shift   beats    hit")
    for p in "ABCDE":
        x, t, marks = d[f"{p}_scg"], d[f"{p}_ecg"], d[f"{p}_r"]
        with torch.no_grad():
            y, h1, h2 = (a[0].numpy() for a in net(torch.from_numpy(x)[None, None], inner=True))
        y = y[0]
        rs.append(r_of(y, t))
        L = 25
        shifted = [r_of(y[L + k:len(y) - L + k], t[L:len(t) - L]) for k in range(-L, L + 1)]
        k = int(np.argmax(shifted))
        pk = find_peaks(y, height=0.5 * np.percentile(y, 99) if y.std() > 1e-9 else np.inf, distance=int(0.4 * FS))[0]
        near = np.abs(pk[np.clip(np.searchsorted(pk, marks)[:, None] + [-1, 0], 0, len(pk) - 1)] - marks[:, None]).min(1) if len(pk) else np.full(len(marks), 999)
        print(f"{p}      {rs[-1]:+.3f}   {(k - L) * 8:+4d} ms ({shifted[k]:+.3f})   {len(pk) / len(marks):.2f}   {(near <= 0.1 * FS).mean():.2f}")
        n = 120 * FS
        keep.update({f"{p}_y": y[:n], f"{p}_h1": h1[:, :n], f"{p}_h2": h2[:, :n]})
    np.savez(HERE / "last_run.npz", **keep)
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "time", "why", "mean_r", *"ABCDE"])
        w.writerow([done + 1, time.strftime("%H:%M:%S"), sys.argv[1], f"{np.mean(rs):.4f}", *(f"{r:.4f}" for r in rs)])
    print(f"mean   {np.mean(rs):+.3f}      run {done + 1} of {LIMIT}")


if __name__ == "__main__":
    main()
