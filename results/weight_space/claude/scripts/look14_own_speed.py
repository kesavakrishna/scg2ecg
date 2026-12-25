"""Measure each person's own playing speed: the average of the OTHER four people's vibration beats (brought to speed 1 with the rough
speeds 1.0 / 1.7) is replayed at speed s with R fixed; the person's speed is where it fits their average beat best WITHOUT any shift.
Compares average vibration beats with each other; the ECG shape and the network play no part. Then stress tests on made-up signals."""
import sys
import numpy as np
import torch
from common import *
from net import load
import v14

speeds = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1])
print("match without shift, for speeds", speeds)
for p in P:
    m = np.array([v14.shape_at([q for q in P if q != p], s) @ unit(scg(p, -6, 33)) for s in speeds])
    print(p, m.round(2), " best about", speeds[m.argmax()])

print("\nstress tests on made-up signals (v14 built from all five): hits = output peak within 100 ms of R; false = other output peaks per beat")
from scipy.signal import find_peaks
write(v14.build(list(P))); net = load("weights.npz")
for name, kw in (("normal", {}), ("heart rate 94", {"rr": 80}), ("heart rate 107", {"rr": 70}), ("2nd sound x1.5", {"second": 1.5}), ("2nd sound x2", {"second": 2.0}), ("more noise 0.8", {"noise": 0.8})):
    row = []
    for p in P:
        x, r = made_up(p, **kw)
        x = x / x[r[0] - 100:r[-1] + 100].std()
        with torch.no_grad():
            y = net(torch.tensor(x, dtype=torch.float32)[None, None])[0, 0].numpy()
        pk = find_peaks(y, height=0.5 * np.percentile(y, 99), distance=25)[0]
        hit = np.mean([np.abs(pk - k).min() <= 12 for k in r]); false = np.mean([np.abs(r - k).min() > 12 for k in pk]) * len(pk) / len(r)
        row.append(f"{p} {hit:.2f}/{false:.2f}")
    print(f"   {name:16s}" + "   ".join(row))
