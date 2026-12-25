"""Average layer-1 matches and layer-2 terms around the beat for made-up people (average beat replayed at some speed, + noise).
usage: parts2.py v10 E:1.3 E:1.45 C:1.3 ..."""
import importlib
import sys
import numpy as np
import torch
from common import *
from net import load

m = importlib.import_module(sys.argv[1])
w = m.build(list(P)); write(w); net = load("weights.npz")
names = [n for n in ("F", "S", "M", "F2", "S2", "G", "V", "M2") if hasattr(m, n)]
np.set_printoptions(precision=1, suppress=True, linewidth=200)
for a in sys.argv[2:]:
    p, s = a.split(":")
    x, r = made_up(p, speed=float(s))
    with torch.no_grad():
        _, h1, h2 = (v[0].numpy() for v in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
    print(f"\nmade-up {p} at speed {m.SPEED[p] * float(s):.2f}; layer-1 output, columns = 4..18 samples after R (a perfect hit is at 10)")
    for n in names:
        c = getattr(m, n)
        print(f"  {n:2s} {np.stack([h1[c, k + 4:k + 19] for k in r]).mean(0)}")
    for u in range(3):
        k2 = w["w2"][2 * u]
        part = lambda c, sign: np.convolve(h1[c], np.where(k2[c] * sign > 0, k2[c], 0)[::-1], "same")
        t = {f"+{n}": part(getattr(m, n), 1) for n in names if (k2[getattr(m, n)] > 0).any()}
        t |= {f"-{n}": part(getattr(m, n), -1) for n in names if (k2[getattr(m, n)] < 0).any()}
        t["quiet"] = part(m.POS, -1) + part(m.NEG, -1)
        tot = sum(t.values()) + w["b2"][2 * u]
        prof = np.stack([tot[k + 4:k + 19] for k in r]).mean(0); o = int(prof.argmax())
        print(f"  decision {u}: best at R{o - 6:+d}: total {prof[o]:+.1f} = " + "  ".join(f"{n} {np.mean([v[k + 4 + o] for k in r]):+.1f}" for n, v in t.items()))
