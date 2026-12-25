"""Break the fallback's score into its parts at each candidate moment, on MADE-UP signals (average beat repeated + noise).
usage: parts.py v5   -> shows, per person, the average of every term at time offsets around the true swing"""
import importlib
import sys
import numpy as np
import torch
from common import *
from net import load

m = importlib.import_module(sys.argv[1])
names = {m.F: "F", m.S: "S", m.G: "swing", m.GS: "slowswing", m.F2: "F2", m.S2: "S2"}
for used, judged in [(P, P)] + FAMILY:
    w = m.build(list(used)); write(w); net = load("weights.npz")
    k2 = w["w2"][2 * m.G]; b = w["b2"][2 * m.G]
    for p in judged:
        x, r = made_up(p)
        with torch.no_grad():
            _, h1, _ = (a[0].numpy() for a in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
        part = lambda c, sel=slice(None): np.convolve(h1[c], np.where(np.isin(np.arange(33), np.arange(33)[sel]), k2[c], 0)[::-1], "same")
        vib = lambda sign: sum(np.convolve(h1[c], np.where(k2[c] * sign > 0, k2[c], 0)[::-1], "same") for c in (m.POS, m.NEG))
        pos = lambda c, sign: np.convolve(h1[c], np.where(k2[c] * sign > 0, k2[c], 0)[::-1], "same")
        terms = {"swing": pos(m.G, 1), "slow": pos(m.GS, 1), "burst": vib(1), "quiet": vib(-1), "dead": pos(m.G, -1) + pos(m.GS, -1),
                 "F,S off": sum(pos(c, -1) for c in (m.F, m.S, m.F2, m.S2)), "bias": np.full(len(x), b)}
        tot = sum(terms.values())
        fire = r + CROSS[p] + 13
        off = np.arange(-14, 75)
        prof = np.stack([tot[fire + o] for o in off]).mean(1)
        loc = [i for i in range(1, len(off) - 1) if prof[i] >= prof[i - 1] and prof[i] > prof[i + 1]]
        best = sorted(loc, key=lambda i: -prof[i])[:3]
        print(f"built from {''.join(used)}, made-up {p}")
        for o in sorted({0, *[int(off[i]) for i in best]}):
            print(f"   offset {o:+3d}: total {tot[fire + o].mean():+5.1f} = " + "  ".join(f"{n} {v[fire + o].mean():+.1f}" for n, v in terms.items()))
