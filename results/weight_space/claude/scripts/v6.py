"""v6: v5 with a pickier fallback: normal swing counts more than the slow one, and a family hit switches it off on both sides. v5: v4 with
after it + quiet before it + dead time after a hit. The family filters are unchanged."""
import sys
import numpy as np
import torch
from common import *
from net import load

F, S, G, POS, NEG, F2, S2, GS = range(8)   # layer-1 channels; GS = the swing 1.5x slower
CAP = 1.0
LAG = np.arange(33) - 16


def swing(people, stretch, half):
    """average first swing lined up at its zero crossing, optionally slowed down; 2*half+1 samples centred on the crossing"""
    wide = np.mean([scg(p, CROSS[p] - 20, 41) for p in people], 0)
    return unit(np.interp(np.arange(-half, half + 1) / stretch, np.arange(-20, 21), wide))


def build(people):
    w = empty()
    for i, i2, fam in ((F, F2, FAST), (S, S2, SLOW)):
        if any(p in fam for p in people):
            w["w1"][i, 0] = unit(np.mean([scg(p, -6, 33) for p in people if p in fam], 0))    # R-48..R+208 ms, fires at R+10 samples
            w["w1"][i2, 0] = w["w1"][i, 0]
    w["w1"][G, 0, 0:13] = swing(people, 1, 6)            # crossing at tap 6 -> fires at crossing+10
    w["w1"][GS, 0, 0:19] = swing(people, 1.5, 9)         # crossing at tap 9 -> fires at crossing+7
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1        # |x| 16 samples ago
    w["b1"][[F, S, G, F2, S2, GS]] = -2.0, -2.0, -1.0, -3.2, -3.2, -1.0

    z = np.zeros((3, 8, 33))
    for c, own, other, gap in ((F, F2, S2, 4), (S, S2, F2, 6)):
        z[c, c, 16] = 1
        z[c, own, np.abs(LAG) >= gap] = -0.5           # a strong hit of the same filter nearby wins
        z[c, other, np.abs(LAG) >= 3] = -0.5           # so does a strong hit of the other family, unless they agree on the time
        z[c, [POS, NEG], 2:16] = -0.15                 # size of the vibration in R-160..R-56 ms
    z[S, S, [13, 14, 18, 19]] = -0.4                   # narrow the slow bump from ~5 to ~3 samples
    # fallback, fires at crossing+13; layer-1 lag k-16, vibration time k-32 relative to that
    z[G, G, 13], z[G, GS, 10] = 0.8, 0.3               # swing: normal speed counts most (the slow one also likes look-alikes)
    z[G, G, 0:10] = -0.35                              # dead time: a swing 4-13 samples earlier
    z[G, [POS, NEG], 15:33] = 0.14                     # burst: crossing-4 .. crossing+13 (true beat: about +3.8)
    z[G, [POS, NEG], 0:13] = -0.25                     # quiet: crossing-19 .. crossing-7 (true beat: about -1)
    z[G, [F, S], 0:25] = -0.3                          # off when a family filter fires from 128 ms before to 64 ms after ...
    z[G, [F2, S2], 0:25] = -0.6                        # ... surely off when it fires strongly
    bias = np.array([0, 0, -3.3])                      # with these weights parts.py numbers give: true beats 3.5-7.9, look-alikes up to 2.8
    shape = {c: np.mean([ecg(p, -38, 97) for p in people], 0) for c in (F, S)}                  # fires at R+10 -> draws R-38..R+58
    shape[G] = np.mean([ecg(p, dl + 13 - 48, 97) for p in people for dl in CROSS.values()], 0) # delay unknown: spread over all five
    for c in (F, S, G):
        w["w2"][2 * c], w["w2"][2 * c + 1] = z[c], z[c]
        w["b2"][2 * c], w["b2"][2 * c + 1] = bias[c], bias[c] - CAP
        w["w3"][0, 2 * c], w["w3"][0, 2 * c + 1] = shape[c][::-1], -shape[c][::-1]             # relu(z) - relu(z-cap) = equal heights
    return w


def bench(build, tests):
    """made-up signals only: where does the output peak relative to R, and which detectors fire near / away from the beats"""
    for used, judged in tests:
        write(build(list(used)))
        net = load("weights.npz")
        for p in judged:
            x, r = made_up(p)
            with torch.no_grad():
                y, h1, h2 = (a[0].numpy() for a in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
            pk = np.array([int(np.argmax(y[0, k - 12:k + 13])) - 12 for k in r])
            near = np.stack([h2[:6:2, k:k + 22].max(1) for k in r]); away = np.stack([h2[:6:2, k + 24:k + 90].max(1) for k in r])
            print(f"{''.join(used):5s} on made-up {p}: output peak minus R, samples 10/50/90%: {np.percentile(pk, [10, 50, 90]).round(0)}  F,S,G near beats {near.mean(0).round(1)}"
                  f"  away (mean of max) {away.mean(0).round(1)}")


if __name__ == "__main__":
    bench(build, [(P, P)] + LOPO + FAMILY)
    if "score" in sys.argv:
        report(FAMILY, build, "v6 leave-family-out: pickier fallback")
        report(LOPO, build, "v6 leave-one-out: pickier fallback")
