"""v3: v2 + local competition in layer 2 (strongest candidate within +-128 ms wins) + fallback ECG spread over the delays of all five people
(first swing after a quiet period) that is switched off when a family filter fires."""
import sys
import numpy as np
import torch
from common import *
from net import load

F, S, G, POS, NEG = 0, 1, 2, 3, 4         # layer-1 channels
CAP, RHO = 1.0, 0.25

LAG = np.arange(33) - 16


def build(people):
    w = empty()
    for i, fam in ((F, FAST), (S, SLOW)):
        if any(p in fam for p in people):
            w["w1"][i, 0] = unit(np.mean([scg(p, -6, 33) for p in people if p in fam], 0))    # R-48..R+208 ms, fires at R+10 samples
    # first swing: average of the people lined up at its zero crossing c, samples c-6..c+6, placed so that it fires at c+7
    w["w1"][G, 0, 3:16] = unit(np.mean([scg(p, CROSS[p] - 6, 13) for p in people], 0))
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1                                             # |x| = relu(x) + relu(-x), 16 samples ago
    w["b1"][[F, S]] = -2.0

    z, q = np.zeros((3, 8, 33)), 0.15
    for c in (F, S):
        z[c, c, 16] = 1
        z[c, c, np.abs(LAG) >= (4 if c == F else 6)] = -RHO     # a stronger hit of the same filter nearby wins (S bumps are wider)
        z[c, S + F - c, np.abs(LAG) >= 3] = -RHO                # so does a hit of the other family, unless they agree on the time
        z[c, [POS, NEG], 2:16] = -q                    # size of the vibration in R-160..R-56 ms (true beat: costs ~0.6)
    z[G, G, 16] = 1
    z[G, [POS, NEG], 8:19] = -0.4                      # size in crossing-17..crossing-7 samples (true beat: costs ~1.3)
    z[G, [F, S], 8:25] = -0.6                          # off when a family filter fires within +-64 ms
    bias = np.array([0, 0, -0.7])
    shape = {c: np.mean([ecg(p, -38, 97) for p in people], 0) for c in (F, S)}                 # fires at R+10 -> draws R-38..R+58
    # the fallback fires at crossing+7 but does not know the person's delay: average over the delays of all five practice people
    shape[G] = np.mean([ecg(p, dl + 7 - 48, 97) for p in people for dl in CROSS.values()], 0)
    for c in (F, S, G):
        w["w2"][2 * c], w["w2"][2 * c + 1] = z[c], z[c]
        w["b2"][2 * c], w["b2"][2 * c + 1] = bias[c], bias[c] - CAP
        w["w3"][0, 2 * c], w["w3"][0, 2 * c + 1] = shape[c][::-1], -shape[c][::-1]             # relu(z) - relu(z-cap) = equal heights
    return w


if __name__ == "__main__":
    write(build(list(P)))
    net = load("weights.npz")
    for p in P:                                    # self-check on a made-up signal
        x, r = made_up(p)
        with torch.no_grad():
            y, h1, h2 = (a[0].numpy() for a in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
        pk = [k - 10 + int(np.argmax(y[0, k - 10:k + 11])) - k for k in r]
        at = np.stack([h2[:, k + 2:k + 20].max(1) for k in r]).mean(0)
        print(p, "made-up signal: output peak minus R, median", np.median(pk), "| h2 near beats F,S,G", at[::2].round(1), "| h2 anywhere else (max)",
              np.max(np.stack([h2[::2, k + 24:k + 90].max(1) for k in r]), 0).round(1))
    if "score" in sys.argv:
        report(LOPO, build, "v3 leave-one-out: + local competition, cap 1.0, fallback spread over all delays")
        report(FAMILY, build, "v3 leave-family-out")
