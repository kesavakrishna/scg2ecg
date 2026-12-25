"""v4: v3 with (1) only STRONG matches suppress their neighbours (two extra layer-1 channels with a high threshold),
(2) narrower slow-family bumps, (3) a dead time in the fallback so it does not fire again on the second swing."""
import sys
import numpy as np
import torch
from common import *
from net import load

F, S, G, POS, NEG, F2, S2 = range(7)      # layer-1 channels; F2, S2 = the same filters as F, S but only for strong matches
CAP = 1.0
LAG = np.arange(33) - 16


def build(people):
    w = empty()
    for i, i2, fam in ((F, F2, FAST), (S, S2, SLOW)):
        if any(p in fam for p in people):
            w["w1"][i, 0] = unit(np.mean([scg(p, -6, 33) for p in people if p in fam], 0))    # R-48..R+208 ms, fires at R+10 samples
            w["w1"][i2, 0] = w["w1"][i, 0]
    w["w1"][G, 0, 3:16] = unit(np.mean([scg(p, CROSS[p] - 6, 13) for p in people], 0))        # first swing, fires at crossing+7
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1                                             # |x| 16 samples ago
    w["b1"][[F, S, G, F2, S2]] = -2.0, -2.0, -1.0, -3.2, -3.2

    z = np.zeros((3, 8, 33))
    for c, own, other, gap in ((F, F2, S2, 4), (S, S2, F2, 6)):
        z[c, c, 16] = 1
        z[c, own, np.abs(LAG) >= gap] = -0.5           # a strong hit of the same filter nearby wins
        z[c, other, np.abs(LAG) >= 3] = -0.5           # so does a strong hit of the other family, unless they agree on the time
        z[c, [POS, NEG], 2:16] = -0.15                 # size of the vibration in R-160..R-56 ms
    z[S, S, [13, 14, 18, 19]] = -0.4                   # narrow the slow bump from ~5 to ~3 samples
    z[G, G, 16] = 1
    z[G, G, (LAG <= -4) & (LAG >= -10)] = -0.25        # dead time: not again on the second swing
    z[G, [POS, NEG], 8:19] = -0.4                      # size in crossing-17..crossing-7 samples
    z[G, [F, S], 8:25] = -0.3                          # off when a family filter fires within +-64 ms ...
    z[G, [F2, S2], 8:25] = -0.6                        # ... surely off when it fires strongly
    shape = {c: np.mean([ecg(p, -38, 97) for p in people], 0) for c in (F, S)}                 # fires at R+10 -> draws R-38..R+58
    shape[G] = np.mean([ecg(p, dl + 7 - 48, 97) for p in people for dl in CROSS.values()], 0) # delay unknown: spread over all five
    for c in (F, S, G):
        w["w2"][2 * c], w["w2"][2 * c + 1] = z[c], z[c]
        w["b2"][2 * c + 1] = -CAP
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
        print(p, "made-up signal: output peak minus R, median", np.median(pk), "| h2 near beats F,S,G", at[:6:2].round(1), "| h2 anywhere else (max)",
              np.max(np.stack([h2[:6:2, k + 24:k + 90].max(1) for k in r]), 0).round(1))
    if "score" in sys.argv:
        report(LOPO, build, "v4 leave-one-out: only strong matches suppress, narrower slow bump, dead time in fallback")
        report(FAMILY, build, "v4 leave-family-out")
