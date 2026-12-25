"""v1: two matched filters (fast family, slow family), one threshold each, each detection draws the average ECG beat."""
import sys
import numpy as np
import torch
from common import *
from net import TinyNet, load


def build(people):
    w = empty()
    for i, fam in enumerate((FAST, SLOW)):
        w["w1"][i, 0] = unit(np.mean([scg(p, -6, 33) for p in people if p in fam], 0))   # sees R-48 ms .. R+208 ms, fires at R+80 ms
        w["b1"][i] = -3.2                                                                # ~0.42 of a perfect match (norms are 7.2-8.3)
        w["w2"][i, i, 16] = 1                                                            # pass on unchanged
        w["w3"][0, i] = np.mean([ecg(p, -38, 97) for p in people], 0)[::-1]              # draw R-304 ms .. R+464 ms
    return w


if __name__ == "__main__":
    write(build(list(P)))
    net = load("weights.npz")
    for p in P:                                    # self-check on a made-up signal: output peaks must sit on the R times
        x, r = made_up(p)
        with torch.no_grad():
            y, h1, h2 = (a[0].numpy() for a in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
        pk = [k - 10 + int(np.argmax(y[0, k - 10:k + 11])) - k for k in r]
        print(p, "made-up signal: output peak minus R (samples), median", np.median(pk), " fast/slow unit mean height", h1[:2].max(1).round(1))
    if "score" in sys.argv:
        leave_one_out(build, "v1: fast + slow matched filter, threshold 3.2, average ECG beat")
