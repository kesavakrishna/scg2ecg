"""v8: one heartbeat shape at three speeds (as v7), but the three speeds COMPETE: the best match suppresses the other two, because a
wrong speed fires 1-3 samples early or late. No separate fallback any more (the shared shape already fits an unseen family)."""
import sys
import numpy as np
import torch
from common import *
from net import load
from v7 import SPEED, shape_at

F, M, S, F2, M2, S2, POS, NEG = range(8)   # layer 1: shape at speed 1.0 / 1.3 / 1.7; the same three for strong matches only; |x| parts
SPEEDS = (1.0, 1.3, 1.7)
CAP = 1.0
LAG = np.arange(33) - 16
# how strongly a strong match at one speed (column F2, M2, S2) suppresses a hit of each speed (row F, M, S) within +-3 samples.
# Reasoned from bump sizes: a fast bump sums to ~3, a slow one to ~6-7, so the slow one needs less weight and is suppressed less.
RIVAL = np.array([[0, .5, .5], [.7, 0, .5], [.5, .35, 0]])


def build(people):
    w = empty()
    for c, s in enumerate(SPEEDS):
        w["w1"][c, 0] = w["w1"][c + 3, 0] = shape_at(people, s)     # fires at R+10 samples
        w["b1"][c], w["b1"][c + 3] = -2.0, -3.2
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1                   # |x| = relu(x) + relu(-x), 16 samples ago
    shape = np.mean([ecg(p, -38, 97) for p in people], 0)            # fires at R+10 -> draws R-38..R+58
    for c in range(3):
        z = np.zeros((8, 33))
        z[c, 16] = 1
        for o in range(3):
            z[o + 3, np.abs(LAG) >= 4] = -0.5                        # a strong match 32-128 ms away wins, whatever its speed
            z[o + 3, np.abs(LAG) <= 3] = -RIVAL[c, o]                # at (nearly) the same moment the better speed wins
        if c == S:
            z[c, [13, 14, 18, 19]] = -0.4                            # narrow the slow bump from ~5 to ~3 samples
        z[[POS, NEG], 2:16] = -0.15                                  # must be quiet in R-160..R-56 ms
        w["w2"][2 * c], w["w2"][2 * c + 1] = z, z
        w["b2"][2 * c + 1] = -CAP
        w["w3"][0, 2 * c], w["w3"][0, 2 * c + 1] = shape[::-1], -shape[::-1]     # relu(z) - relu(z-cap): beats of equal height
    return w


def bench(build, tests, speeds=(1.0,)):
    """made-up signals only. speeds: also make up people whose average beat is played slower (>1) or faster (<1), R fixed"""
    for used, judged in tests:
        write(build(list(used)))
        net = load("weights.npz")
        for p in judged:
            for s in speeds:
                x, r = made_up(p, speed=s)
                with torch.no_grad():
                    y, h1, h2 = (a[0].numpy() for a in net(torch.tensor(x, dtype=torch.float32)[None, None], inner=True))
                pk = np.array([int(np.argmax(y[0, k - 12:k + 13])) - 12 for k in r])
                h = h2[0:8:2] - h2[1:8:2]
                near = np.stack([h[:, k:k + 26].sum(1) for k in r]); away = np.stack([h[:, k + 26:k + 90].sum(1) for k in r])
                print(f"{''.join(used):5s} on made-up {p} at speed {SPEED[p] * s:.2f}: output peak minus R, samples 10/50/90%: {np.percentile(pk, [10, 50, 90]).round(0)}"
                      f"  drawn near beats {near.mean(0).round(1)}  away {away.mean(0).round(1)}")


if __name__ == "__main__":
    bench(build, LOPO + FAMILY)
    print("made-up in-between and extreme people")
    bench(build, [(P, "BCE")], (0.85, 1.15, 1.3, 1.45)); bench(build, [(P, "AD")], (1.15, 0.87, 0.76))
    if "score" in sys.argv:
        report(FAMILY, build, "v8 leave-family-out: three speeds compete")
        report(LOPO, build, "v8 leave-one-out: three speeds compete")
