"""v11: v10 with a middle speed that is suppressed less (its bar is already high). One shared heartbeat shape at three speeds + first-swing fallback; only clearly strong matches (>= 4.0) suppress others.

Layer 1 (h1 = relu(match - bar)); all shapes see R-48..R+208 ms and fire at R+80 ms:
  F, S    shared shape at speed 1.0 / 1.7, bar 2.0        F2, S2  the same, bar 4.0: 'clearly strong', used to suppress look-alikes
  M       shared shape at speed 1.3, bar 4.0 (on fast / slow people it only reaches 4.3-4.9, and there F2 / S2 suppress it)
  G       first swing (down-up around the zero crossing)   POS, NEG  the vibration itself, 128 ms late, split in + and - parts
Layer 2: 'beat here' decisions for F, S, M, G, each as relu(z) and relu(z-1), so that layer 3 can draw beats of equal height.
Layer 3: draws the average ECG beat at each decision."""
import sys
import numpy as np
from common import *

F, S, M, G, F2, S2, POS, NEG = range(8)
SPEED = {"A": 1.7, "B": 1.0, "C": 1.0, "D": 1.7, "E": 1.0}      # look9_speed.py: A, D play the same shape ~1.7x slower, R fixed
CAP = 1.0
LAG = np.arange(33) - 16
near, far = np.abs(LAG) <= 3, np.abs(LAG) >= 4
LAG_FAR = np.flatnonzero(np.abs(LAG) >= 5)


def shape_at(people, s):
    """the people's average vibration (equal weight each) brought to speed s, R-48..R+208 ms, length 1"""
    play = lambda p: np.interp(np.arange(-6, 27) * SPEED[p] / s, np.arange(-PRE, POST), SCG[p])
    return unit(np.mean([unit(play(p)) for p in people], 0))


def build(people):
    w = empty()
    for c, s, bar in ((F, 1.0, 2.0), (F2, 1.0, 4.0), (S, 1.7, 2.0), (S2, 1.7, 4.0), (M, 1.3, 4.0)):
        w["w1"][c, 0], w["b1"][c] = shape_at(people, s), -bar
    w["w1"][G, 0, 0:13] = unit(np.mean([scg(p, CROSS[p] - 6, 13) for p in people], 0))      # crossing at tap 6 -> fires at crossing+10
    w["b1"][G] = -1.0
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1

    z, bias = np.zeros((4, 8, 33)), np.array([0, 0, 0, -3.0])
    FF, SS, MM, GG = range(4)
    # the three speeds; fire at R+10 samples
    for u, c in ((FF, F), (SS, S), (MM, M)):
        z[u, c, 16] = 1
        z[u, [POS, NEG], 2:16] = -0.10 if u == SS else -0.15         # quiet before: R-160..R-56 ms (slow people are less quiet)
        for rival in (F2, S2, M):
            z[u, rival, far] = -0.8                                  # a clearly strong match 32-128 ms away wins
    z[FF, S2, near], z[FF, M, near] = -0.5, -0.3                     # nearly the same moment: the better speed wins
    z[SS, F2, near], z[SS, M, near] = -0.5, -0.3
    z[MM, F2, :], z[MM, S2, :] = -0.3, -0.3                          # the middle speed has a high bar already (parts2.py), so a lighter rule ...
    z[MM, [[F2], [S2]], [LAG_FAR]] = -0.8                            # ... and rivals only count as 'elsewhere' from 40 ms away
    z[MM, [POS, NEG], 2:16] = -0.10
    z[SS, S2, np.abs(LAG) <= 5] = 0                                  # a slow bump is wider: do not let it suppress itself
    z[SS, S, [13, 14, 18, 19]] = -0.3                                # keep only its top (+-1 sample)
    z[MM, M, 16] = 1.5
    # fallback; fires at crossing+13; vibration time = k-32 relative to that
    z[GG, G, 13] = 0.8                                               # first swing ...
    z[GG, G, 0:10] = -0.35                                           # ... not 4-13 samples after another swing (dead time)
    z[GG, [POS, NEG], 15:33] = 0.14                                  # a burst from crossing-4 to crossing+13 (true beat: +3 to +3.7)
    z[GG, [POS, NEG], 0:13] = -0.25                                  # quiet from crossing-19 to crossing-7 (true beat: -1 to -2)
    for c, g in ((F, .3), (S, .3), (F2, .6), (S2, .6), (M, .6)):
        z[GG, c, 0:25] = -g                                          # off when any speed matches from 128 ms before to 64 ms after

    ecg_r = np.mean([ecg(p, -38, 97) for p in people], 0)            # fires at R+10 -> draws R-304..R+464 ms
    ecg_g = np.mean([ecg(p, dl + 13 - 48, 97) for p in people for dl in CROSS.values()], 0)   # delay unknown: spread over all five
    for u, shape in ((FF, ecg_r), (SS, ecg_r), (MM, ecg_r), (GG, ecg_g)):
        w["w2"][2 * u], w["w2"][2 * u + 1] = z[u], z[u]
        w["b2"][2 * u], w["b2"][2 * u + 1] = bias[u], bias[u] - CAP
        w["w3"][0, 2 * u], w["w3"][0, 2 * u + 1] = shape[::-1], -shape[::-1]
    return w


if __name__ == "__main__":
    from v8 import bench
    print("drawn amounts are listed as fast, slow, middle, fallback")
    bench(build, LOPO + FAMILY)
    print("made-up in-between and extreme people")
    bench(build, [(P, "BCE")], (0.85, 1.15, 1.3, 1.45)); bench(build, [(P, "AD")], (1.15, 0.87, 0.76))
    if "score" in sys.argv:
        report(FAMILY, build, "v11 leave-family-out: three speeds, only clearly strong matches suppress")
        report(LOPO, build, "v11 leave-one-out: three speeds, only clearly strong matches suppress")
