"""v12: v11 with a stricter slow filter (quiet test back to 0.15, plus 'a burst must follow') and a higher bar for the middle speed.

Layer 1 (h1 = relu(match - bar)); all shapes see R-48..R+208 ms and fire at R+80 ms:
  F, S    shared shape at speed 1.0 / 1.7, bar 2.0        F2, S2  the same, bar 4.0: 'clearly strong', used to suppress look-alikes
  M       shared shape at speed 1.3, bar 4.4 (on fast / slow people it only reaches 4.3-4.9, and there F2 / S2 suppress it)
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
near, far, farther = np.abs(LAG) <= 3, np.abs(LAG) >= 4, np.abs(LAG) >= 5


def shape_at(people, s):
    """the people's average vibration (equal weight each) brought to speed s, R-48..R+208 ms, length 1"""
    play = lambda p: np.interp(np.arange(-6, 27) * SPEED[p] / s, np.arange(-PRE, POST), SCG[p])
    return unit(np.mean([unit(play(p)) for p in people], 0))


def build(people):
    w = empty()
    for c, s, bar in ((F, 1.0, 2.0), (F2, 1.0, 4.0), (S, 1.7, 2.0), (S2, 1.7, 4.0), (M, 1.3, 4.4)):
        w["w1"][c, 0], w["b1"][c] = shape_at(people, s), -bar
    w["w1"][G, 0, 0:13] = unit(np.mean([scg(p, CROSS[p] - 6, 13) for p in people], 0))      # crossing at tap 6 -> fires at crossing+10
    w["b1"][G] = -1.0
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1

    FF, SS, MM, GG = range(4)
    z, bias = np.zeros((4, 8, 33)), np.array([0, -1.0, 0, -3.0])
    # --- the three speeds; fire at R+10 samples; vibration time = R + k - 22
    z[FF, F, 16], z[SS, S, 16], z[MM, M, 16] = 1, 1, 1.5
    z[SS, S, [13, 14, 18, 19]] = -0.3                                # slow bumps are wide: keep only the top (+-1 sample)
    z[FF, [POS, NEG], 2:16] = -0.15                                  # quiet before: R-160..R-56 ms
    z[SS, [POS, NEG], 2:16] = -0.15
    z[MM, [POS, NEG], 2:16] = -0.10
    z[SS, [POS, NEG], 22:33] = 0.08                                  # a burst follows: R..R+80 ms (true beat +1.1..+1.5, 2nd heart sound +0.7)
    for rival in (F2, S2, M):
        z[FF, rival, far] = z[SS, rival, far] = z[MM, rival, farther] = -0.8        # a clearly strong match elsewhere within 128 ms wins
    z[SS, S2, np.abs(LAG) <= 5] = 0                                  # ... but a wide slow bump must not suppress itself
    z[FF, S2, near], z[FF, M, near] = -0.5, -0.3                     # nearly the same moment: the better speed wins
    z[SS, F2, near], z[SS, M, near] = -0.5, -0.3
    z[MM, F2, ~farther], z[MM, S2, ~farther] = -0.35, -0.35          # (the middle speed has a high bar already)
    # --- fallback; fires at crossing+13; vibration time = crossing + k - 19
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
    print("made-up in-between and extreme people; drawn amounts are listed as fast, slow, middle, fallback")
    bench(build, [(P, "BCE")], (1.0, 1.15, 1.3, 1.45)); bench(build, [(P, "AD")], (1.0, 1.15, 0.87, 0.76))
    if "score" in sys.argv:
        report(LOPO, build, "v12 leave-one-out: stricter slow filter, higher bar for the middle speed")
    if "family" in sys.argv:
        report(FAMILY, build, "v12 leave-family-out")
