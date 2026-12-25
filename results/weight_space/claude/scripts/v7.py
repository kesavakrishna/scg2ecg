"""v7: one heartbeat shape at three speeds. look9_speed.py showed that the slow family (A, D) is the fast family (B, C, E) played ~1.7x
slower with R fixed. So every person is first brought to a common speed, all are averaged, and the average is replayed at speeds
1.0, 1.3 and 1.7. All three filters fire at the same moment (R+80 ms), so they simply add up in one 'beat here' unit."""
import sys
import numpy as np
from common import *
from v6 import swing, bench

F, M, S, V, POS, NEG, G, GS = range(8)     # layer-1 channels: shape at speed 1.0 / 1.3 / 1.7, strong match at any speed, |x| parts, swings
SPEED = {"A": 1.7, "B": 1.0, "C": 1.0, "D": 1.7, "E": 1.0}
CAP = 1.0
LAG = np.arange(33) - 16


def shape_at(people, s):
    """the people's average vibration (equal weight each) brought to speed s, R-48..R+208 ms"""
    play = lambda p: np.interp(np.arange(-6, 27) * SPEED[p] / s, np.arange(-PRE, POST), SCG[p])
    return unit(np.mean([unit(play(p)) for p in people], 0))


def build(people):
    w = empty()
    for c, s in ((F, 1.0), (M, 1.3), (S, 1.7)):
        w["w1"][c, 0] = shape_at(people, s)              # fires at R+10 samples
    w["w1"][V, 0] = unit(w["w1"][[F, M, S], 0].sum(0))   # broad mix of the three: used only to say 'strong match here'
    w["w1"][G, 0, 0:13] = swing(people, 1, 6)            # first swing, crossing at tap 6 -> fires at crossing+10
    w["w1"][GS, 0, 0:19] = swing(people, 1.5, 9)         # 1.5x slower, crossing at tap 9 -> fires at crossing+7
    w["w1"][POS, 0, 0], w["w1"][NEG, 0, 0] = 1, -1        # |x| 16 samples ago
    w["b1"][[F, M, S, V, G, GS]] = -2.0, -2.0, -2.0, -2.5, -1.0, -1.0

    z = np.zeros((2, 8, 33))
    # beat unit, fires at R+10
    z[0, [F, M, S], 16] = 1                              # the three speeds add up
    for k in (13, 14, 18, 19):
        z[0, [F, M, S], k] = -0.4                        # keep only the top of the bump (+-1 sample)
    z[0, V, np.abs(LAG) >= 4] = -0.5                     # a strong match nearby (32-128 ms away) wins
    z[0, [POS, NEG], 2:16] = -0.15                       # must be quiet in R-160..R-56 ms
    # fallback for other wave shapes, fires at crossing+13 (as v6)
    z[1, G, 13], z[1, GS, 10] = 0.8, 0.3
    z[1, G, 0:10] = -0.35
    z[1, [POS, NEG], 15:33] = 0.14
    z[1, [POS, NEG], 0:13] = -0.25
    for c, g in ((F, 0.3), (M, 0.3), (S, 0.3), (V, 0.6)):
        z[1, c, 0:25] = -g                               # off when the beat unit has a match
    bias = np.array([0, -3.3])
    shape = [np.mean([ecg(p, -38, 97) for p in people], 0),                                       # draws R-38..R+58
             np.mean([ecg(p, dl + 13 - 48, 97) for p in people for dl in CROSS.values()], 0)]     # delay unknown: spread over all five
    for u in (0, 1):
        w["w2"][2 * u], w["w2"][2 * u + 1] = z[u], z[u]
        w["b2"][2 * u], w["b2"][2 * u + 1] = bias[u], bias[u] - CAP
        w["w3"][0, 2 * u], w["w3"][0, 2 * u + 1] = shape[u][::-1], -shape[u][::-1]
    return w


if __name__ == "__main__":
    print("average-beat match of the left-out person with the shapes made from the others: match @ lag (samples) for speeds 1.0, 1.3, 1.7")
    for used, judged in LOPO + FAMILY:
        for q in judged:
            row = []
            for s in (1.0, 1.3, 1.7):
                c = np.array([shape_at(used, s) @ unit(scg(q, -6 + l, 33)) for l in range(-6, 7)])
                row.append(f"{c.max():.2f} @{c.argmax() - 6:+d}")
            print(f"   {''.join(used):5s} -> {q}: " + "   ".join(row))
    bench(build, LOPO + FAMILY)
    if "score" in sys.argv:
        report(FAMILY, build, "v7 leave-family-out: one shape at three speeds")
        report(LOPO, build, "v7 leave-one-out: one shape at three speeds")
