"""Measure: is the slow family the fast family played more slowly? For each fast person p and slow person q, stretch p's average beat
in time by a factor s (keeping R fixed) and slide it along q's average beat. Prints match (1 = same shape) and lag at each s.
This measures a property of the average beats (their relative speed); it is not a test of network weights."""
import numpy as np
from common import *


def stretched(p, s, a=-6, n=33):
    """person p's average vibration played s times slower, R fixed, n samples from a samples after R"""
    return np.interp(np.arange(a, a + n) / s, np.arange(-PRE, POST), SCG[p])


def match(t, q):
    lags = np.arange(-6, 7)
    c = np.array([unit(t) @ unit(scg(q, -6 + l, 33)) for l in lags])
    return c.max(), lags[c.argmax()]


print("fast person stretched by s onto slow person: match @ lag (samples)")
S_ = (1.0, 1.2, 1.4, 1.6, 1.8)
for p in FAST:
    for q in SLOW:
        print(f"{p}->{q}  " + "   ".join(f"s={s}: {match(stretched(p, s), q)[0]:.2f} @{match(stretched(p, s), q)[1]:+d}" for s in S_))
print("slow person squeezed by 1/s onto fast person")
for q in SLOW:
    for p in FAST:
        print(f"{q}->{p}  " + "   ".join(f"s=1/{s}: {match(stretched(q, 1 / s), p)[0]:.2f} @{match(stretched(q, 1 / s), p)[1]:+d}" for s in S_))
print("within families, for comparison")
for a, b in (("B", "C"), ("B", "E"), ("C", "E"), ("A", "D")):
    print(f"{a}->{b}  " + "   ".join(f"s={s:.2f}: {match(stretched(a, s), b)[0]:.2f} @{match(stretched(a, s), b)[1]:+d}" for s in (1 / 1.2, 1, 1.2)))
print("average of the fast three, stretched, onto each slow person; average of the slow two, squeezed, onto each fast person")
for s in S_:
    f = np.mean([stretched(p, s) for p in FAST], 0); g = np.mean([stretched(q, 1 / s) for q in SLOW], 0)
    print(f"s={s}: " + "  ".join(f"F*{s}->{q} {match(f, q)[0]:.2f} @{match(f, q)[1]:+d}" for q in SLOW) + "   |   " + "  ".join(f"S/{s}->{p} {match(g, p)[0]:.2f} @{match(g, p)[1]:+d}" for p in FAST))
