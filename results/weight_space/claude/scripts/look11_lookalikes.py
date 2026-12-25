"""How high do the shared shapes (built without the person) match that person's AVERAGE beat at the right moment, and at look-alike
moments over the whole beat? In the units layer 1 uses (x is about SD 1; own perfect match = 7-8). Averages only, no network."""
import numpy as np
from common import *
from v7 import shape_at

for used, judged in LOPO:
    p = judged
    print(f"{p} (shapes from {''.join(used)})")
    for s in (1.0, 1.3, 1.7):
        t = shape_at(used, s)
        lags = np.arange(-24, 66)
        m = np.array([t @ SCG[p][PRE - 6 + l:PRE + 27 + l] for l in lags])
        loc = [i for i in range(1, len(m) - 1) if m[i] >= m[i - 1] and m[i] > m[i + 1] and m[i] > 1.5]
        loc = sorted(loc, key=lambda i: -m[i])[:6]
        print(f"   speed {s}: " + "   ".join(f"{m[i]:.1f} @{lags[i]:+d}" for i in loc))
