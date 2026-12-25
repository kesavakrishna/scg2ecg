"""If the beat is found by its first swing but the person's delay (R to swing) is unknown, which ECG shape should be drawn?
Upper limits from the marked R-peaks only: draw at (true R + person's swing time) a shape that assumes (a) the average delay,
(b) the spread of delays measured over the five people. No network."""
import numpy as np
from common import *

d = np.load("practice.npz")
r_of = lambda a, b: np.corrcoef(a, b)[0, 1]
delays = [CROSS[p] for p in P]
print("delays (samples)", delays)
for p in P:
    e, r = d[f"{p}_ecg"], d[f"{p}_r"]; r = r[(r > 100) & (r < len(e) - 100)]
    others = [q for q in P if q != p]
    out = []
    for name, ds in (("known", [CROSS[p]]), ("average delay 4", [4]), ("spread of all five", delays), ("spread of other four", [CROSS[q] for q in others])):
        shape = np.mean([np.mean([ecg(q, dl - 50, 120) for q in others], 0) for dl in ds], 0)      # shape[50] sits on the swing
        y = np.zeros(len(e))
        for k in r:
            y[k + CROSS[p] - 50:k + CROSS[p] + 70] += shape
        out.append(f"{name} {r_of(y, e):.2f}")
    print(p, "   ".join(out))
