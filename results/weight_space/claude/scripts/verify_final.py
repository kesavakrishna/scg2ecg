"""Read-only check of the hand-over: weights.npz has the right shapes, is finite, equals the v14 design built from all five people; runs used."""
import csv
import numpy as np
from common import P
from net import SHAPES
from v14 import build

z, w = np.load("weights.npz"), build(list(P))
for k in SHAPES:
    assert z[k].shape == SHAPES[k] and np.isfinite(z[k]).all() and np.array_equal(z[k], np.asarray(w[k], np.float32)), k
print("weights.npz is the v14 design built from all five people; runs used:", len(list(csv.reader(open("runs.csv", encoding="utf-8")))) - 1)
