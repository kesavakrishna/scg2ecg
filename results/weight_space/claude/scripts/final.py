"""Writes the final weights.npz: the design in v14.py, built from the average beats of all five practice people.
Checks that the file holds exactly those 3,169 numbers. Then: python check_weights.py "final weights" """
import numpy as np
from common import P, write
from net import SHAPES, load
from v14 import build

w = build(list(P))
write(w)
z = np.load("weights.npz")
load("weights.npz")                                   # shapes and finiteness are asserted here
assert all(np.array_equal(z[k], np.asarray(w[k], np.float32)) for k in SHAPES)
print("numbers:", sum(z[k].size for k in SHAPES), "  not zero:", sum(int((z[k] != 0).sum()) for k in SHAPES))
