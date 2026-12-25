"""v9: v6 with better shapes. The fast and slow filters are no longer the average of one family each, but the average of ALL people
brought to a common speed and replayed at speed 1.0 and 1.7 (see look9_speed.py). Everything else is as v6."""
import sys
import numpy as np
from common import *
from v6 import F, S, G, POS, NEG, F2, S2, GS, LAG, CAP
import v6
from v7 import shape_at
from v8 import bench


def build(people):
    w = v6.build(people)
    w["w1"][F, 0] = w["w1"][F2, 0] = shape_at(people, 1.0)
    w["w1"][S, 0] = w["w1"][S2, 0] = shape_at(people, 1.7)
    return w


if __name__ == "__main__":
    bench(build, LOPO + FAMILY)
    print("made-up in-between and extreme people")
    bench(build, [(P, "BCE")], (0.85, 1.15, 1.3, 1.45)); bench(build, [(P, "AD")], (1.15, 0.87, 0.76))
    if "score" in sys.argv:
        report(FAMILY, build, "v9 leave-family-out: shared shape at two speeds + fallback")
        report(LOPO, build, "v9 leave-one-out: shared shape at two speeds + fallback")
