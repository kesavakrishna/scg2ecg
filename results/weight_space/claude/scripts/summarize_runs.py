"""Reads runs.csv and lists, per version, the r of people who were NOT used to build the weights."""
import csv
import re
import numpy as np

out = {}
for row in csv.DictReader(open("runs.csv", encoding="utf-8")):
    why = row["why"]
    if m := re.search(r"\[built without (\w)\]", why):
        used = "ABCDE".replace(m[1], "")
    elif m := re.search(r"\[built from (\w+)\]", why):
        used = m[1]
    else:
        print("run", row["run"], why, row["mean_r"], [row[p] for p in "ABCDE"]); continue
    kind = "one person left out" if len(used) == 4 else "whole family left out"
    out.setdefault((why.split()[0].strip(":"), kind), {}).update({p: float(row[p]) for p in "ABCDE" if p not in used})
for (v, kind), r in out.items():
    print(f"{v:4s} {kind:22s} mean {np.mean(list(r.values())):.3f}   " + " ".join(f"{p} {r[p]:.3f}" for p in sorted(r)))
