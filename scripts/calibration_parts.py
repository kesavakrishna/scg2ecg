"""Where does calibration change the U-Net, and is calibrating a small part of it enough?

Fine-tuning on 10 s of a new person's ECG updates all 1.9M parameters. If the person-specific part sits in one place,
updating only that would be lighter and might overfit a 3 s clip less. Development people as unseen people (fold
models), 3 seeds, 100 steps, same clips and 'late' test part as scripts/cheap_calibration.py. Score: Pearson r.

Plan, fixed before running:
  1 look   the published 10 s calibration (everything, lr 1e-4). Per block, from input to output: how much its weights
           change; r of the original model with only this block's calibrated weights put in ('only'); r of the
           calibrated model with this block put back to the original ('undone').
  2 test   calibrate only one part (PARTS) on 3 s or 10 s. Every part, 'all' included, gets the learning rate that
           does best on the fold's 2 tune people (LRS, seed 0): at one common rate small parts would barely move.
  A part is 'enough' if its mean r is within 0.01 of calibrating everything.

Writes results/calibration_parts/{blocks.csv, lr.csv, parts.csv, summary.md}. Resumable per person.
Run from the repo root:  .venv\\Scripts\\python -m scripts.calibration_parts
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from scg2ecg.metrics import pearson
from scg2ecg.models import UNet1d
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits, segments
from scg2ecg.windows import load_segments, stitch_predict

from .calibration import calib_segment, load_unet
from .cheap_calibration import finetune_on
from .simple_models import DEV, FS, LEN, SEEDS

OUT = RESULTS / "calibration_parts"
CALIB_S = (3, 10)
LRS = (1e-4, 1e-3, 1e-2)


def block(name: str) -> str:
    """Block of a parameter: a down- or upsampling layer belongs to the encoder or decoder block it feeds."""
    p = name.split(".")
    return p[0] if p[0] in ("inc", "out") else {"down": "enc", "up": "dec"}.get(p[0], p[0]) + p[1]


BLOCKS = ["inc", "enc0", "enc1", "enc2", "enc3", "dec0", "dec1", "dec2", "dec3", "out"]
PARTS = {
    "all": lambda n: True,
    "encoder": lambda n: block(n)[:3] in ("inc", "enc"),
    "decoder": lambda n: block(n)[:3] in ("dec", "out"),
    "norm layers": lambda n: ".net.1." in n or ".net.4." in n,  # GroupNorm scale and offset of every channel
    "first block": lambda n: block(n) == "inc",
    "last block": lambda n: block(n) in ("dec3", "out"),
    "output layer": lambda n: block(n) == "out",  # reweights the 16 final feature signals
}


def size(part) -> int:
    return sum(p.numel() for n, p in UNet1d().named_parameters() if part(n))


def data(s):
    return load_segments(segments(s, FS)["late"], FS), load_segments([calib_segment(s, max(CALIB_S))], FS)[0]


def r_of(m, test) -> float:
    return pearson(np.concatenate([t["y"] for t in test]),
                   np.concatenate([stitch_predict(m, t["x"], LEN, DEV) for t in test]))


def calibrate(m, clip, c, seed, lr=1e-4, part=None):
    return finetune_on(m, clip["x"][:c * FS], clip["y"][:c * FS], seed, lr=lr, part=part)


def mixed(a, b, take_b):
    """Copy of model a with the parameters named by take_b taken from model b."""
    m, sb = copy.deepcopy(a), b.state_dict()
    m.load_state_dict({n: sb[n] if take_b(n) else v for n, v in a.state_dict().items()})
    return m


def saved(name):
    return pd.read_csv(OUT / name).to_dict("records") if (OUT / name).exists() else []


def run(sp):
    lr_rows, block_rows, part_rows = saved("lr.csv"), saved("blocks.csv"), saved("parts.csv")
    for k, fold in enumerate(sp["folds"]):
        for s in fold["tune"]:
            if any((r["fold"], r["subject"]) == (k, s) for r in lr_rows):
                continue
            t0, (test, clip), m = time.time(), data(s), load_unet(k, 0)
            lr_rows += [{"fold": k, "subject": s, "part": p, "calib_s": c, "lr": lr,
                         "r": r_of(calibrate(m, clip, c, 0, lr, PARTS[p]), test)}
                        for p in PARTS for c in CALIB_S for lr in LRS]
            pd.DataFrame(lr_rows).to_csv(OUT / "lr.csv", index=False)
            print(f"fold {k} learning rates, subject {s} ({time.time() - t0:.0f}s)", flush=True)
        t = pd.DataFrame(lr_rows).query("fold == @k")
        best = t.groupby(["part", "calib_s", "lr"]).r.mean().unstack().idxmax(axis=1)
        for s in fold["test"]:
            if any(r["subject"] == s for r in part_rows):
                continue
            t0, (test, clip) = time.time(), data(s)
            new_b, new_p = [], []
            for seed in SEEDS:
                m = load_unet(k, seed)
                full, base = calibrate(m, clip, 10, seed), {"fold": k, "subject": s, "seed": seed}
                ref = {**base, "r_none": r_of(m, test), "r_full": r_of(full, test)}
                pa, pb = dict(m.named_parameters()), dict(full.named_parameters())
                for b in BLOCKS:
                    inside = lambda n: block(n) == b
                    names = [n for n in pa if inside(n)]
                    moved = torch.cat([(pb[n] - pa[n]).flatten() for n in names]).norm()
                    new_b.append({**ref, "block": b,
                                  "weight_change": float(moved / torch.cat([pa[n].flatten() for n in names]).norm()),
                                  "r_only": r_of(mixed(m, full, inside), test),
                                  "r_undone": r_of(mixed(full, m, inside), test)})
                new_p += [{**base, "part": p, "calib_s": c, "lr": best[p, c],
                           "r": r_of(calibrate(m, clip, c, seed, best[p, c], PARTS[p]), test)}
                          for p in PARTS for c in CALIB_S]
            block_rows, part_rows = block_rows + new_b, part_rows + new_p
            pd.DataFrame(block_rows).to_csv(OUT / "blocks.csv", index=False)
            pd.DataFrame(part_rows).to_csv(OUT / "parts.csv", index=False)  # last: a person counts as done once here
            print(f"fold {k} subject {s} ({time.time() - t0:.0f}s)", flush=True)


def summarize():
    b, p = pd.read_csv(OUT / "blocks.csv").drop_duplicates(["subject", "seed", "block"]), pd.read_csv(OUT / "parts.csv")
    n = p.subject.nunique()
    per = b.groupby(["block", "subject"])[["weight_change", "r_only", "r_undone"]].mean().groupby("block").mean()
    per.insert(0, "parameters", [size(lambda x: block(x) == i) for i in per.index])
    ref = b.groupby("subject")[["r_none", "r_full"]].mean().mean()
    pp = p.groupby(["part", "calib_s", "subject"]).r.mean().unstack("subject")
    rows = []
    for name, part in PARTS.items():
        row = {"calibrated part": name, "parameters": size(part)}
        for c in CALIB_S:
            d = pp.loc[(name, c)] - pp.loc[("all", c)]
            row |= {f"r, {c} s": pp.loc[(name, c)].mean(), f"minus all, {c} s": d.mean(), f"better for, {c} s": int((d > 0).sum()),
                    f"p, {c} s": wilcoxon(d).pvalue if d.any() else np.nan}
        rows.append(row)
    lrs = p.groupby(["part", "calib_s"]).lr.agg(lambda v: ", ".join(f"{x:g}" for x in sorted(v.unique()))).unstack()
    lines = ["# Where calibration changes the U-Net (generated by scripts/calibration_parts.py)", "",
             f"{n} development people as unseen people, 3 seeds, 100 steps. Per person first, then averaged.", "",
             "## One block at a time, 10 s calibration (input to output)", "",
             f"No calibration: r = {ref.r_none:.3f}. Everything calibrated: r = {ref.r_full:.3f}.", "",
             per.reindex(BLOCKS).round(3).to_markdown(), "",
             "weight_change: size of the change / size of the weights. r_only: original model with only this block "
             "calibrated. r_undone: calibrated model with this block put back.", "",
             "## Calibrating only one part", "", pd.DataFrame(rows).round(3).to_markdown(index=False), "",
             "Learning rates chosen on the tune people (per fold):", "", lrs.reindex(list(PARTS)).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in UNet1d().named_parameters()]
    assert {block(n) for n in names} == set(BLOCKS) and size(PARTS["encoder"]) + size(PARTS["decoder"]) == size(PARTS["all"])
    run(get_splits())
    summarize()


if __name__ == "__main__":
    main()
