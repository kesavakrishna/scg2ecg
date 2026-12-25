"""Does the model's own inside know when a person is unfamiliar? Distance of its features from the training people's.

Seed disagreement misses errors that all seeds share (docs/17: subject 6, agreement 0.90, beat quality -0.05). Here
the activations are asked instead: how far are an 8 s window's bottleneck features from those of the people the model
was trained on? Development people only, unseen-person setting, no training.

Plan, fixed before running (one feature, one distance, nothing tuned):
  feature    the U-Net's bottleneck (256 channels) averaged over the window; same windows as scripts/gate.py
  reference  mean and Ledoit-Wolf covariance over the fold's 10 training people ('late' parts, every second window:
             neighbouring windows of one person are near-duplicates)
  distance   Mahalanobis distance / the training windows' median distance, averaged over the 3 seeds
  compared   with seed agreement, against the U-Net's r per window (both saved in results/gate/windows.csv)
Questions:
  1 per window: does distance rank quality better than seed agreement does?
  2 per person: does it say who will need calibration, and does it flag subject 6?
  3 at the threshold that passes 95% of the tune people's windows, how much noise and scrambled SCG passes?

Needs results/gate/windows.csv (scripts/gate.py). Writes results/feature_distance/{windows.csv, summary.md}.
Run from the repo root:  .venv\\Scripts\\python -m scripts.feature_distance   (CPU is enough: SCG_DEVICE=cpu)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

from scg2ecg.gate import periodicity, windows
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits

from .calibration import load_unet
from .gate import NEG_SECONDS, PASS_FRAC, colored_noise, shuffled
from .simple_models import DEV, FS, SEEDS, segs

OUT = RESULTS / "feature_distance"
KEYS = ["fold", "subject", "role", "input"]


def cut(x):
    return np.stack([x[a:b] for a, b in windows(len(x), FS)])


@torch.no_grad()
def features(m, w):
    out = []
    for i in range(0, len(w), 64):
        h = m.inc(torch.from_numpy(w[i:i + 64, None]).to(DEV))
        for down, enc in zip(m.down, m.enc):
            h = enc(down(h))
        out.append(h.mean(-1).cpu().numpy())
    return np.concatenate(out)


def run(sp) -> pd.DataFrame:
    parts = []
    for k, fold in enumerate(sp["folds"]):
        t0 = time.time()
        rows, wins = [], []

        def add(s, role, name, x):  # same order as scripts/gate.py, checked below
            w = cut(x)
            rows.extend({"fold": k, "subject": s, "role": role, "input": name, "check": periodicity(v, FS)} for v in w)
            wins.append(w)

        for s in fold["tune"]:
            for t in segs([s], "late"):
                add(s, "threshold", "real", t["x"])
        for s in fold["test"]:
            rng = np.random.default_rng(1000 * k + s)
            test = segs([s], "late")
            for t in test:
                add(s, "test", "real", t["x"])
            x = test[0]["x"][:NEG_SECONDS * FS]
            n = len(x)
            for name, xi in {"white_noise": colored_noise(n, rng, 0), "pink_noise": colored_noise(n, rng, 1),
                             "brown_noise": colored_noise(n, rng, 2), "shuffled_50ms": shuffled(x, 0.05, rng),
                             "shuffled_200ms": shuffled(x, 0.2, rng), "sign_flipped_real": -x}.items():
                add(s, "test", name, xi)
        ref = np.concatenate([cut(t["x"])[::2] for t in segs(fold["train"], "late")])
        w = np.concatenate(wins)
        d = np.zeros(len(w))
        for seed in SEEDS:
            m = load_unet(k, seed)
            f = features(m, ref)
            lw = LedoitWolf().fit(f)
            d += np.sqrt(lw.mahalanobis(features(m, w)) / np.median(lw.mahalanobis(f))) / len(SEEDS)
        parts.append(pd.DataFrame(rows).assign(distance=d))
        print(f"fold {k}: {len(ref)} training windows, {len(w)} scored ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    gate = pd.read_csv(RESULTS / "gate" / "windows.csv")
    assert (df[KEYS] == gate[KEYS]).all().all() and np.allclose(df.pop("check"), gate.periodicity, atol=1e-3), \
        "windows do not line up with results/gate/windows.csv"
    df = df.join(gate[["seed_agreement", "unet_r"]])
    df.to_csv(OUT / "windows.csv", index=False)
    return df


def summarize(df: pd.DataFrame):
    real = df[(df.role == "test") & (df.input == "real")].assign(closeness=lambda d: -d.distance)
    scores = {"feature closeness (-distance)": "closeness", "seed agreement": "seed_agreement"}
    pp = real.groupby("subject")[["unet_r", "distance", "closeness", "seed_agreement"]].mean()
    rho = lambda g, c: spearmanr(g[c], g.unet_r).correlation
    rows = [{"score": n, "all windows": rho(real, c),
             "within a person (median)": np.median([rho(g, c) for _, g in real.groupby("subject")]),
             "between people (n = 16)": rho(pp, c)} for n, c in scores.items()]
    pp["distance rank (1 = farthest)"] = pp.distance.rank(ascending=False).astype(int)
    pp["agreement rank (1 = lowest)"] = pp.seed_agreement.rank().astype(int)
    th = df[df.role == "threshold"].groupby("fold").distance.quantile(PASS_FRAC)
    te = df[df.role == "test"]
    ok = te.assign(ok=te.distance <= te.fold.map(th)).groupby(["input", "subject"]).ok.mean().groupby("input").mean()
    lines = ["# Distance from the training people inside the U-Net (generated by scripts/feature_distance.py)", "",
             f"{len(real)} windows of 8 s from 16 unseen development people. Quality = the U-Net's r in the window.", "",
             "## Spearman correlation with quality", "", pd.DataFrame(rows).round(3).to_markdown(index=False), "",
             "## Per person, worst reconstruction first", "",
             pp.drop(columns="closeness").sort_values("unet_r").round(2).to_markdown(), "",
             f"## Share of windows that pass (threshold: {PASS_FRAC:.0%} of the tune people's windows)", "",
             ok.round(3).to_frame("passes").to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summarize(run(get_splits()))


if __name__ == "__main__":
    main()
