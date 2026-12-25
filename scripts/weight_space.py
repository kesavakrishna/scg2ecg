"""Weight-space programming: can Claude write a small vibration-to-ECG network by hand?

The idea is from Varam, Aminosharieh Najafi and Atienza, "Mixed Signals: Weight-Space Programming for EEG and ECG"
(arXiv 2611.13758, November 2026): a language model chose every weight of a small EEG classifier by reasoning, from 5
people's recordings, and matched normal training on 30 people. Here the same is tried for drawing an ECG from the SCG.

Plan, fixed before anything was run on the test people (committed with this file):
  network    TinyNet (scripts/weight_space_task/net.py): 3 convolutions, 3,169 numbers, 125 Hz.
  practice   5 of the 16 CEBS development people, drawn at random (seed 20261225): their music records, ~50 min each.
  Claude     a separate Claude agent, given only the folder that --part prep makes (its task is
             scripts/weight_space_task/README.md): the practice recordings under the letters A-E, no dataset name, none of
             this project's results. No training, fitting or searching; at most 100 scored runs on the practice people.
             One attempt. Its weights are committed before they are tested, and its scripts are checked against the rules.
  trained    the same network trained normally (AdamW, 3,000 steps of 64 windows of 8 s) on 1, 2 and all 5 practice
             people, and on 13-14 people (the practice people and the test people outside the group being tested). Loss
             and learning rate: the best of 4 when leaving one practice person out.
  test       the other 11 development people, on their usual test data (the 'late' part), scored at 500 Hz like
             everything else in this project.
  rule       Claude's network 'matches normal training on the same 5 people' if its mean r is at most 0.02 below that of
             the networks trained on them (mean of 3 seeds); it 'beats' it if it is more than 0.02 above and higher for
             at least 8 of the 11 people.
  also       description only: the average-heartbeat baseline and the 1.9M-number U-Net on the same 11 people, and normal
             training on the 5 people that starts from Claude's weights instead of random ones.
  limits     one attempt, 11 test people who were already used in earlier phases, and a public dataset that Claude may
             have met in its own training.

Writes results/weight_space/{choice.csv, per_person.csv, summary.md, trained/*.npz}; Claude's files go in claude/.
Run from the repo root:  .venv\\Scripts\\python -m scripts.weight_space --part prep --folder <empty folder>
                         .venv\\Scripts\\python -m scripts.weight_space --part train test summary
"""
from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from scg2ecg.data import load, record_name
from scg2ecg.metrics import pearson
from scg2ecg.paths import RESULTS, ROOT
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments

from .calibration import scored, test_segments
from .simple_models import DEV, FS, SEEDS
from .weight_space_task import net as task_net
from .weight_space_task.net import TinyNet

OUT, TASK = RESULTS / "weight_space", ROOT / "scripts" / "weight_space_task"
Q = 4  # 500 Hz -> 125 Hz
STEPS, BATCH, WIN, EDGE = 3000, 64, 1024, 80
RECIPES = [(loss, lr) for loss in ("l1", "mse") for lr in (1e-3, 5e-3)]


def people() -> tuple[list[int], list[int]]:
    dev = get_splits()["dev"]
    practice = sorted(int(s) for s in np.random.default_rng(20261225).choice(dev, 5, replace=False))
    return practice, [s for s in dev if s not in practice]


@lru_cache(maxsize=None)
def music(s: int) -> dict:
    name = record_name("m", s)
    d = load_segments([(name, 0, load(name, FS).n)], FS)[0]
    x, y = (resample_poly(d[k], 1, Q).astype(np.float32) for k in "xy")
    return {"x": x, "y": y, "r": np.round(d["r"] / Q).astype(int)}


def prep(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    assert not any(folder.iterdir()), f"{folder} is not empty"
    out = {}
    for letter, s in zip("ABCDE", people()[0]):
        d = music(s)
        out.update({f"{letter}_scg": d["x"], f"{letter}_ecg": d["y"], f"{letter}_r": d["r"]})
    np.savez(folder / "practice.npz", **out)
    np.savez(folder / "weights.npz", **{k: np.zeros(v, np.float32) for k, v in task_net.SHAPES.items()})
    for f in ("README.md", "net.py", "check_weights.py"):
        shutil.copy(TASK / f, folder / f)


# ---------------------------------------------------------------- normal training

def train(who: list[int], loss: str, lr: float, seed: int, init: TinyNet | None = None) -> TinyNet:
    torch.manual_seed(seed)
    net = TinyNet().to(DEV)
    if init is not None:
        net.load_state_dict(init.state_dict())
    data = [music(s) for s in who]
    x, y = (torch.from_numpy(np.concatenate([d[k] for d in data])).to(DEV) for k in "xy")
    n = np.array([len(d["x"]) for d in data])
    first, rng = np.concatenate([[0], np.cumsum(n)[:-1]]), np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        p = rng.integers(0, len(who), BATCH)  # every window lies inside one person's record
        a = first[p] + (rng.random(BATCH) * (n[p] - WIN)).astype(int)
        i = torch.from_numpy(a[:, None] + np.arange(WIN)).to(DEV)
        out, target = net(x[i][:, None])[:, 0, EDGE:-EDGE], y[i][:, EDGE:-EDGE]
        cost = F.l1_loss(out, target) if loss == "l1" else F.mse_loss(out, target)
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def predict(net: TinyNet, x: np.ndarray) -> np.ndarray:
    return net.to(DEV)(torch.from_numpy(x).to(DEV)[None, None])[0, 0].cpu().numpy()


def choose(practice: list[int]):
    """Loss and learning rate: leave one practice person out, seed 0."""
    rows = []
    for loss, lr in RECIPES:
        for s in practice:
            net, d = train([p for p in practice if p != s], loss, lr, 0), music(s)
            rows.append({"loss": loss, "lr": lr, "left_out": s, "r": pearson(d["y"], predict(net, d["x"]))})
        print(f"{loss} lr {lr:g}: mean r on the practice person left out {np.mean([r['r'] for r in rows[-5:]]):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "choice.csv", index=False)


def run_train():
    practice, test = people()
    (OUT / "trained").mkdir(parents=True, exist_ok=True)
    if not (OUT / "choice.csv").exists():
        choose(practice)
    loss, lr = pd.read_csv(OUT / "choice.csv").groupby(["loss", "lr"]).r.mean().idxmax()
    pairs = np.random.default_rng(20261225).permutation([(a, b) for i, a in enumerate(practice) for b in practice[i + 1:]])[:5]
    jobs = {f"n1_{s}": ([s], 0) for s in practice}
    jobs |= {f"n2_{a}_{b}": ([int(a), int(b)], 0) for a, b in pairs}
    jobs |= {f"n5_seed{k}": (practice, k) for k in SEEDS}
    jobs |= {f"n13_group{g}_seed{k}": (practice + [s for s in test if s not in group], k)
             for g, group in enumerate(np.array_split(test, 4)) for k in SEEDS}
    claude = OUT / "claude" / "weights.npz"
    if claude.exists():
        jobs |= {f"n5fromclaude_seed{k}": (practice, k) for k in SEEDS}
    for name, (who, seed) in jobs.items():
        path = OUT / "trained" / f"{name}.npz"
        if not path.exists():
            task_net.save(train(who, loss, lr, seed, init=task_net.load(claude) if "fromclaude" in name else None), path)
            print(f"trained {name}", flush=True)


# ---------------------------------------------------------------- the test

def test_person(s: int) -> list[dict]:
    groups, rows = [list(g) for g in np.array_split(people()[1], 4)], []
    nets = {f.stem: task_net.load(f) for f in sorted((OUT / "trained").glob("*.npz"))}
    nets["claude"] = task_net.load(OUT / "claude" / "weights.npz")
    segs = test_segments(s)
    low = [resample_poly(t["x"], 1, Q).astype(np.float32) for t in segs]
    for name, net in nets.items():
        if name.startswith("n13") and s not in groups[int(name[9])]:
            continue
        preds = [resample_poly(predict(net, x), Q, 1)[:len(t["y"])].astype(np.float32) for x, t in zip(low, segs)]
        base = {"subject": s, "network": name, "kind": name.split("_")[0]}
        rows.append(scored(base, segs, preds) if name == "claude" or name.startswith("n5") else
                    {**base, "r": pearson(np.concatenate([t["y"] for t in segs]), np.concatenate(preds))})
    return rows


def run_test():
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(test_person, people()[1]) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "per_person.csv", index=False)


def summarize():
    df, test = pd.read_csv(OUT / "per_person.csv"), people()[1]
    old = pd.read_csv(RESULTS / "simple_models" / "per_person.csv")
    base = pd.read_csv(RESULTS / "baselines" / "per_person.csv")
    old = pd.concat([old, base]).query("setting == 'unseen' and subject in @test")
    r = df.groupby(["kind", "subject"]).r.mean().unstack(0)
    for m in ("avg_beat", "unet"):
        r[m] = old[old.method == m].groupby("subject").r.mean()
    names = {"claude": "written by Claude from 5 people, no training", "n1": "trained on 1 person", "n2": "trained on 2 people",
             "n5": "trained on the same 5 people", "n13": "trained on 13-14 people", "n5fromclaude": "trained on the 5 people, starting from Claude's weights",
             "avg_beat": "average heartbeat at detected beats (10 people)", "unet": "U-Net, 1.9 million numbers (10 people)"}
    d = r.claude - r.n5
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    verdict = "beats" if d.mean() > 0.02 and (d > 0).sum() >= 8 else "matches" if d.mean() >= -0.02 else "falls short of"
    M = [c for c in ("r", "beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r") if c in df]
    full = df[df.kind.isin(["claude", "n5", "n5fromclaude"])].groupby(["kind", "subject"])[M].mean().groupby("kind").mean().round(3)
    lines = ["# A network written by Claude against the same network trained normally (generated by scripts/weight_space.py)", "",
             f"TinyNet, 3,169 numbers. Mean r over the {len(test)} test people, none of them practice people.", "",
             pd.DataFrame({"mean r": r.mean(), "lowest": r.min(), "highest": r.max()}).reindex(list(names)).rename(index=names).round(3).to_markdown(), "",
             f"Claude's network minus the one trained on the same 5 people: {d.mean():+.3f} (95% interval over people "
             f"{np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}), higher for {(d > 0).sum()} of {len(d)}. "
             f"By the rule fixed in advance, it **{verdict}** normal training on the same 5 people.", "",
             "## Person by person", "", r[list(names)].round(3).to_markdown(), "", "## Other scores", "", full.to_markdown(), "",
             "## Choosing how to train", "", "Mean r on the practice person left out:", "",
             pd.read_csv(OUT / "choice.csv").groupby(["loss", "lr"]).r.mean().round(3).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", required=True, choices=["prep", "choose", "train", "test", "summary"])
    ap.add_argument("--folder", type=Path)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.part:
        {"prep": lambda: prep(args.folder), "choose": lambda: choose(people()[0]), "train": run_train, "test": run_test,
         "summary": summarize}[p]()


if __name__ == "__main__":
    main()
