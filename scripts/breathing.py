"""Does breathing affect the drawn ECG, and does a calibration clip have to cover the whole breath?

Breathing moves the heart and changes the pressure around it, so the vibration of a heartbeat depends on the moment of the breath. Two datasets
recorded breathing with a band around the chest: CEBS (lying) and FOSTER (sitting, column ERB). The band gets longer when the person breathes in.
Every beat counts as "full" or "empty": chest wider or narrower than its median at the R-peak.

  1. How much does the vibration change? The average beat (10 to 300 ms after the R-peak) of full against empty beats, next to two random
     halves of the beats.
  2. Is the drawing worse at some moment of the breath? r per beat, for the emptiest, middle and fullest third of the beats; next to the same
     thirds of a breathing signal that is shifted against the beats by a random time.
  3. Does the clip have to cover the breath? The model reads a clip of 30 s, but may only use the full or only the empty beats in it. New beats
     are drawn with the same kind, with the other kind, or with a random half (mean of 4 draws), so the number of beats is the same.

Plan, fixed before any of this was run on FOSTER (tried out on CEBS people 5 and 6 with the lookup; on
FOSTER only the breathing signals of the first 4 people were looked at):
  models     the model that reads the clip, trained on 87 people (CEBS: on everybody but the fold's people), 3 seeds. The lookup as a second method,
             description only.
  data       CEBS: 16 people, clip = first 30 s of the music record, test = 10 minutes of 'late' data. FOSTER: 40 people, clip = seconds 10 to 40,
             test = from second 60.
  decision   FOSTER decides, CEBS is description. Mean over a person's beats of r per beat, seeds averaged. Rule as in the other steps: 'better' = more
             than 0.02 above and higher for at least two thirds of the people, 'as good' = at most 0.02 below, otherwise 'falls short'.
             a. The other kind against the random half. If it falls short, a calibration has to cover the whole breath.
             b. The same kind against the random half. This is what a model could gain at most from knowing the breath by picking its beats. Only
                if it is 'better' in one of the two datasets, models with the breathing as a second input are trained.

Writes results/breathing/{beats, vibration}_{cebs, foster}.csv, summary.md, clip.png.
Run from the repo root:  .venv\\Scripts\\python -m scripts.breathing [--part cebs foster summary figure]
"""
from __future__ import annotations

import argparse
import time
import zipfile
from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from scg2ecg.data import bandpass, load, record_name
from scg2ecg.metrics import pearson
from scg2ecg.paths import CACHE, RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments, stitch_predict

from . import in_context, lookup, more_people
from .calibration import calib_segment, test_segments
from .more_people import HERE
from .simple_models import DEV, FS, LEN, SEEDS
from .what_drives import beat_r, cut, inside, ms

OUT = RESULTS / "breathing"
CLIP, DRAWS, SHIFTS = 30, 4, 20
READS, LOOKUP = "reads the clip", "lookup"


def width(resp: np.ndarray) -> np.ndarray:
    """Chest width at 500 Hz without slow drift and without the heartbeat: 0.08 to 0.7 Hz."""
    z = bandpass(resample_poly(resp - np.median(resp), 1, 20), 0.08, 0.7, FS // 20, order=2)
    return np.interp(np.arange(len(resp)), np.arange(len(z)) * 20, z).astype(np.float32)


def cebs_person(s: int) -> tuple[dict, dict]:
    clip, late = load_segments([calib_segment(s, CLIP)], FS)[0], test_segments(s)[0]
    w, n = width(load(record_name("m", s), FS).resp), 10 * 60 * FS
    a = late["start"]
    return ({k: clip[k] for k in "xyr"} | {"w": w[:CLIP * FS]},
            {"x": late["x"][:n], "y": late["y"][:n], "r": late["r"][late["r"] < n], "w": w[a:a + n]})


def foster_person(k: int) -> tuple[dict, dict]:
    path, d = CACHE / f"foster_breath_{k:03d}.npy", more_people.foster(k)
    if not path.exists():
        with zipfile.ZipFile(more_people.FOSTER) as z, z.open(f"sub{k:03d}.csv") as f:
            e = pd.read_csv(f, usecols=["ERB"])["ERB"].to_numpy(np.float64)
        np.save(path, resample_poly(e - np.median(e), 1, 20).astype(np.float32))  # from 10 kHz
    w = width(np.load(path))
    part = lambda a, b: {"x": d["x"][a:b], "y": d["y"][a:b], "r": d["r"][(d["r"] >= a) & (d["r"] < b)] - a, "w": w[a:b]}
    return part(10 * FS, (10 + CLIP) * FS), part(60 * FS, len(d["y"]))


def moments(n: int, r: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """True for every moment of a clip of n samples that belongs to a chosen beat: from 300 ms before its R-peak to 300 ms before the next."""
    beat = np.searchsorted(r - ms(300), np.arange(n), side="right") - 1
    return (beat >= 0) & chosen[np.maximum(beat, 0)]


def restricted(method: str, m, clip: dict, keep: np.ndarray | None):
    """The method as a function of new vibration, when it may only use the moments `keep` of the clip."""
    if method == LOOKUP:
        return partial(lookup.lookup, [(clip["x"], clip["y"])], keep=keep)
    m.set_clip([(clip["x"], clip["y"])])
    if keep is not None:
        K, V = m.clip
        t = torch.from_numpy(keep[:K.shape[2] * 4:4].copy()).to(DEV)
        m.clip = K[:, :, t], V[:, t]
    return lambda x: stitch_predict(m, x, LEN, DEV, batch=16)


def person_rows(method: str, m, clip: dict, test: dict, seed: int) -> pd.DataFrame:
    """r of every beat of the test: with the whole clip, and with half of its beats."""
    r, full = clip["r"], clip["w"][clip["r"]] > np.median(clip["w"][clip["r"]])
    beats = inside(test["r"], len(test["x"]))
    real, w = cut(test["y"], beats), test["w"][beats]
    score = lambda chosen: beat_r(real, cut(restricted(method, m, clip, None if chosen is None else moments(len(clip["x"]), r, chosen))(test["x"]), beats))
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"beat": beats, "width": w, "full": w > np.median(w), "whole": score(None), "clip_full": score(full), "clip_empty": score(~full),
                      "random": np.mean([score(rng.permutation(full)) for _ in range(DRAWS)], 0)})
    d["same"], d["other"] = np.where(d.full, d.clip_full, d.clip_empty), np.where(d.full, d.clip_empty, d.clip_full)
    return d.assign(clip_beats=len(r), clip_full_beats=full.sum()).drop(columns=["clip_full", "clip_empty"])


def vibration(test: dict) -> dict:
    """How alike are the average vibration beats of the full and the empty beats, and of random halves? And does the heart beat faster when the
    band is long (it does while breathing in)?"""
    r = inside(test["r"], len(test["x"]))
    X, w = test["x"][r[:, None] + np.arange(ms(10), ms(300))], test["w"][r]
    full, rng = w > np.median(w), np.random.default_rng(0)
    alike = lambda f: pearson(X[f].mean(0), X[~f].mean(0))
    rr = np.diff(r).astype(float)
    near = np.abs(rr / np.median(rr) - 1) < 0.3
    hr = -(rr - pd.Series(rr).rolling(11, center=True, min_periods=1).median().to_numpy())
    return {"full_empty": alike(full), "random_halves": np.mean([alike(rng.permutation(full)) for _ in range(20)]),
            "faster_when_wide": np.corrcoef(hr[near], ((w[1:] + w[:-1]) / 2)[near])[0, 1]}


def run(data: str, people=None, seeds=SEEDS):
    folds = {s: k for k, f in enumerate(get_splits()["folds"]) for s in f["test"]}
    get = cebs_person if data == "cebs" else foster_person
    rows, vib, t0 = [], [], time.time()
    for s in people or (sorted(folds) if data == "cebs" else range(1, 41)):
        clip, test = get(s)
        vib.append({"subject": s, **vibration(test)})
        for seed in seeds:
            m = in_context.model(f"{HERE}{f'fold{folds[s]}' if data == 'cebs' else 'all'}_seed{seed}")
            for method in (READS, LOOKUP) if seed == seeds[0] else (READS,):
                rows.append(person_rows(method, m, clip, test, seed).assign(subject=s, method=method, seed=seed))
        print(f"{data} {s} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return pd.concat(rows), pd.DataFrame(vib)


def save(data: str):
    d, v = run(data)
    d.groupby(["method", "subject", "beat"], sort=False).mean().drop(columns="seed").reset_index().to_csv(OUT / f"beats_{data}.csv", index=False, float_format="%.4g")
    v.to_csv(OUT / f"vibration_{data}.csv", index=False, float_format="%.4g")


def check():
    """Planted case: the ECG spike comes 60 ms before the vibration in full beats and 120 ms before it in empty ones. With clip beats of the same
    kind the lookup must find the spike, with the other kind it must not."""
    rng, n = np.random.default_rng(0), 90 * FS
    r = np.cumsum(rng.uniform(0.7, 1.1, 200) * FS).astype(int)
    r = r[r < n - FS]
    w = np.sin(2 * np.pi * np.arange(n) / (4.3 * FS)).astype(np.float32)
    late = np.where(w[r] > 0, ms(60), ms(120))
    x = (np.convolve(np.isin(np.arange(n), r + late), np.hanning(ms(50)), "same") + 0.02 * rng.standard_normal(n)).astype(np.float32)
    y = np.convolve(np.isin(np.arange(n), r), np.hanning(ms(30)), "same").astype(np.float32)
    part = lambda a, b: {"x": x[a:b], "y": y[a:b], "r": r[(r >= a) & (r < b)] - a, "w": w[a:b]}
    d = person_rows(LOOKUP, None, part(0, 30 * FS), part(30 * FS, n), 0).mean()
    assert d.same > 0.9 and d.other < 0.3 and d.other < d.random < d.same, d
    keep = moments(1000, np.array([200, 500, 800]), np.array([True, False, True]))
    assert not keep[:50].any() and keep[50:350].all() and not keep[350:650].any() and keep[650:].all()


# ---------------------------------------------------------------- summary

NAMES = {"cebs": "CEBS, lying", "foster": "FOSTER, sitting"}


def thirds(d: pd.DataFrame) -> dict:
    """Mean r (whole clip) of one person's beats in the emptiest, middle and fullest third, and by how much the thirds differ (highest minus
    lowest): as recorded, and with the breathing moved against the beats by at least 20 beats."""
    rng, w, r = np.random.default_rng(0), d.width.to_numpy(), d.whole.to_numpy()
    means = lambda w: np.array([p.mean() for p in np.array_split(r[np.argsort(w, kind="stable")], 3)])
    m, chance = means(w), [np.ptp(means(np.roll(w, rng.integers(20, len(w) - 20)))) for _ in range(SHIFTS)]
    return {"empty": m[0], "middle": m[1], "full": m[2], "spread": np.ptp(m), "spread by chance": np.mean(chance)}


def summarize():
    beats = {k: pd.read_csv(OUT / f"beats_{k}.csv") for k in NAMES}
    vib = {NAMES[k]: pd.read_csv(OUT / f"vibration_{k}.csv") for k in NAMES}
    change = {n: {"people": len(v), "full against empty beats": v.full_empty.median(), "random halves": v.random_halves.median(),
                  "lowest person": v.full_empty.min(), "heart faster while the band is long": f"{(v.faster_when_wide > 0).sum()} of {len(v)}"} for n, v in vib.items()}
    moment, clips, rule = {}, {}, {}
    for k, d in beats.items():
        for method, g in d.groupby("method", sort=False):
            t = pd.DataFrame([thirds(p) for _, p in g.groupby("subject")])
            moment[NAMES[k], method] = t.mean().to_dict() | {"spread above chance for": f"{(t.spread > t['spread by chance']).sum()} of {len(t)}"}
            m = g.groupby("subject")[["whole", "same", "random", "other", "clip_beats"]].mean()
            clips[NAMES[k], method] = m.mean()
            for what in ("other", "same"):
                c = lookup.compare(m[what], m.random)
                rule[NAMES[k], method, f"{what} kind against random half"] = {"people": c["people"], "difference": c["difference"], "95%": c["95% interval"],
                                                                                "higher for": c["lookup better"], "by the rule": lookup.verdict(c)}
    table = lambda d: pd.DataFrame(d).T.infer_objects().round(3).to_markdown()
    more = [f"{n[0]}: {v['by the rule']}" for n, v in rule.items() if n[1] == READS and n[2].startswith("same")]
    lines = ["# Breathing (generated by scripts/breathing.py)", "", "Full / empty: chest wider / narrower than its median at the R-peak. r per beat, mean over a person's beats and 3 seeds, then over people.", "",
             "## 1. How alike are the average vibration beats of full and empty beats? (r, 10 to 300 ms after the R-peak, median over people)", "", table(change), "",
             "## 2. r by moment of the breath, whole 30 s clip", "", table(moment), "", "Spread: highest minus lowest third per person. By chance: the breathing moved against the beats by a random time.", "",
             "## 3. Clip restricted to half of its beats", "", table(clips), "", "Same / other: only clip beats of the same / the other kind as the new beat. Random: any half of the beats.", "", table(rule), "",
             f"FOSTER with '{READS}' decides. Is it worth training models with breathing as an input ('better' needed)? {'; '.join(more)}.", ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def figure():
    """Each dot a person: how much r changes when the clip beats are of the same or of the other kind, instead of a random half."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, ORANGE, SURFACE
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, sharex=True, facecolor=SURFACE)
    for ax, (k, name) in zip(axes, NAMES.items()):
        m = pd.read_csv(OUT / f"beats_{k}.csv").query("method == @READS").groupby("subject")[["same", "random", "other"]].mean()
        for y, (what, color) in enumerate((("other", ORANGE), ("same", BLUE))):
            v = (m[what] - m.random).to_numpy()
            ax.plot(v, y + np.random.default_rng(0).uniform(-0.18, 0.18, len(v)), "o", ms=8, mfc=color, mec=SURFACE, mew=1, alpha=0.75)
            ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=2)
            ax.text(v.mean(), y + 0.33, f"mean {v.mean():+.3f}", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_yticks([0, 1], ["clip beats from the\nother half of the breath", "clip beats from the\nsame half of the breath"], fontsize=9, color=INK)
        ax.set_ylim(-0.5, 1.6)
        ax.axvline(0, color=MUTED, lw=1, zorder=0)
        ax.set_title(f"{name}, {len(m)} people", fontsize=10, loc="left", color=INK)
        ax.set_xlabel("change in r against a random half of the clip's beats", fontsize=9, color=INK2)
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK2, length=0, labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "clip.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"cebs": lambda: save("cebs"), "foster": lambda: save("foster"), "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check()
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
