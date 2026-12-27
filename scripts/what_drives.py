"""Which part of the vibration drives each drawn heartbeat?

Method: take a part of the vibration away and see what changes in the drawing. A slice of 40 ms at a fixed time from the R-peak is
replaced by a quiet slice (150 to 110 ms before the R-peak) of another beat of the same recording. Only every third beat is changed, so
the change of a beat comes from its own vibration and not from its neighbours'.
  slices    from 200 ms before to 600 ms after the R-peak, one at a time. Two numbers for the changed beats: how much the drawn ECG
            moves at every moment from -250 to +450 ms (RMS over the beats, in SD of the ECG), and how much the beat's r drops.
  regions   in every beat: the first group of vibrations taken away (0 to 200 ms, around the opening of the aortic valve), the second
            (280 to 480 ms, around its closing), both, or everything except the first, second or both. Is a part needed, and is it enough?

Plan, fixed before the full run (tried out on two CEBS people, 5 and 6, seed 0):
  models    the U-Net without a clip, the same fine-tuned on 10 s, and the model that reads 10 s, trained on 87 people. 3 seeds. Everybody is
            drawn by models that never saw them.
  people    CEBS: 16 people at rest, 4 minutes of 'late' data. SensSmartTech: the 27 people not used for development, at rest and after
            exercise, calibrated on 10 s at rest; only the model that reads the clip.
  This is a description: no model is chosen and nothing is tuned, so there is no rule. Two questions are asked in advance: which slice costs
  the most r, and does the first group alone keep r within 0.05 of the whole vibration?
  check     a second method that takes nothing away: the gradient of the drawn beat's match with the real one with respect to the
            vibration, times the vibration. Its ranking of the slices is compared with the one above.

Writes results/what_drives/{slices, map, regions, gradient}.csv, summary.md, map.png.
Run from the repo root:  .venv\\Scripts\\python -m scripts.what_drives [--part cebs sst summary figure]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments, stitch_predict

from . import in_context
from .calibration import calib_segment, load_unet, test_segments
from .external import load_rec, recordings
from .heart_rate import finetune_clips
from .more_people import HERE, left_out
from .simple_models import DEV, FS, LEN, SEEDS

OUT = RESULTS / "what_drives"
ms = lambda t: int(t * FS / 1000)
WIDTH, STARTS = 40, np.arange(-200, 600, 40)  # ms
QUIET = -150
PRE, POST = ms(250), ms(450)
FIRST, SECOND = (0, 200), (280, 480)
NO_CLIP, TUNED, READS = "no clip", "fine-tuned", "reads the clip"
REGIONS = {"nothing": [], "without the first group": [FIRST], "without the second group": [SECOND], "without both": [FIRST, SECOND],
           "only the first group": [(-200, 0), (200, None)], "only the second group": [(-200, 280), (480, None)], "only both": [(-200, 0), (200, 280), (480, None)]}


def quieten(x: np.ndarray, r: np.ndarray, beats: np.ndarray, start: int, stop: int | None, seed: int = 0) -> np.ndarray:
    """x with the vibration from `start` to `stop` ms after the R-peaks `beats` replaced by quiet slices of random beats, which fade into
    each other and into x over 3 samples. stop=None: until about 200 ms before the next R-peak."""
    n, rng = ms(WIDTH), np.random.default_rng(seed)
    w = np.minimum(1, np.minimum(np.arange(1, n + 4), np.arange(n + 3, 0, -1)) / 4)
    source = r[(r > ms(300)) & (r < len(x) - n)] + ms(QUIET)
    weight, filler = np.zeros(len(x)), np.zeros(len(x))
    for i in beats:
        end = i + ms(stop) if stop is not None else (r[r > i][0] if (r > i).any() else len(x)) - ms(200)
        for a in range(i + ms(start) - 1, end - 1, n):
            if 0 <= a and a + n + 3 <= len(x):
                q = rng.choice(source)
                weight[a:a + n + 3] += w
                filler[a:a + n + 3] += w * x[q:q + n + 3]
    return ((1 - np.minimum(weight, 1)) * x + filler / np.maximum(weight, 1)).astype(np.float32)


def cut(a, beats):
    return a[beats[:, None] + np.arange(-PRE, POST)].astype(np.float64)


def beat_r(y, p):
    y, p = (a - a.mean(1, keepdims=True) for a in (y, p))
    return (y * p).sum(1) / np.sqrt((y * y).sum(1) * (p * p).sum(1) + 1e-12)


def inside(r, n):
    return r[(r > ms(700)) & (r < n - ms(1200))]


def one_recording(draw, d: dict) -> tuple[list, list, list]:
    """Rows for slices and regions, and the map (slice x moment of the drawn ECG) as summed squares."""
    x, y, r = d["x"], d["y"], d["r"]
    ok = inside(r, len(x))
    some, whole = ok[::3], draw(x)
    before, slices, squares = beat_r(cut(y, some), cut(whole, some)), [], []
    for a in STARTS:
        p = draw(quieten(x, r, some, a, a + WIDTH))
        slices.append({"start_ms": a, "beats": len(some), "r_before": before.mean(), "r_after": beat_r(cut(y, some), cut(p, some)).mean()})
        squares.append(((cut(p, some) - cut(whole, some)) ** 2).sum(0))
    regions = []
    for name, parts in REGIONS.items():
        z = x
        for a, b in parts:
            z = quieten(z, r, ok, a, b)
        regions.append({"region": name, "beats": len(ok), "beat_r": beat_r(cut(y, ok), cut(draw(z), ok)).mean()})
    return slices, squares, regions


def gradient(model, d: dict) -> list[dict]:
    """|gradient x vibration| per slice, of the summed product of drawn and real beats. One beat per window, in the window's middle."""
    x, y, ok = d["x"], d["y"], inside(d["r"], len(d["x"]))
    ok = ok[(ok > LEN // 2) & (ok < len(x) - LEN // 2)][::3]
    total, c = np.zeros(len(STARTS)), LEN // 2
    for i in range(0, len(ok), 16):
        b = ok[i:i + 16]
        w = torch.from_numpy(x[b[:, None] + np.arange(-c, c)][:, None].copy()).to(DEV).requires_grad_()
        t = torch.from_numpy(cut(y, b).astype(np.float32)).to(DEV)
        (model(w).float()[:, 0, c - PRE:c + POST] * (t - t.mean(1, keepdim=True))).sum().backward()
        g = (w.grad * w).detach()[:, 0].cpu().numpy()
        total += [np.abs(g[:, c + ms(a):c + ms(a + WIDTH)].sum(1)).sum() for a in STARTS]
    return [{"start_ms": a, "beats": len(ok), "gradient": t / max(len(ok), 1)} for a, t in zip(STARTS, total)]


# ---------------------------------------------------------------- the two datasets

def cebs(people=None, seeds=SEEDS):
    for k, fold in enumerate(get_splits()["folds"]):
        for s in [p for p in fold["test"] if people is None or p in people]:
            late, clip = test_segments(s)[0], load_segments([calib_segment(s, 10)], FS)[0]
            n = 4 * 60 * FS
            d = {"x": late["x"][:n], "y": late["y"][:n], "r": late["r"][late["r"] < n]}
            for seed in seeds:
                clips, unet = [(clip["x"], clip["y"])], load_unet(k, seed)
                yield {"data": "CEBS at rest", "subject": s, "seed": seed}, [d], {
                    NO_CLIP: unet, TUNED: finetune_clips(unet, clips, seed), READS: in_context.model(f"{HERE}fold{k}_seed{seed}").set_clip(clips)}


def sst(people=None, seeds=SEEDS):
    recs = recordings()
    for k, group in enumerate(left_out()):
        for s in [p for p in group["sst"] if people is None or p in people]:
            g = recs[recs.subject == s]
            rest, fast = g[g.state == "B"].file.tolist(), g[g.state == "A"].file.tolist()
            if len(rest) < 2 or len(fast) < 2:
                continue
            data = {int(r.file): load_rec(r._asdict()) for r in g.itertuples()}
            clips = [(data[rest[0]]["x"][:10 * FS], data[rest[0]]["y"][:10 * FS])]
            for seed in seeds:
                m = in_context.model(f"{HERE}fold{k}_seed{seed}").set_clip(clips)
                for name, files in (("SensSmartTech at rest", rest[1:]), ("SensSmartTech after exercise", fast[1:])):
                    yield {"data": name, "subject": s, "seed": seed}, [data[f] for f in files if len(inside(data[f]["r"], len(data[f]["x"]))) >= 9], {READS: m}


def run(which: str, people=None, seeds=SEEDS):
    out = {k: [] for k in ("slices", "map", "regions", "gradient")}
    t0 = time.time()
    for base, ds, models in {"cebs": cebs, "sst": sst}[which](people, seeds):
        for name, m in models.items():
            b, squares, n = {**base, "model": name}, 0, 0
            for d in ds:
                sl, sq, re = one_recording(lambda x: stitch_predict(m, x, LEN, DEV, batch=16), d)
                out["slices"] += [{**b, **v} for v in sl]
                out["regions"] += [{**b, **v} for v in re]
                out["gradient"] += [{**b, **v} for v in gradient(m, d)]
                squares, n = squares + np.array(sq), n + sl[0]["beats"]
            if n:
                rms = np.sqrt(squares / n)
                out["map"] += [{**b, "start_ms": a, **{f"{1000 * t // FS}": v for t, v in zip(range(-PRE, POST, 5), row[::5])}} for a, row in zip(STARTS, rms)]
        print(f"{base} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return {k: pd.DataFrame(v) for k, v in out.items()}


def save(which):
    for k, d in run(which).items():
        d.to_csv(OUT / f"{k}_{which}.csv", index=False, float_format="%.5g")


def check():
    """Planted case: a 'model' that draws the vibration 100 ms earlier. A slice of the vibration must change the drawing 100 ms before it and
    nowhere else, only in the changed beats, and the gradient must point to the same slice."""
    rng, n = np.random.default_rng(0), 60 * FS
    r = np.arange(500, n - 700, 430)
    pulse = np.convolve(np.isin(np.arange(n), r + ms(140)), np.hanning(ms(30)), "same")
    x = (3 * pulse + 0.01 * rng.standard_normal(n)).astype(np.float32)
    y = np.roll(x, -ms(100))
    sl, sq, re = one_recording(lambda z: np.roll(z, -ms(100)), {"x": x, "y": y, "r": r})
    drop = np.array([v["r_before"] - v["r_after"] for v in sl])
    i, j = np.unravel_index(np.argmax(sq), np.array(sq).shape)
    assert STARTS[np.argmax(drop)] == STARTS[i] == 120
    assert abs((j - PRE) * 1000 / FS - 40) <= 15, (j - PRE) * 1000 / FS
    got = {v["region"]: v["beat_r"] for v in re}
    assert got["without the first group"] < 0.3 and got["only the first group"] > 0.95 and got["without the second group"] > 0.95, got
    changed = np.flatnonzero(quieten(x, r, r[3:4], 0, 200) != x)
    assert changed.min() == r[3] - 1 and changed.max() == r[3] + ms(200) + 1
    g = gradient(lambda w: torch.roll(w, -ms(100), 2), {"x": x, "y": y, "r": r})
    assert STARTS[np.argmax([v["gradient"] for v in g])] == 120, g


def summarize():
    raise NotImplementedError


def figure():
    raise NotImplementedError


def main():
    parts = {"cebs": lambda: save("cebs"), "sst": lambda: save("sst"), "summary": summarize, "figure": figure}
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
