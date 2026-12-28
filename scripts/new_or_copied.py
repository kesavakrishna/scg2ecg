"""Does the drawn ECG show something that is not in the clip, or is it a copy of the clip put where the beats are?

The clip gives every method a real ECG of the person, so a high r says little about what is measured afterwards. Two cases where a
copy must fail:
  exercise   After exercise the T wave comes earlier: 32 ms for the median person of SensSmartTech. The clip is from rest.
  new beats  Beats with a shape that no beat of the clip has, for example extra beats that start in the lower chambers.

Plan, fixed before any model was run for this. Only the real ECGs were looked at: how well the T wave can be timed (two halves of a
recording agree within 4 ms for the median recording), and how many patients have new beats.
  Methods. The model that reads the clip (trained on 87 people, tested on people it never saw), the fine-tuned U-Net (trained on 16
    healthy people) and the lookup. 10 s clip at rest. Mean over 3 seeds, then over a person's recordings, then over people.
  A. Exercise: the 27 SensSmartTech people not used for development. Measured: the time from the R-peak to the top of the T wave in the
     average beat of a recording, at the beats found in the drawn ECG itself. PR and QRS hardly change after exercise, so they
     cannot be tested. Two rules of thumb that see no vibration except to count the beats:
       copy  = the T wave stays where it is in the clip.
       rate  = the clip's time x (beat interval now / in the clip) ^ power; the power comes from the real ECGs of the other people.
     1. Does the drawn T wave move? 'Yes' = the median person's drawn change is at least half of the real one, and the error is smaller than
        that of 'copy' for at least two thirds of the people.
     2. Is it more than the heart rate? 'Yes' = the error is smaller than that of 'rate' for at least two thirds of the people.
     A drawing without a measurable T wave counts as no change.
  B. New beats: the 90 heart-valve patients and the 38 heart-failure patients, where at least 10 such beats exist. New = from 100 ms
     before to 300 ms after the R-peak, r below 0.7 with every beat of the clip, moved by up to 20 ms, and r above 0.9 with at least 5 other
     test beats, so that it is not noise. Compared with 'copy': the clip's average beat in that place.
     Both may be moved by up to 20 ms for the best r, because the marks of the heartbeats are not exact.
     3. Is the new shape drawn? 'Yes' = mean r with the real beat of at least 0.5, and above 'copy' for at least two thirds of the patients.
        'Partly' = only the second.
     4. Is it at least noticed? How unlike the clip's average beat is the drawn beat (1 - r)? 'Yes' = this tells the new beats from the others
        with a mean AUC of at least 0.8 (0.5 = guessing). For comparison the same with the vibration itself: is the information there at all?
  The model that reads the clip decides; the others are description. Few patients have new beats, so B is a first answer only.

Added after the first results (the planned answers stay as they are):
  - "New" compared the test beats only with the marked beats of the clip. Some shapes are in the clip after all, where no usable mark is: at its edge, or a
    beat that the detector missed. Now every new beat is also slid over the whole clip, and patients where at least half of the new beats match
    (r above 0.8) somewhere are shown apart.
  - The T wave of a model that never saw anyone from SensSmartTech (weights of scripts/more_people.py, part why), and whether the drawn T wave follows
    the real one from recording to recording of the same person, with the heart rate taken out.

Writes results/new_or_copied/{exercise,unseen,beats}.csv, summary.md and figure.png.
Run from the repo root:  .venv\\Scripts\\python -m scripts.new_or_copied [--part exercise unseen beats summary figure]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scg2ecg.metrics import detect_r_peaks
from scg2ecg.paths import RESULTS

from . import in_context, rhc, valve
from .external import load_rec, recordings
from .more_people import HERE, NEW, UNET, fit_of, left_out
from .simple_models import FS, SEEDS

OUT = RESULTS / "new_or_copied"
METHODS, UNSEEN = [NEW, UNET, "lookup"], "reads the clip, sensor never seen"
PRE, POST, SHIFT = int(0.1 * FS), int(0.3 * FS), int(0.02 * FS)
seeds_of = lambda m: SEEDS if m != "lookup" else [0]


# ---------------------------------------------------------------- A. exercise

def t_time(y: np.ndarray, r: np.ndarray) -> float:
    """ms from the R-peak to the top of the T wave in the average beat, looked for from 120 ms to 480 ms or 62% of the beat interval."""
    if len(r) < 4:
        return np.nan
    last = int(min(0.62 * np.median(np.diff(r)), 0.48 * FS))
    first, r = int(0.12 * FS), r[r + last < len(y)]
    beat = np.mean([y[i + first:i + last] for i in r], 0)
    k = int(np.argmax(beat))
    return (first + k) * 1000 / FS if 0 < k < len(beat) - 1 else np.nan  # at the border it is no peak


def run_exercise(people=None, methods=METHODS) -> pd.DataFrame:
    rows, recs = [], recordings()
    for i, group in enumerate(left_out()):
        for s in [p for p in group["sst"] if people is None or p in people]:
            g = recs[recs.subject == s]
            data = {q["file"]: {**load_rec(q), "state": q["state"]} for q in g.to_dict("records")}
            rest, fast = ([f for f in data if data[f]["state"] == k] for k in "BA")
            c = data[rest[0]]
            clip, cr = (c["x"][:10 * FS], c["y"][:10 * FS]), c["r"][c["r"] < 10 * FS]
            base = {"subject": s, "clip_t": t_time(clip[1], cr), "clip_rr": np.median(np.diff(cr)) * 1000 / FS}
            for m in methods:
                for seed in seeds_of(m):
                    draw = in_context.read_clip(seed, [clip], None, f"{HERE}no SensSmartTech people 0") if m == UNSEEN else fit_of(m, seed, f"fold{i}")([clip], None)
                    for f in rest[1:] + fast[1:]:
                        d, p = data[f], draw(data[f]["x"])
                        own = detect_r_peaks(p, FS)
                        rows.append({**base, "file": f, "state": d["state"], "method": m, "seed": seed, "real_t": t_time(d["y"], d["r"]), "drawn_t": t_time(p, own),
                                     "real_rr": np.median(np.diff(d["r"])) * 1000 / FS if len(d["r"]) > 1 else np.nan, "drawn_rr": np.median(np.diff(own)) * 1000 / FS if len(own) > 1 else np.nan})
            print(f"subject {s} done", flush=True)
    return pd.DataFrame(rows)


def within(d: pd.DataFrame) -> tuple[float, float, int]:
    """Over the recordings after exercise, each against the person's mean: r of the drawn and the real T time, the same without the heart rate, how many."""
    q = d[d.state == "A"].groupby(["subject", "file"])[["real_t", "drawn_t", "drawn_rr"]].mean().dropna()
    q -= q.groupby("subject").transform("mean")
    rest = lambda c: q[c] - np.polyval(np.polyfit(q.drawn_rr, q[c], 1), q.drawn_rr)
    return q.real_t.corr(q.drawn_t), rest("real_t").corr(rest("drawn_t")), len(q)


def changes(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per person, method and state: the real change of the T wave against the clip, the drawn one, that of the rule 'rate', and the three errors."""
    d = d.dropna(subset=["real_t", "clip_t"]).copy()
    one = d[(d.method == "lookup") & (d.state == "A")]
    lx, ly = np.log(one.real_rr / one.clip_rr), np.log(one.real_t / one.clip_t)
    power = {s: float((lx * ly)[one.subject != s].sum() / (lx**2)[one.subject != s].sum()) for s in d.subject.unique()}
    d["real"], d["drawn"] = d.real_t - d.clip_t, (d.drawn_t - d.clip_t).fillna(0)
    d["rate"] = (d.clip_t * ((d.drawn_rr / d.clip_rr) ** d.subject.map(power) - 1)).fillna(0)
    for k in ("drawn", "rate"):
        d[f"error_{k}"] = (d[k] - d.real).abs()
    d["error_copy"], d["missing"] = d.real.abs(), d.drawn_t.isna()
    cols = ["real", "drawn", "rate", "error_drawn", "error_copy", "error_rate", "missing"]
    return d.groupby(["method", "state", "subject", "file"])[cols].mean().groupby(["method", "state", "subject"]).mean(), power


# ---------------------------------------------------------------- B. new beats

def cut(y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """One row per beat, mean 0 and length 1, so that a product of two rows is their r."""
    b = y[r[:, None] + np.arange(-PRE, POST)].astype(np.float64)
    b -= b.mean(1, keepdims=True)
    return b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)


inside = lambda r, n: r[(r >= PRE + SHIFT) & (r < n - POST - SHIFT)]
moved = lambda y, r: np.stack([cut(y, r + s) for s in range(-SHIFT, SHIFT + 1, 2)])  # (moves, beats, samples)


def new_beats(clip_y, clip_r, y, r) -> np.ndarray:
    """For the beats r of y: is this a shape that the clip does not have, and that comes back?"""
    T, best = cut(y, r), np.full(len(r), -1.0)
    for K in moved(clip_y, clip_r):
        best = np.maximum(best, (T @ K.T).max(1))
    return (best < 0.7) & ((T @ T.T > 0.9).sum(1) > 5)


def in_clip(clip_y, y, r) -> float:
    """Share of the beats r of y that match (r above 0.8) anywhere in the clip, marked as a heartbeat or not."""
    return float(((cut(y, r) @ cut(clip_y, np.arange(PRE, len(clip_y) - POST, 2)).T).max(1) > 0.8).mean())


def patients():
    """(name, group of the models that never saw them, clip (vibration, ECG), its R-peaks, test part)."""
    for p in valve.usable():
        if p not in valve.FIRST_LOOK:
            d = valve.load(p)
            clip, t = valve.split(d)
            yield p, "all", clip, d["r"][(d["r"] >= 10 * FS) & (d["r"] < 20 * FS)] - 10 * FS, t
    recs, groups = pd.read_csv(rhc.OUT / "records.csv"), left_out()
    for w in recs[recs.visit == 1].itertuples():
        d, c = rhc.load(w.record), rhc.CAL_START_S * FS
        clip = rhc.cut(d, c, c + 10 * FS)
        yield f"HF-{w.patient}", next(f"fold{i}" for i, g in enumerate(groups) if w.patient in g["rhc"]), (clip["x"], clip["y"]), clip["r"], rhc.cut(d, rhc.TEST_START_S * FS, (rhc.TEST_START_S + rhc.TEST_LEN_S) * FS)


def judge(clip, clip_r, t, r, new, drawn) -> dict:
    """r of the drawn beats with the real ones, and how well "unlike the clip's average beat" tells the new beats from the others."""
    usual = lambda y: moved(y, inside(clip_r, len(y))).mean(1)  # the average beat, in all moves
    unlike = lambda y, clip_y: 1 - (cut(y, r) @ usual(clip_y).T).max(1)
    real = cut(t["y"], r)
    match = (moved(drawn, r) * real).sum(2).max(0)  # moved by up to 20 ms, as the copy is
    return {"r_new": match[new].mean(), "r_other": match[~new].mean(), "auc_drawn": roc_auc_score(new, unlike(drawn, clip[1])),
            "copy_new": (real @ usual(clip[1]).T).max(1)[new].mean(), "auc_vibration": roc_auc_score(new, unlike(t["x"], clip[0]))}


def run_beats() -> pd.DataFrame:
    rows, t0 = [], time.time()
    for name, group, clip, clip_r, t in patients():
        r, k = inside(t["r"], len(t["y"])), inside(clip_r, len(clip[1]))
        if len(k) < 3:
            continue
        new = new_beats(clip[1], k, t["y"], r)
        if new.sum() < 10 or (~new).sum() < 10:
            continue
        for m in METHODS:
            for seed in seeds_of(m):
                rows.append({"patient": name, "beats": len(r), "new": int(new.sum()), "in_clip": in_clip(clip[1], t["y"], r[new]), "method": m, "seed": seed, **judge(clip, k, t, r, new, fit_of(m, seed, group)([clip], None)(t["x"]))})
        print(f"{name}: {new.sum()} new beats ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return pd.DataFrame(rows)


def check():
    """Planted cases: a T wave 40 ms earlier is found 40 ms earlier. Of two odd shapes, the one that comes back is new, the single one is
    not. A drawing that pastes the clip's beat everywhere gets the r of the copy and guesses (AUC 0.5); a perfect one gets 1 and 1."""
    wave = lambda at, w, h: h * np.exp(-0.5 * ((np.arange(-150, 250) - at) / w) ** 2)
    beat = lambda t: wave(0, 5, 1) + wave(t, 16, 0.3)
    r = 150 + 400 * np.arange(60)
    a, b = (t_time(np.tile(beat(t), 60), r) for t in (120, 100))
    assert abs(a - b - 40) <= 2, (a, b)
    odd, rng = -wave(20, 20, 1.5), np.random.default_rng(0)
    y = np.concatenate([odd if i % 5 == 4 else wave(40, 30, -1) + wave(-20, 5, 1) if i == 7 else beat(120) for i in range(60)]) + 0.01 * rng.standard_normal(24000)
    clip, paste = np.tile(beat(120), 10), np.tile(beat(120), 60)
    new = new_beats(clip, r[1:9], y, r[1:-1])
    assert np.array_equal(np.flatnonzero(new), np.arange(4, 59, 5) - 1)
    assert in_clip(clip, y, r[1:-1][new]) == 0 and in_clip(np.concatenate([clip, odd]), y, r[1:-1][new]) == 1
    pasted, perfect = (judge((clip, clip), r[:10], {"x": y, "y": y}, r[1:-1], new, p) for p in (paste, y))
    assert abs(pasted["r_new"] - pasted["copy_new"]) < 0.01 and pasted["auc_drawn"] == 0.5 and perfect["r_new"] > 0.99 and perfect["auc_drawn"] > 0.99, (pasted, perfect)


# ---------------------------------------------------------------- summary

two_thirds = lambda won: 3 * won.sum() >= 2 * len(won)
of = lambda won: f"{won.sum()} of {len(won)}"


def summarize():
    exercise = pd.concat([pd.read_csv(OUT / "exercise.csv"), pd.read_csv(OUT / "unseen.csv")])
    c, power = changes(exercise)
    b = pd.read_csv(OUT / "beats.csv").groupby(["method", "patient"], sort=False).mean(numeric_only=True)
    ex, nb, answers = {}, {}, {}
    for m in (*METHODS, UNSEEN):
        d, rest = c.loc[m, "A"], c.loc[m, "B"]
        share = d.drawn.median() / d.real.median()
        beats_copy, beats_rate, same = d.error_drawn < d.error_copy, d.error_drawn < d.error_rate, within(exercise[exercise.method == m])
        ex[m] = {"people": len(d), "real change, ms": d.real.median(), "drawn change, ms": d.drawn.median(), "share": f"{share:.0%}", "change by the rule 'rate', ms": d.rate.median(),
                 "error, ms": d.error_drawn.mean(), "error of 'copy', ms": d.error_copy.mean(), "error of 'rate', ms": d.error_rate.mean(), "better than 'copy' for": of(beats_copy),
                 "better than 'rate' for": of(beats_rate), "r of drawn and real change over people": d.drawn.corr(d.real), "the same for 'rate'": d.rate.corr(d.real),
                 "from recording to recording of a person": same[0], "the same without the heart rate": same[1],
                 "no T wave found": f"{d.missing.mean():.0%}", "drawn change at rest, ms": rest.drawn.median(), "real change at rest, ms": rest.real.median()}
        answers[m] = {"1. does the T wave move?": "yes" if share >= 0.5 and two_thirds(beats_copy) else "no", "2. more than the heart rate?": "yes" if two_thirds(beats_rate) else "no"}
        if m == UNSEEN:
            continue
        p = b.loc[m]
        beats_paste = p.r_new > p.copy_new
        nb[m] = {"patients": len(p), "new beats": int(p.new.sum()), "r, new beats": p.r_new.mean(), "r of 'copy', new beats": p.copy_new.mean(), "above 'copy' for": of(beats_paste), "r, other beats": p.r_other.mean(),
                 "AUC, drawn beat unlike the clip": p.auc_drawn.mean(), "AUC, vibration unlike the clip": p.auc_vibration.mean()}
        answers[m] |= {"3. is the new shape drawn?": "no" if not two_thirds(beats_paste) else "yes" if p.r_new.mean() >= 0.5 else "partly", "4. is it noticed?": "yes" if p.auc_drawn.mean() >= 0.8 else "no"}
    p = b.loc[NEW]
    apart = {name: {"patients": len(g), "r, new beats": g.r_new.mean(), "r of 'copy', new beats": g.copy_new.mean(), "above 'copy' for": of(g.r_new > g.copy_new), "AUC, drawn beat unlike the clip": g.auc_drawn.mean()}
             for name, g in (("the shape is in the clip, without a usable mark", p[p.in_clip >= 0.5]), ("the shape is not in the clip", p[p.in_clip < 0.5]))}
    table = lambda d, digits=2: pd.DataFrame(d).T.infer_objects().round(digits).to_markdown()
    lines = ["# Does the drawn ECG show something that is not in the clip? (generated by scripts/new_or_copied.py)", "", "Limits and questions: see the script; they were fixed before any model was run.", "",
             f"## Answers (the first row decides; '{UNSEEN}' was added after the first results)", "", table({m: {q: a.get(q, "not tested") for q in answers[NEW]} for m, a in answers.items()}), "", "## A. The T wave after exercise, clip from rest", "", table(ex, 1), "",
             f"Changes: median over people. Errors: mean over people. The rule 'rate' uses the power {np.mean(list(power.values())):.2f}.", "",
             "## B. Beats with a shape that the clip does not have", "", table(nb), "", "Added after the first results: is the shape somewhere in the clip after all? The model that reads the clip:", "", table(apart), "", "Patient by patient, the model that reads the clip (in_clip: share of the new beats that match somewhere in the clip):", "", b.loc[NEW].drop(columns="seed").round(2).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """Left: drawn against real change of the T wave, one dot per person. Right: r of the new beats, copy against drawn, one line per patient."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, SURFACE
    d = changes(pd.read_csv(OUT / "exercise.csv"))[0].loc[NEW, "A"]
    p = pd.read_csv(OUT / "beats.csv").query("method == @NEW").groupby("patient")[["copy_new", "r_new", "in_clip"]].mean()
    p = p.assign(found=p.in_clip >= 0.5).sort_values(["found", "r_new"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    lim = [min(d.real.min(), d.drawn.min()) - 5, max(d.real.max(), d.drawn.max(), 0) + 5]
    a.plot(lim, lim, color=MUTED, lw=1, ls="--")
    a.axhline(0, color=MUTED, lw=1)
    a.text(lim[0] + 1, 1, "a copy of the clip", fontsize=8, color=INK2)
    a.text(lim[0] + 7, lim[0] + 2, "exactly right", fontsize=8, color=INK2)
    a.plot(d.real, d.drawn, "o", ms=8, color=BLUE, mec=SURFACE)
    a.set(xlabel="real change of the T wave after exercise, ms", ylabel="drawn change, ms", xlim=lim, ylim=lim)
    a.set_title(f"T wave after exercise, {len(d)} people", fontsize=10, loc="left", color=INK)
    b.axhline((~p.found).sum() - 0.5, color=MUTED, lw=1, ls="--")
    b.text(1, (~p.found).sum() - 0.4, "found elsewhere in the clip", fontsize=8, color=INK2, ha="right", va="bottom")
    b.text(1, (~p.found).sum() - 0.6, "not in the clip", fontsize=8, color=INK2, ha="right", va="top")
    for i, (x0, x1) in enumerate(p[["copy_new", "r_new"]].to_numpy()):
        b.plot([x0, x1], [i, i], color=MUTED, lw=1.5, zorder=1)
    b.plot(p.copy_new, range(len(p)), "o", ms=8, mfc=SURFACE, mec=INK2, mew=1.5, label="a copy of the clip's beat")
    b.plot(p.r_new, range(len(p)), "o", ms=8, color=BLUE, label="drawn from the vibration")
    b.set_yticks(range(len(p)), p.index, fontsize=8)
    b.set(xlabel="r with the real beat")
    b.set_title(f"Beats unlike the marked beats of the clip, {len(p)} patients", fontsize=10, loc="left", color=INK, pad=22)
    b.legend(fontsize=8, frameon=False, labelcolor=INK2, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"exercise": run_exercise, "unseen": lambda: run_exercise(methods=[UNSEEN]), "beats": run_beats, "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check()
    for p in args.part:
        rows = parts[p]()
        if rows is not None:
            rows.to_csv(OUT / f"{p}.csv", index=False, float_format="%.5g")
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
