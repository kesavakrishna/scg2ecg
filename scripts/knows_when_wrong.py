"""Can the best model tell when its drawing is wrong? An honest band around the drawn ECG, and a warning for bad stretches.

So far: the agreement of three trainings is a weak warning (docs/17_delay_and_confidence.md), and in a trial on 4 people a band made from the clip alone held
90% of the real ECG at rest, as it should, but only 60% after exercise.

Plan, fixed before the full run (tried only on the 10 heart-valve patients of the first look, to see that the script works):
  Drawing. The model that reads the clip, trained on 87 people; every person is drawn by models that never saw them; the mean of the 3 trainings.
    10 s clip, for exercise the one at rest. Cut into pieces of 2 s.
  Signs, none of which needs the real ECG: agreement of the 3 trainings; how well the vibration, and the drawn ECG, match the most similar moments of the clip (400 ms; mean and
    the worst tenth); strength of the vibration against the clip; height of the drawing; heart rate against the clip, and how uneven it is; how clearly
    the vibration repeats (the heartbeat check of docs/10_gate.md).
  Learned from other people, by boosted trees with default settings: the size of the error of a piece (the level that 90% of its errors stay below). The band is that size times one
    factor, set on the learning people (each predicted by trees that did not see them) so that 90% of their real ECG is inside.
  People are left out in 5 groups. Stricter: a whole dataset is left out.
  1. Is the band honest? 'Yes' = on average over people 85 to 95% of the real ECG is inside, in each of five settings: SensSmartTech at rest and after exercise, heart failure, FOSTER,
     heart valves. CEBS is description only. Compared with two simple bands of fixed width: from the clip itself (hide 2 s of it, draw them from the rest), and from other people.
  2. The same question with the whole dataset left out: does it hold on a new dataset?
  3. Does it warn? Bad = a piece with r below 0.5. 'Yes' = the predicted size of the error tells bad pieces from the others with an AUC of at least 0.8, all settings together,
     every person counted equally. Compared with the agreement of the 3 trainings and with the change of the heart rate alone.
  Description: hide the pieces with the largest predicted errors, so many that at most 5% of the shown ones are bad for the learning people. What is left for new people?
Added after the first results: does the band also hold at the heartbeat's spike (40 ms either side of the real R-peaks), for how many people does it hold less than 80%, and
is the agreement of the 3 trainings enough as the only sign?

Writes results/knows_when_wrong/{pieces.csv.gz, summary.md}.
Run from the repo root:  .venv\\Scripts\\python -m scripts.knows_when_wrong [--part draw summary]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scg2ecg.gate import periodicity, seed_agreement
from scg2ecg.metrics import detect_r_peaks, pearson
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments

from . import in_context, rhc, valve
from .calibration import calib_segment, test_segments
from .external import load_rec, recordings
from .more_people import HERE, foster, left_out
from .simple_models import DEV, FS, SEEDS

OUT = RESULTS / "knows_when_wrong"
PIECE, SHARE = 2 * FS, 0.9
SIGNS = ["agree", "vib_like", "vib_like_worst", "ecg_like", "ecg_like_worst", "strength", "height", "rate", "uneven", "repeats"]
Q = np.linspace(0, 1, 41)  # the errors of a piece are stored as 41 quantiles
SETTINGS = ["SensSmartTech, at rest", "SensSmartTech, after exercise", "heart failure", "FOSTER", "heart valves", "CEBS"]


# ---------------------------------------------------------------- drawing and signs

def likeness(z: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """For every 20 ms of z: r of the 400 ms around it with the most similar 400 ms of the clip."""
    def rows(a, step):
        w = torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(DEV).unfold(0, 200, step)[:, ::4]
        w = w - w.mean(1, keepdim=True)
        return w / (w.norm(dim=1, keepdim=True) + 1e-6)
    K = rows(clip, 2)
    return torch.cat([(q @ K.T).max(1).values for q in rows(np.pad(z, 100), 10).split(4096)]).cpu().numpy()


def pieces(clip, t: dict, preds: list[np.ndarray]) -> list[dict]:
    """The signs, the errors and r of every 2 s of one test recording. The ECGs are in units of the clip's."""
    p, x, y = np.mean(preds, 0), t["x"], t["y"]
    own, clip_rr = detect_r_peaks(p, FS), np.median(np.diff(detect_r_peaks(clip[1], FS)))
    vib, ecg, out = likeness(x, clip[0]), likeness(p, clip[1]), []
    spike = np.zeros(len(y), bool)
    for r in detect_r_peaks(y, FS):
        spike[max(0, r - 20):r + 21] = True
    for a in range(0, len(y) - PIECE + 1, PIECE):
        w, k, wide = slice(a, a + PIECE), slice(a // 10, (a + PIECE) // 10), slice(max(0, min(a - 3 * FS, len(x) - 8 * FS)), max(8 * FS, min(a + 5 * FS, len(x))))
        rr = np.diff(own[(own >= wide.start) & (own < wide.stop)])
        q, near = np.quantile(np.abs(p[w] - y[w]), Q), np.abs(p[w] - y[w])[spike[w]]
        s = np.quantile(near, Q) if len(near) > 10 else np.full(len(Q), np.nan)
        out.append({"start": a // FS, "r": pearson(y[w], p[w]), "agree": seed_agreement([v[w] for v in preds]), "vib_like": vib[k].mean(), "vib_like_worst": np.quantile(vib[k], 0.1),
                    "ecg_like": ecg[k].mean(), "ecg_like_worst": np.quantile(ecg[k], 0.1), "strength": np.log(x[w].std() / clip[0].std() + 1e-6), "height": p[w].std(),
                    "rate": np.log(clip_rr / np.median(rr)) if len(rr) else np.nan, "uneven": np.median(np.abs(np.diff(rr))) / np.median(rr) if len(rr) > 2 else np.nan,
                    "repeats": periodicity(x[wide], FS), **{f"q{i}": v for i, v in enumerate(q)}, **{f"s{i}": v for i, v in enumerate(s)}})
    return out


def clip_errors(names, clip) -> np.ndarray:
    """Hides 2 s of the clip at a time and draws them from the other 8 s."""
    (x, y), out = clip, []
    for a in range(0, len(x) - PIECE + 1, PIECE):
        rest = [(x[i:j], y[i:j]) for i, j in ((0, a), (a + PIECE, len(x))) if j - i >= PIECE]
        out.append(np.abs(np.mean([in_context.read_clip(s, rest, None, names)(x) for s in SEEDS], 0)[a:a + PIECE] - y[a:a + PIECE]))
    return np.concatenate(out)


def everybody():
    """(setting, person, name of the models, clip, test recordings)."""
    cut = lambda d, a, b: {k: d[k][a:b] for k in "xy"}
    c = 10 * FS
    for i, g in enumerate(left_out()):
        recs = recordings()
        for s in g["sst"]:
            q = recs[recs.subject == s]
            data = {k: [load_rec(r) for r in q[q.state == k].to_dict("records")] for k in "BA"}
            for name, tests in ((SETTINGS[0], data["B"][1:]), (SETTINGS[1], data["A"][1:])):
                yield name, f"sst {s}", f"fold{i}", cut(data["B"][0], 0, c), tests
        table = pd.read_csv(rhc.OUT / "records.csv")
        for w in table[(table.visit == 1) & table.patient.isin(g["rhc"])].itertuples():
            d, a = rhc.load(w.record), rhc.CAL_START_S * FS
            yield SETTINGS[2], f"rhc {w.patient}", f"fold{i}", cut(d, a, a + c), [cut(d, rhc.TEST_START_S * FS, (rhc.TEST_START_S + rhc.TEST_LEN_S) * FS)]
    for name, people, load in ((SETTINGS[3], range(1, 41), foster), (SETTINGS[4], [p for p in valve.usable() if p not in valve.FIRST_LOOK], valve.load)):
        for k in people:
            d = load(k)
            yield name, f"{name} {k}", "all", cut(d, c, 2 * c), [cut(d, 6 * c, None)]
    for i, f in enumerate(get_splits()["folds"]):
        for s in f["test"]:
            yield SETTINGS[5], f"cebs {s}", f"fold{i}", load_segments([calib_segment(s, 10)], FS)[0], test_segments(s)


def run_draw(people=everybody) -> pd.DataFrame:
    rows, t0 = [], time.time()
    for n, (name, who, fold, clip, tests) in enumerate(people()):
        if clip["y"].std() < 1e-6 or not tests:
            continue
        sd, base = clip["y"].std(), {"setting": name, "person": who}
        clip = (clip["x"], clip["y"] / sd)
        own = np.quantile(clip_errors(f"{HERE}{fold}", clip), SHARE)
        preds = [[] for _ in tests]
        for seed in SEEDS:
            draw = in_context.read_clip(seed, [clip], None, f"{HERE}{fold}")
            for out, t in zip(preds, tests):
                out.append(draw(t["x"]))
        for j, (t, p) in enumerate(zip(tests, preds)):
            rows += [{**base, "recording": j, "clip_band": own, **v} for v in pieces(clip, {"x": t["x"], "y": t["y"] / sd}, p)]
        if n % 20 == 0:
            print(f"{who} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- learning the size of the error

weights = lambda d: 1 / d.groupby(["setting", "person"]).person.transform("size")  # everybody counts once per setting


def inside(d: pd.DataFrame, width, where="q") -> np.ndarray:
    """Per piece: the share of the real ECG within +-width of the drawing, from the stored quantiles (where = "s": only at the spikes)."""
    q, width = d[[f"{where}{i}" for i in range(len(Q))]].to_numpy(), np.broadcast_to(width, len(d))
    return np.array([np.interp(w, row, Q) if row[0] == row[0] else np.nan for w, row in zip(width, q)])


def factor(d, size) -> float:
    """The number to multiply the sizes with, so that 90% of the real ECG is inside."""
    lo, hi, w = 0.01, 100.0, weights(d)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if np.average(inside(d, mid * size), weights=w) > SHARE else (mid, hi)
    return hi


def learn(d, signs):
    level = np.log(d[f"q{int(SHARE * (len(Q) - 1))}"] + 1e-3)
    return HistGradientBoostingRegressor(random_state=0).fit(d[signs], level, sample_weight=weights(d))


def predict(d: pd.DataFrame, groups, signs=SIGNS) -> pd.DataFrame:
    """Per piece: the learned band, the band of fixed width from other people, and whether the piece is shown; from people outside the piece's group."""
    out = pd.DataFrame(index=d.index, columns=["band", "fixed", "shown"], dtype=float)
    for g in np.unique(groups):
        a, b = d[groups != g], d[groups == g]
        own = pd.Series(0.0, a.index)
        for i, j in GroupKFold(5).split(a, groups=a.person):
            own.iloc[j] = np.exp(learn(a.iloc[i], signs).predict(a.iloc[j][signs]))
        k = factor(a, own.to_numpy())
        out.loc[b.index, "band"] = k * np.exp(learn(a, signs).predict(b[signs]))
        out.loc[b.index, "fixed"] = factor(a, np.ones(len(a)))
        order = np.argsort(own.to_numpy())
        w, bad = weights(a).to_numpy()[order], (a.r < 0.5).to_numpy()[order]
        fine = np.flatnonzero(np.cumsum(w * bad) / np.cumsum(w) <= 0.05)
        out.loc[b.index, "shown"] = (out.loc[b.index, "band"] <= (k * own.to_numpy()[order][fine[-1]] if len(fine) else 0)).astype(float)
    return out


def check():
    """Planted case: noise of a known size that differs from piece to piece, announced by one of the signs. The band must hold 90% and follow
    the size; the band of fixed width must hold too much of the quiet people and too little of the loud ones."""
    rng, rows = np.random.default_rng(0), []
    for p in range(30):
        for _ in range(30):
            size = np.exp(rng.normal(0.8 * (p % 2), 0.3))
            rows.append({"setting": "loud" if p % 2 else "quiet", "person": str(p), "r": 1 - size / 6, **dict.fromkeys(SIGNS, 0.0), "agree": -size, **{f"q{i}": v for i, v in enumerate(np.quantile(np.abs(rng.normal(0, size, 1000)), Q))}})
    d = pd.DataFrame(rows)
    b = predict(d, d.person.astype(int).to_numpy() % 5)
    held = lambda w: pd.Series(inside(d, w), d.index).groupby(d.setting).mean()
    assert held(b.band).between(0.87, 0.93).all() and held(b.fixed)["quiet"] > 0.93 and held(b.fixed)["loud"] < 0.87, (held(b.band), held(b.fixed))


# ---------------------------------------------------------------- summary

def summarize():
    d = pd.read_csv(OUT / "pieces.csv.gz")
    group = np.zeros(len(d), int)
    for g, (_, j) in enumerate(GroupKFold(5).split(d, groups=d.person)):
        group[j] = g
    known, new, alone = predict(d, group), predict(d, d.setting.str.split(",").str[0].to_numpy()), predict(d, group, ["agree"])
    person = lambda v: pd.Series(np.asarray(v, float), d.index).groupby([d.setting, d.person]).mean().groupby("setting").mean().reindex(SETTINGS)
    held = {"learned from other people": known.band, "learned, dataset left out": new.band, "fixed width, from the clip itself": d.clip_band, "fixed width, from other people": known.fixed}
    cover = pd.DataFrame({k: person(inside(d, v)) for k, v in held.items()})
    width = pd.DataFrame({k: person(v) for k, v in held.items()})
    ok = {k: "yes" if cover[k].iloc[:5].between(0.85, 0.95).all() else "no" for k in held}
    w, bad = weights(d), d.r < 0.5
    signs = {"predicted size of the error": known.band, "the same, dataset left out": new.band, "agreement of the 3 trainings": -d.agree, "change of the heart rate": d.rate.abs().fillna(d.rate.abs().max())}
    auc = pd.DataFrame({k: {"all settings": roc_auc_score(bad, v, sample_weight=w), **{s: roc_auc_score(bad[d.setting == s], v[d.setting == s], sample_weight=w[d.setting == s]) for s in SETTINGS}} for k, v in signs.items()}).T
    shown = known.shown == 1
    seen = pd.DataFrame({"people": d.groupby("setting").person.nunique(), "bad pieces": person(bad), "shown": person(shown),
                         "bad among the shown": pd.Series({s: np.average(bad[shown & (d.setting == s)], weights=w[shown & (d.setting == s)]) for s in SETTINGS}),
                         "good pieces hidden": pd.Series({s: np.average(~shown[~bad & (d.setting == s)], weights=w[~bad & (d.setting == s)]) for s in SETTINGS})}).reindex(SETTINGS)
    each = pd.Series(inside(d, known.band), d.index).groupby([d.setting, d.person]).mean()
    later = pd.DataFrame({"at the spike": person(inside(d, known.band, "s")), "at the spike, dataset left out": person(inside(d, new.band, "s")),
                          "people with less than 0.80 of their whole ECG inside": (each < 0.8).groupby("setting").sum(), "whole ECG, agreement as the only sign": person(inside(d, alone.band))}).reindex(SETTINGS)
    lines = ["# Can the model tell when it is wrong? (generated by scripts/knows_when_wrong.py)", "", f"{len(d)} pieces of 2 s. Limits and questions: see the script; they were fixed before the full run.", "",
             "## Answers", "", f"1. Is the band honest? **{ok['learned from other people']}**", f"2. Also on a new dataset? **{ok['learned, dataset left out']}**",
             f"3. Does it warn? **{'yes' if auc.loc['predicted size of the error', 'all settings'] >= 0.8 else 'no'}**", "",
             "## Share of the real ECG inside the band (should be 0.90; 0.85 to 0.95 is good enough)", "", cover.round(2).to_markdown(), "", "Good enough in the first five settings: " + "; ".join(f"{k}: {v}" for k, v in ok.items()) + ".", "",
             "## Half the width of the band (1 = one standard deviation of the ECG in the clip)", "", width.round(2).to_markdown(), "",
             "## AUC for bad pieces (r below 0.5)", "", auc.round(2).to_markdown(), "", "## Hiding the pieces with the largest predicted errors", "", seen.round(2).to_markdown(), "",
             "## Added after the first results: share of the real ECG inside the learned band", "", later.round(2).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["draw", "summary"], choices=["draw", "summary"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check()
    if "draw" in args.part:
        run_draw().to_csv(OUT / "pieces.csv.gz", index=False, float_format="%.4g")
        print("draw done", flush=True)
    if "summary" in args.part:
        summarize()


if __name__ == "__main__":
    main()
