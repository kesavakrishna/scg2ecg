"""Calibration without a neural network: look every moment up in the person's own clip.

Method. For each moment of new SCG, compare the 400 ms around it with the 400 ms around every moment of the person's
calibration clip, and average the ECG recorded at the most similar moments (softmax over minus the squared distance, i.e.
one attention head whose keys and values are the clip itself). Nothing is trained; no other person's data is used.

Why. In a trial on the 16 CEBS development people this gave r 0.937 / 0.952 with 3 / 10 s of ECG, against 0.934 / 0.965
for the fine-tuned U-Net. Its setting was the best of 15 tried on those same people (window +-200 or +-400 ms of SCG, or
the U-Net's inner features at 3 depths; 3 temperatures each; r with 3 s ranged from 0.68 to 0.93), so CEBS cannot confirm it.

Plan, fixed before the lookup was run on either of the other two datasets (committed with this file):
  setting    as in the trial: +-200 ms, every 4th sample, temperature 0.25 x the median nearest distance per 8 s.
  sst        SensSmartTech, exactly as scripts/heart_rate.py: 31 people, calibrated on 10 s at rest (rest_10s) or on
             that plus 10 s after exercise (rest_fast); tested on the other recordings.
  rhc        heart-failure patients, exactly as scripts/rhc.py (A2): first visits, clips of 10 and 30 s.
  cebs       the 16 development people again, 3, 10 and 30 s; with 30 s also irregular beats and intervals, as in
             scripts/clinical.py.
  against    the fine-tuned U-Net's stored scores: same clips, same test data, compared person by person.
  rule       four comparisons decide: the new sensor at rest (rest_10s), after exercise (rest_10s; rest_fast), patients
             (10 s). In each, the lookup is 'as good' if its mean r is at most 0.02 below the fine-tuned U-Net's.
             Everything else is description. No setting is changed after seeing these results.

Writes results/lookup/{cebs,sst,rhc,beats}.csv and summary.md.
Run from the repo root:  .venv\\Scripts\\python -m scripts.lookup [--part cebs sst rhc beats summary]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import torch

from scg2ecg.metrics import detect_r_peaks, match_beats, pearson
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments

from . import rhc
from .calibration import calib_segment, scored, test_segments
from .clinical import beat_corr, delineate, irregular_flags
from .external import load_rec, recordings
from .external import scored as scored_sst
from .simple_models import DEV, FS

OUT = RESULTS / "lookup"
HALF, EVERY, SCALE, CHUNK = int(0.2 * FS), 4, 0.25, 2048  # CHUNK queries at 250 Hz = 8 s
MARGIN = 0.02


@torch.no_grad()
def lookup(clips: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """clips: [(SCG, ECG), ...] of one person; x: new SCG, all at FS. Returns the looked-up ECG, as long as x.
    keep: True for the moments of a single clip that may be looked up."""
    windows = lambda a: torch.from_numpy(a).to(DEV).unfold(0, 2 * HALF + 1, 2)[:, ::EVERY]
    K = torch.cat([windows(cx) for cx, _ in clips])
    V = torch.cat([torch.from_numpy(cy).to(DEV)[HALF:len(cy) - HALF][::2] for _, cy in clips])
    if keep is not None:
        keep = torch.from_numpy(keep[HALF:len(keep) - HALF][::2].copy()).to(DEV)
        K, V = K[keep], V[keep]
    mu, sd = K.mean(0), K.std(0) + 1e-6
    K, q, out = (K - mu) / sd, windows(np.pad(x, HALF)), []
    for i in range(0, len(q), CHUNK):
        d = torch.cdist((q[i:i + CHUNK] - mu) / sd, K) ** 2
        out.append(torch.softmax(-d / (2 * SCALE * d.min(1).values.median()), 1) @ V)
    return np.interp(np.arange(len(x)), np.arange(0, len(x), 2), torch.cat(out).cpu().numpy()).astype(np.float32)


def check():
    """Planted case: beats at irregular times, ECG spike 60 ms before the vibration. The lookup must learn the delay from
    the clip, and must fail when the clip comes from a 'person' with another delay."""
    rng = np.random.default_rng(0)
    n, beats = 40 * FS, np.cumsum(rng.uniform(0.7, 1.1, 60) * FS).astype(int)
    imp = np.zeros(n)
    imp[beats[beats < n - FS]] = 1
    t = np.arange(-50, 51) / FS
    pulse = lambda f, w: np.exp(-(t / w) ** 2) * np.cos(2 * np.pi * f * t)
    x = (np.convolve(imp, pulse(25, 0.03), "same") + 0.05 * rng.standard_normal(n)).astype(np.float32)
    ecg = lambda ms: np.roll(np.convolve(imp, pulse(5, 0.02), "same"), -ms * FS // 1000).astype(np.float32)
    c, y = 10 * FS, ecg(60)
    assert pearson(y[c:], lookup([(x[:c], y[:c])], x[c:])) > 0.95
    assert pearson(y[c:], lookup([(x[:c], ecg(120)[:c])], x[c:])) < 0.3


# ---------------------------------------------------------------- the three datasets
# fit(clips, fold) returns a function from new SCG to ECG, so other methods can be tested on the same clips and recordings
# (scripts/in_context.py). fold: number of the CEBS fold, None on the other datasets.

def fit_lookup(clips, fold):
    return partial(lookup, clips)


def run_cebs(fit=fit_lookup, people=None) -> pd.DataFrame:
    rows = []
    for k, fold in enumerate(get_splits()["folds"]):
        for s in (fold["test"] if people is None else [p for p in fold["test"] if p in people]):
            test = test_segments(s)
            for c in (3, 10, 30):
                clip = load_segments([calib_segment(s, c)], FS)[0]
                draw = fit([(clip["x"], clip["y"])], k)
                rows.append(scored({"subject": s, "calib_s": c}, test, [draw(t["x"]) for t in test]))
    return pd.DataFrame(rows)


def run_sst(fit=fit_lookup, people=None, load=load_rec) -> pd.DataFrame:
    rows, recs = [], recordings()
    for s, g in (recs if people is None else recs[recs.subject.isin(people)]).groupby("subject"):
        rest, fast = g[g.state == "B"].file.tolist(), g[g.state == "A"].file.tolist()
        if len(rest) < 2 or len(fast) < 2:
            continue
        data = {int(r.file): load(r._asdict()) for r in g.itertuples()}
        a, b = [(data[f]["x"][:10 * FS], data[f]["y"][:10 * FS]) for f in (rest[0], fast[0])]
        for name, clips in (("rest_10s", [a]), ("rest_fast", [a, b])):
            draw = fit(clips, None)
            rows += [scored_sst({"subject": s, "file": f, "state": "B" if f in rest else "A", "method": name}, data[f],
                                draw(data[f]["x"])) for f in rest[1:] + fast[1:]]
    return pd.DataFrame(rows)


def run_rhc(fit=fit_lookup, people=None) -> pd.DataFrame:
    rows, c0 = [], rhc.CAL_START_S * FS
    recs = pd.read_csv(rhc.OUT / "records.csv")
    for row in recs[(recs.visit == 1) & (True if people is None else recs.patient.isin(people))].itertuples():
        d = rhc.load(row.record)
        test = rhc.cut(d, rhc.TEST_START_S * FS, (rhc.TEST_START_S + rhc.TEST_LEN_S) * FS)
        for c in (10, 30):
            clip = rhc.cut(d, c0, c0 + c * FS)
            rows.append(rhc.scored({"record": row.record, "patient": row.patient, "calib_s": c}, test,
                                   fit([(clip["x"], clip["y"])], None)(test["x"])))
    return pd.DataFrame(rows)


def person_beats(s: int) -> list[dict]:
    """Irregular beats and intervals for one CEBS person with the 30 s clip, scored as in scripts/clinical.py."""
    clip, per = load_segments([calib_segment(s, 30)], FS)[0], []
    for t in test_segments(s):
        x = lookup([(clip["x"], clip["y"])], t["x"])
        real = delineate((None, t["y"], t["r"]))[1]
        d = delineate((None, x, t["r"]))[1].merge(real, on="r", suffixes=("", "_real"))
        d["irregular"] = irregular_flags(real.r.to_numpy())[np.searchsorted(real.r, d.r)]
        d["beat_r"] = beat_corr(t["y"], x, d.r.to_numpy())
        d["present"] = np.isin(np.arange(len(d)), match_beats(d.r.to_numpy(), detect_r_peaks(x, FS), FS)[0])
        per.append(d)
    d = pd.concat(per, ignore_index=True)
    mae = {f"{c}_beat_mae": float(np.nanmedian(np.abs(d[c] - d[f"{c}_real"]))) for c in ("qrs_ms", "pr_ms", "qt_ms")}
    return [{"subject": s, "irregular": bool(i), "beats": len(g), "present": g.present.mean(), "beat_r": g.beat_r.median(), **mae}
            for i, g in d.groupby("irregular")]


def run_beats() -> pd.DataFrame:
    with ProcessPoolExecutor(4) as pool:
        return pd.DataFrame([r for part in pool.map(person_beats, get_splits()["dev"]) for r in part])


# ---------------------------------------------------------------- summary

def compare(look: pd.Series, net: pd.Series) -> dict:
    """Two Series of r indexed by person."""
    d = (look - net.reindex(look.index)).dropna()
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return {"people": len(d), "lookup": look[d.index].mean(), "fine-tuned U-Net": net[d.index].mean(),
            "difference": d.mean(), "95% interval": "{:+.3f} to {:+.3f}".format(*np.percentile(boot, [2.5, 97.5])),
            "lookup better": f"{(d > 0).sum()} of {len(d)}", "worst person, lookup": look[d.index].min(),
            "worst person, U-Net": net[d.index].min()}


def verdict(c: dict) -> str:
    """The rule of the later steps, for a result of compare()."""
    won = int(c["lookup better"].split(" of ")[0])
    return "better" if c["difference"] > MARGIN and 3 * won >= 2 * c["people"] else "as good" if c["difference"] >= -MARGIN else "falls short"


def summarize():
    cebs, sst, rh = (pd.read_csv(OUT / f"{n}.csv") for n in ("cebs", "sst", "rhc"))
    parts = pd.read_csv(RESULTS / "calibration_parts" / "parts.csv").query("part == 'all'")
    cal = pd.read_csv(RESULTS / "calibration" / "per_person.csv").query("method == 'unet_finetune'")
    hr = pd.read_csv(RESULTS / "heart_rate" / "per_recording.csv")
    tr = pd.read_csv(rhc.OUT / "transfer.csv").query("visit == 1 and method == 'unet_finetune'")
    # per recording first (mean over the U-Net's seeds), then per person
    rec = lambda d, m, state: d[(d.method == m) & (d.state == state)].groupby(["subject", "file"]).r.mean().groupby("subject").mean()
    pat = lambda d, c: d[d.calib_s == c].groupby("patient").r.mean()
    main = {"new sensor, at rest (10 s)": compare(rec(sst, "rest_10s", "B"), rec(hr, "rest_10s", "B")),
            "after exercise, rest clip only": compare(rec(sst, "rest_10s", "A"), rec(hr, "rest_10s", "A")),
            "after exercise, rest + exercise clip": compare(rec(sst, "rest_fast", "A"), rec(hr, "rest_fast", "A")),
            "heart-failure patients (10 s)": compare(pat(rh, 10), pat(tr, 10))}
    one = lambda c: cebs[cebs.calib_s == c].set_index("subject").r
    rest = {"new sensor, at rest, rest + exercise clip": compare(rec(sst, "rest_fast", "B"), rec(hr, "rest_fast", "B")),
            "heart-failure patients (30 s)": compare(pat(rh, 30), pat(tr, 30)),
            "CEBS (3 s)": compare(one(3), parts[parts.calib_s == 3].groupby("subject").r.mean()),
            "CEBS (10 s)": compare(one(10), parts[parts.calib_s == 10].groupby("subject").r.mean()),
            "CEBS (30 s)": compare(one(30), cal[cal.calib_s == 30].groupby("subject").r.mean())}
    tab = lambda d: pd.DataFrame(d).T.infer_objects().round(3).to_markdown()
    M = ["r", "beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r", "r_amp_ratio"]
    both = {}
    for name, look, net, who in (
            ("new sensor, at rest (10 s)", sst.query("method == 'rest_10s' and state == 'B'"), hr.query("method == 'rest_10s' and state == 'B'"), "subject"),
            ("after exercise, rest + exercise clip", sst.query("method == 'rest_fast' and state == 'A'"), hr.query("method == 'rest_fast' and state == 'A'"), "subject"),
            ("heart-failure patients (10 s)", rh.query("calib_s == 10"), tr.query("calib_s == 10"), "patient")):
        for label, d in (("lookup", look), ("U-Net", net)):
            both[(name, label)] = d.groupby(who)[M].mean().mean()
    irr = tr[tr.calib_s == 10].groupby("record")[["beat_r_regular", "beat_r_irregular"]].mean()
    lirr = rh[rh.calib_s == 10].set_index("record")[["beat_r_regular", "beat_r_irregular"]]
    verdicts = [f"- {k}: {'as good' if v['difference'] >= -MARGIN else 'falls short'} ({v['difference']:+.3f})" for k, v in main.items()]
    lines = ["# A lookup in the person's own clip against the fine-tuned U-Net (generated by scripts/lookup.py)", "",
             "r per person, then averaged. Same clips and test data for both. 95% interval: bootstrap over people of the mean "
             "difference (lookup minus U-Net).", "", "## The four planned comparisons", "", tab(main), "",
             f"Rule fixed in advance: 'as good' = mean r at most {MARGIN} below the fine-tuned U-Net.", "", *verdicts, "",
             "## The rest (description only; the lookup's setting was chosen on these CEBS people)", "", tab(rest), "",
             "## Other scores", "", pd.DataFrame(both).T[M].round(3).to_markdown(), "",
             "Patients, 10 s, median over recordings of the median beat correlation: regular beats "
             f"{lirr.beat_r_regular.median():.2f} (U-Net {irr.beat_r_regular.median():.2f}), irregular beats "
             f"{lirr.beat_r_irregular.median():.2f} (U-Net {irr.beat_r_irregular.median():.2f}).", ""]
    if (OUT / "beats.csv").exists():
        b = pd.read_csv(OUT / "beats.csv")
        c = pd.read_csv(RESULTS / "clinical" / "per_person.csv")
        ci = pd.read_csv(RESULTS / "clinical" / "irregular.csv")
        cols = ["qrs_ms_beat_mae", "pr_ms_beat_mae", "qt_ms_beat_mae"]
        rows = {"lookup": {**b[~b.irregular][cols].mean(), "beat_r, regular": b[~b.irregular].beat_r.median(),
                           "beat_r, irregular": b[b.irregular].beat_r.median(),
                           "irregular beats found": np.average(b[b.irregular].present, weights=b[b.irregular].beats)}}
        for m in ("unet_finetune_30s", "avg_beat_own_30s"):
            i = ci[ci.method == m]
            rows[m] = {**c[c.method == m].groupby("subject")[cols].mean().mean(), "beat_r, regular": i[~i.irregular].beat_r.median(),
                       "beat_r, irregular": i[i.irregular].beat_r.median(),
                       "irregular beats found": np.average(i[i.irregular].present, weights=i[i.irregular].beats)}
        lines += ["## CEBS with 30 s: irregular beats and intervals (as in results/clinical)", "",
                  pd.DataFrame(rows).T.round(3).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parts = {"cebs": run_cebs, "sst": run_sst, "rhc": run_rhc, "beats": run_beats, "summary": summarize}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check()
    for p in args.part:
        rows = parts[p]()
        if rows is not None:
            rows.to_csv(OUT / f"{p}.csv", index=False)
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
