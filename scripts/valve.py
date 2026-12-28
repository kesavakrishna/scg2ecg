"""The best model on 100 heart-valve patients: a dataset it has never seen, with irregular heartbeats and medical measurements.

Data: Yang et al. 2021 (https://zenodo.org/records/5279448, CC BY 4.0). 70 patients from China (CP-..) and 30 from the US (UP-..),
lying down, a wireless sensor on the breastbone, vibration and ECG lead I, 5 to 10 minutes each. Used: the part the authors call
usable, every sample at the time of its time stamp, the authors' marks of the heartbeats.

Plan, fixed before any model was run on the 90 test patients (only their real ECGs were looked at, to check the data and to place
the limits below):
  People. CP-01 to CP-05 and UP-01 to UP-05 were used to write this script. The other 90 are all scored; none is left out.
  Protocol as on FOSTER (scripts/more_people.py): clip = seconds 10 to 20, test = from second 60 to the end.
  Methods. The model that reads the clip, trained on 87 other people: the best so far. The standard: the U-Net trained on 16
    healthy people and fine-tuned on the clip. The lookup. The U-Net without a clip. Mean over 3 seeds, then over patients.
  1. Is the best model still the best? Two comparisons with the standard decide: mean r of all 90 patients, and r of single
     irregular beats, for the patients with at least 10 beats that come more than 20% early or late (without the 9 recordings
     that have no usable time stamps, where a lost piece looks like an early beat). Rule as before: 'better' = more than 0.02
     above and higher for at least two thirds of the patients, 'as good' = at most 0.02 below, otherwise 'falls short'.
  2. Can an irregular rhythm be seen in the drawn ECG? Irregular = the time from beat to beat typically changes by 5% or more
     (beat_change). Good enough = at least 90% of the irregular patients recognised, at most 10% of the regular ones falsely flagged.
  3. Can QRS, PR and QT be read off the drawn ECG? Good enough = at least as often within 10, 20 and 20 ms of the real value as when
     they are read off the 10 s of real ECG that the method needs anyway.
  In 2 and 3 the beats are found in the drawn ECG itself. For comparison the same tools get the real ECG.
  Figure: the patients with the median r of the regular and of the irregular group, 8 s from the middle of the test part.

Development (those 10 patients, one seed): mean r 0.80 for the model that reads the clip, 0.77 for the
standard, 0.72 for the lookup and 0.29 without a clip.

Writes results/valve/{patients.csv, scores.csv, summary.md, examples.png}; parts/ is not in git.
Run from the repo root:  .venv\\Scripts\\python -m scripts.valve [--part truth test summary figure]
"""
from __future__ import annotations

import argparse
import io
import json
import time
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache, partial

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import theilslopes

from scg2ecg.data import ECG_BAND, SCG_BAND, bandpass, zscore
from scg2ecg.metrics import detect_r_peaks, match_beats
from scg2ecg.paths import CACHE, RESULTS, ROOT
from scg2ecg.windows import normalize_scg, stitch_predict

from .clinical import POST, PRE, beat_corr, irregular_flags
from .external import load_models, scored
from .lookup import MARGIN, compare, verdict
from .more_people import NEW, UNET, fit_of
from .simple_models import DEV, FS, LEN, SEEDS

OUT = RESULTS / "valve"
INTERVALS = ["qrs_ms", "pr_ms", "qt_ms"]
LIMIT = {"qrs_ms": 10, "pr_ms": 20, "qt_ms": 20}
IRREGULAR = 0.05  # see beat_change()
FIRST_LOOK = [f"{h}-0{i}" for h in ("CP", "UP") for i in range(1, 6)]
NO_CLIP, REAL, CLIP = "no clip (U-Net)", "real ECG, same detector", "read off the 10 s clip"
RAW = ROOT / "data" / "external" / "valve" / "raw"  # https://zenodo.org/records/5279448, CC BY 4.0


@lru_cache(maxsize=1)
def usable() -> dict[str, tuple[float, float]]:
    """{patient: (start, length) in seconds} of the usable part, from the database's table (.xlsx, read without openpyxl)."""
    ns, out = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}", {}
    with zipfile.ZipFile(RAW / "Summary_Pub_Deidentified.xlsx") as z:
        words = ["".join(t.text or "" for t in s.iter(ns + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si")]
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(ns + "row"):
            c = {c.get("r")[0]: c.find(ns + "v").text for c in row.iter(ns + "c") if c.find(ns + "v") is not None and c.get("r")[1].isdigit()}
            name = words[int(c["A"])].strip() if "A" in c and row.find(ns + "c").get("t") == "s" else ""
            if name[:3] in ("CP-", "UP-"):
                out[name] = float(c["B"]) * 86400, float(c["C"]) * 86400  # stored as fractions of a day
    return out


def load(p: str) -> dict:
    """The usable part of patient p ("CP-07") at 500 Hz, prepared like the other datasets: x vibration (dorso-ventral), y ECG lead I, r the
    database's R-peak marks, gap where the wireless link dropped more than 20 ms (every sample is put at the time of its time
    stamp, and a dropout is bridged by a straight line; stamped is False for the 9 recordings without usable time stamps)."""
    path = CACHE / f"valve_{p}.npz"
    if not path.exists():
        with zipfile.ZipFile(RAW / "MAT_Files.zip") as z:
            m = loadmat(io.BytesIO(z.read(f"MAT_Files/{p}-Vectors.mat")))
        with zipfile.ZipFile(RAW / "JSON_Files.zip") as z:
            marks = json.loads(z.read(f"JSON_Files/{p}-ECG.json"))["LARA_R_Peaks"]  # "00:00:09.6054" = sample number (from 1) / fs
        get = lambda k: m[next(c for c in m if k in c)].ravel().astype(np.float64)
        fs, t = 512 if p >= "UP-22" else 256, get("Timestamp") / 1000
        stamped = bool((np.diff(t) > 0).all())
        t = t if stamped else np.arange(len(t)) / fs
        a, b = (int(s * fs) for s in np.cumsum(usable()[p]))
        b = min(b, len(t))
        at = np.arange(t[a], t[b - 1], 1 / FS)
        ecg, acc = (np.interp(at, t[a:b], get(k)[a:b] - np.median(get(k)[a:b])) for k in ("ECG_LARA", "Accel_LN_Z"))
        r = np.array([round(sum(float(v) * w for v, w in zip(s.split(":"), (3600, 60, 1))) * fs) - 1 for s in marks])
        r = np.unique(np.round((t[r[(r >= a) & (r < b)]] - t[a]) * FS).astype(np.int64))  # CP-55: the whole list is stored twice
        gap = np.round((t[a:b - 1][np.diff(t[a:b]) > 0.02] - t[a]) * FS).astype(np.int64)
        y = zscore(bandpass(ecg, *ECG_BAND, FS))
        r = without_drift(r, y) if p.startswith("UP") and stamped else r
        np.savez(path, x=normalize_scg(bandpass(acc, *SCG_BAND, FS), FS), y=y, r=r[(r >= 0) & (r < len(at))], gap=gap, stamped=stamped)
    return dict(np.load(path))


def without_drift(r: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The marks of the US recordings with time stamps run about 0.005% slow: 12 to 26 ms late at the end. Moves them by the straight
    line through their distances to the peaks that the usual detector finds. (Found after the first scores; see docs/23_valve_patients.md.)"""
    own = detect_r_peaks(y, FS)
    off = own[np.abs(own[:, None] - r).argmin(0)] - r
    near = np.abs(off) < 30  # 60 ms
    slope, start, *_ = theilslopes(off[near], r[near])
    return np.round(r + start + slope * r).astype(np.int64)


# ---------------------------------------------------------------- measuring an ECG

def measure(y: np.ndarray, r: np.ndarray, use: np.ndarray) -> dict:
    """QRS, PR and QT in ms: the median over up to 60 averages of 3 neighbouring beats (of r[use]). Noise makes the QT of single beats
    read too short, and one average of all beats is, now and then, measured completely wrong. Peak prominence (Emrich et al. 2024)
    instead of the wavelets of scripts/clinical.py, which jump between waves on the unusual beats of these patients."""
    if use.sum() < 3:
        return dict.fromkeys(INTERVALS, np.nan)
    L = int(np.median(np.diff(r)))
    a, k = int(0.35 * L), r[use]
    beats = np.array([y[i - a:i - a + L] for i in k if i >= a and i + L - a <= len(y)])
    if len(beats) < 3:
        return dict.fromkeys(INTERVALS, np.nan)
    at = np.linspace(0, len(beats) - 3, min(60, len(beats) - 2)).astype(int)
    beats = np.array([beats[i:i + 3].mean(0) for i in at])
    beats -= np.linspace(beats[:, 0], beats[:, -1], L).T  # both ends at height 0
    # one after the other with a flat stretch before each: neurokit looks for the T wave only up to half way to the next R-peak
    beats = np.pad(np.tile(beats, (-(-12 // len(beats)), 1)), ((0, 0), (L - 2 * a, 0)))
    try:
        w = nk.ecg_delineate(beats.ravel().astype(float), rpeaks=L - a + beats.shape[1] * np.arange(len(beats)), sampling_rate=FS, method="prominence")[1]
    except Exception:  # neurokit raises when it finds no waves at all
        return dict.fromkeys(INTERVALS, np.nan)
    on, off, p, t = (np.array([np.nan] * (len(beats) - len(w[k])) + w[k], float) for k in ("ECG_R_Onsets", "ECG_R_Offsets", "ECG_P_Onsets", "ECG_T_Offsets"))  # it leaves out a first wave at 0
    p[(on - p) * 1000 / FS < 80] = np.nan  # too close to be a P wave
    return {c: float(pd.Series(v).median()) * 1000 / FS for c, v in zip(INTERVALS, (off - on, on - p, t - on))}


def rhythm(r: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per beat: does it come more than 20% too early or late? And is its interval known (no dropout in it)?"""
    lost = np.searchsorted(gap, r)
    return irregular_flags(r), np.diff(lost, prepend=-1) == 0  # the first beat has no interval


def beat_change(r: np.ndarray, gap: np.ndarray) -> float:
    """Typical change from one beat interval to the next, as a share of the interval. In the real ECGs it is at most 3% (48 of the 91
    patients with time stamps) or above 10% (35, as in atrial fibrillation), seldom between. A median: a few beats that the detector
    misses do not matter."""
    rr, known = np.diff(r), rhythm(r, gap)[1][1:]
    both = known[1:] & known[:-1]
    return float(np.median(np.abs(np.diff(rr))[both]) / np.median(rr)) if both.sum() >= 20 else np.nan


def ordinary(r, gap) -> np.ndarray:
    """Beats that are neither early nor late, nor followed by such a beat."""
    odd, _ = rhythm(r, gap)
    return ~odd & ~np.append(odd[1:], False)


def split(d: dict) -> tuple[tuple, dict]:
    """The clip (seconds 10 to 20) and the test part (from second 60), as on FOSTER."""
    c = 10 * FS
    return (d["x"][c:2 * c], d["y"][c:2 * c]), {"x": d["x"][6 * c:], "y": d["y"][6 * c:], "stamped": bool(d["stamped"]), **{k: d[k][d[k] >= 6 * c] - 6 * c for k in ("r", "gap")}}


def judge(t: dict, p: np.ndarray) -> dict:
    """Scores of a drawn ECG p on the test part t. Its rhythm and intervals are read off p alone, at the beats the usual detector finds in it."""
    r, own = t["r"], detect_r_peaks(p, FS)
    odd, inside = np.logical_and(*rhythm(r, t["gap"])), (r > PRE) & (r < len(p) - POST)
    shape, found = beat_corr(t["y"], p, r[inside]), np.isin(np.arange(len(r)), match_beats(r, own, FS)[0])
    out = scored({}, t, p) | {"beat_r_regular": np.median(shape[~odd[inside]]), "beat_change": beat_change(own, t["gap"])}
    if odd.sum() >= 10 and t["stamped"]:
        out |= {"beat_r_irregular": np.median(shape[odd[inside]]), "irregular_found": found[odd].mean()}
    return out | measure(p, own, ordinary(own, t["gap"]))


def truth(p: str) -> dict:
    """The real ECG of patient p: rhythm by the database's marks, intervals of the test part, of its halves and of the clip."""
    d = load(p)
    (_, y), t = split(d)
    r, half, c = t["r"], len(t["y"]) // 2, 10 * FS
    (odd, known), use = rhythm(r, t["gap"]), ordinary(r, t["gap"])
    clip_r = d["r"][(d["r"] >= c) & (d["r"] < 2 * c)] - c
    parts = {"": (t["y"], r, use), "_half1": (t["y"], r, use & (r < half)), "_half2": (t["y"], r, use & (r >= half)), "_clip": (y, clip_r, np.ones(len(clip_r), bool))}
    return {"patient": p, "minutes": len(t["y"]) / FS / 60, "beats": len(r), "hr": 60 * FS / np.median(np.diff(r)), "dropouts": len(t["gap"]), "stamped": t["stamped"],
            "beat_change": beat_change(r, t["gap"]), "irregular_beats": int((odd & known).sum()), **{c + k: v for k, a in parts.items() for c, v in measure(*a).items()}}


def check():
    """Planted beats: one that comes early and one interval with a dropout must be recognised as such; a T wave 40 ms later must
    lengthen the measured QT by about 40 ms."""
    r = 1000 + 400 * np.arange(40)
    r[20] -= 150
    odd, known = rhythm(r, np.array([r[30] - 50]))
    assert np.flatnonzero(odd).tolist() == [20, 21] and np.flatnonzero(~known).tolist() == [0, 30]
    y = np.convolve(np.isin(np.arange(17000), r), np.hanning(9), "same")
    assert np.abs(without_drift(np.round(r * 1.00005 + 1).astype(int), y) - r).max() <= 1
    wave = lambda at, width, height: height * np.exp(-0.5 * ((np.arange(-150, 250) - at * FS / 1000) / (width * FS / 1000)) ** 2)
    qt = []
    for late in (0, 40):
        beat = wave(-150, 18, 0.15) + wave(0, 9, 1) - wave(26, 9, 0.25) + wave(250 + late, 32, 0.3)
        qt.append(measure(np.tile(beat, 40), 150 + 400 * np.arange(40), np.ones(40, bool))["qt_ms"])
    assert 30 <= qt[1] - qt[0] <= 50, qt


# ---------------------------------------------------------------- the test

part = lambda model, seed: OUT / "parts" / f"{model} {seed}.csv"


def run_truth(people=None):
    """The real ECGs, and what the same tools find when they get the real ECG instead of a drawn one. No model."""
    people = people or [p for p in usable() if p not in FIRST_LOOK]
    pd.DataFrame(map(truth, people)).to_csv(OUT / "patients.csv", index=False)
    rows = [judge(t, t["y"]) for t in (split(load(p))[1] for p in people)]
    pd.DataFrame(rows).assign(patient=people, model=REAL, seed=0).to_csv(part(REAL, 0), index=False)


def one_test(job):
    model, seed, people = job
    fit = (lambda clips, _: partial(stitch_predict, load_models("unet")[seed], length=LEN, device=DEV)) if model == NO_CLIP else fit_of(model, seed)
    t0, rows = time.time(), []
    for p in people:
        clip, t = split(load(p))
        rows.append({"patient": p, "model": model, "seed": seed, **judge(t, fit([clip], None)(t["x"]))})
    pd.DataFrame(rows).to_csv(part(model, seed), index=False)
    print(f"{model}, seed {seed}: {len(people)} patients ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_test(people=None):
    """Resumable, about 40 minutes."""
    people = people or [p for p in usable() if p not in FIRST_LOOK]
    for job in [(m, k, people) for k in SEEDS for m in (NEW, UNET, NO_CLIP)] + [("lookup", 0, people)]:
        if not part(*job[:2]).exists():
            one_test(job)
    pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob("*.csv")))).to_csv(OUT / "scores.csv", index=False)


# ---------------------------------------------------------------- summary

def summarize():
    real, d = pd.read_csv(OUT / "patients.csv").set_index("patient"), pd.read_csv(OUT / "scores.csv")
    models, by = [NEW, UNET, "lookup", NO_CLIP], {m: g.groupby("patient").mean(numeric_only=True) for m, g in d.groupby("model")}  # mean over seeds
    table = lambda x, digits=2: pd.DataFrame(x).T.infer_objects().round(digits).to_markdown()
    shape = {m: {"mean r": by[m].r.mean(), "median r": by[m].r.median(), "patients with r > 0.8": (by[m].r > 0.8).sum(), "beats found": by[m].beat_se.mean(), "beats that are real": by[m].beat_ppv.mean(),
                 "R-peak off by, ms": by[m].r_timing_abs_ms.median(), "r of the average beat": by[m].template_r.mean(), "r of single beats, regular": by[m].beat_r_regular.mean(),
                 "r of single beats, irregular": by[m].beat_r_irregular.mean(), "irregular beats found": by[m].irregular_found.mean()} for m in models}
    rows = {}
    for name, col in (("r, all patients", "r"), ("r of single irregular beats", "beat_r_irregular")):
        for other in (UNET, "lookup"):
            c = compare(by[NEW][col], by[other][col])
            rows[f"{name}, against {other}"] = {"patients": c["people"], NEW: c["lookup"], "other": c["fine-tuned U-Net"], "difference": c["difference"], "95%": c["95% interval"], "higher for": c["lookup better"], "verdict": verdict(c)}
    odd, seen, near = real.beat_change >= IRREGULAR, {}, {}
    for m in (REAL, *models):
        change = d[d.model == m].pivot(index="patient", columns="seed", values="beat_change").reindex(real.index)
        hit, false = ((change >= IRREGULAR)[who].mean().mean() for who in (odd, ~odd))
        seen[m] = {"irregular patients recognised": f"{hit:.0%}", "regular patients falsely flagged": f"{false:.0%}", "good enough": "yes" if hit >= 0.9 and false <= 0.1 else "no",
                   "Spearman with the real beat-to-beat change": change.mean(axis=1).corr(real.beat_change, method="spearman")}
    for c in INTERVALS:
        ref = real[c][~odd] if c == "pr_ms" else real[c]  # an irregular rhythm often has no P wave
        ref = ref.dropna()
        others = pd.Series({p: ref.drop(p).median() for p in ref.index})
        errors = {m: (d[d.model == m].pivot(index="patient", columns="seed", values=c).reindex(ref.index)).sub(ref, axis=0) for m in (*models, REAL)}
        errors |= {CLIP: (real[f"{c}_clip"].reindex(ref.index) - ref).to_frame(), "real ECG, first against second half": (real[f"{c}_half1"] - real[f"{c}_half2"]).reindex(ref.index).to_frame(),
                   "everybody the median of the others": (others - ref).to_frame()}
        within = {m: (e.abs() <= LIMIT[c]).mean().mean() for m, e in errors.items()}
        for m, e in errors.items():
            near[f"{c[:-3].upper()}, {m}"] = {"patients": len(ref), "limit, ms": LIMIT[c], "within the limit": f"{within[m]:.0%}", "good enough": "" if m not in models else "yes" if within[m] >= within[CLIP] else "no",
                                         "typical error, ms": e.abs().mean(axis=1).median(), "typical bias, ms": e.mean(axis=1).median()}
    groups = {}
    for name, who in (("China (CP)", real.index[real.index.str.startswith("CP")]), ("US (UP)", real.index[real.index.str.startswith("UP")]), ("regular rhythm", real.index[~odd]), ("irregular rhythm", real.index[odd])):
        groups[name] = {"patients": len(who), **{m: by[m].r.reindex(who).mean() for m in models}}
    lines = ["# The best model on heart-valve patients (generated by scripts/valve.py)", "",
             f"{len(real)} patients on whom no model was run before, {real.minutes.sum() / 60:.1f} hours of test data. Clip: 10 s. Mean over 3 seeds, then over patients.", "",
             "## 1. The drawn ECG against the real one", "", table(shape), "", table(rows, 3), "",
             f"Rule fixed in advance: 'better' = more than {MARGIN} above and higher for at least two thirds of the patients; 'as good' = at most {MARGIN} below. The comparison with {UNET} decides.", "",
             "## 2. Can the rhythm be read off the drawn ECG?", "", f"{odd.sum()} of {len(real)} patients have an irregular rhythm: the time from beat to beat typically changes by {IRREGULAR:.0%} or more.", "", table(seen), "", "Good enough: at least 90% recognised and at most 10% falsely flagged.", "",
             "## 3. Medical measurements", "", table(near, 1), "", f"PR only for the {(~odd).sum()} patients with a regular rhythm. What cannot be measured counts as outside the limit. Good enough: at least as often within it as {CLIP}.", "",
             "## 4. Mean r by hospital and rhythm (description only)", "", table(groups), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """8 s from the middle of the test part, for the patients with the median r of the regular and of the irregular group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, SURFACE
    odd, d = pd.read_csv(OUT / "patients.csv").set_index("patient").beat_change >= IRREGULAR, pd.read_csv(OUT / "scores.csv")
    r = d[d.model == NEW].groupby("patient").r.mean().sort_values()
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, facecolor=SURFACE)
    for ax, (name, who) in zip(axes, (("Regular heartbeat", r[~odd[r.index]]), ("Irregular heartbeat", r[odd[r.index]]))):
        p = who.index[len(who) // 2]
        clip, t = split(load(p))
        w = slice(len(t["y"]) // 2, len(t["y"]) // 2 + 8 * FS)
        ax.plot(np.arange(8 * FS) / FS, t["y"][w], color=INK, lw=1.4, label="real ECG")
        ax.plot(np.arange(8 * FS) / FS, fit_of(NEW, 0)([clip], None)(t["x"])[w], color=BLUE, lw=1.2, label="drawn from the vibration")
        ax.set_title(f"{name}: patient {p}, r {who[p]:.2f} (the median of {len(who)})", fontsize=10, loc="left", color=INK)
        ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, labelcolor=INK2, ncol=2)
        ax.set_facecolor(SURFACE)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[-1].set_xlabel("seconds", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"truth": run_truth, "test": run_test, "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    check()
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
