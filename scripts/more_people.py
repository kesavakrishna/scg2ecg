"""Does the model that reads the calibration clip (scripts/in_context.py) get better with many more people, real exercise
and real patients?

So far it learned from 16 healthy people lying still (CEBS), plus simulated hearts. Here the same model with the same recipe
learns from up to 87 people: 16 from CEBS, 32 from SensSmartTech, whose recordings after exercise count as another state of
the heart, and 39 heart-failure patients (SCG-RHC, the first 11 minutes of each recording). Every training example draws one
of them at random.

Plan, fixed before any of these models was trained:
  Unseen people. Four groups; each is scored by models trained on everybody else (3 seeds): the CEBS folds, the 27
    SensSmartTech people not used for development, and the 38 patients. Same clips, recordings and scores as scripts/lookup.py.
  A new dataset. FOSTER (Parlato et al. 2025, https://osf.io/3u6yb/, CC BY 4.0): 40 healthy people sitting, about 7 minutes
    each, another sensor, and ECG lead II where every other dataset here has lead I. No model has been run on it yet; only the
    heartbeat detection was looked at. Scored by models trained on all 87 people: clip = seconds 10 to 20, test = from second 60.
  Compared with (a) the same model trained on CEBS people only: do more people help? (b) a plain U-Net trained on the same
    people and simulated hearts, then fine-tuned on the clip: is it the people or the reading? (c) the U-Net trained on CEBS
    and fine-tuned, the standard so far. On FOSTER also the lookup.
  Five deciding settings: SensSmartTech at rest (10 s clip), after exercise with the rest clip, after exercise with both clips,
    patients (10 s), FOSTER (10 s). Mean r per person over seeds, then recordings. Rule as before: 'better' = more than 0.02
    above and higher for at least two thirds of the people, 'as good' = at most 0.02 below, otherwise 'falls short'.
    Patients with 30 s and CEBS: description only.

Development (4 SensSmartTech people who are not scored here, and CEBS 12 and 13; one model trained on the rest): r 0.85 at
rest, 0.76 after exercise with the rest clip, 0.79 with both, against about 0.81, 0.65 and 0.72 with CEBS people only. Training
twice as long did not help (0.85, 0.73, 0.79), so the recipe is unchanged.

Writes results/more_people/{sst, rhc, cebs, foster}.csv and summary.md; weights (*.pt) and parts/ are not in git.
Run from the repo root:  .venv\\Scripts\\python -m scripts.more_people [--part train test control why summary figure]
"""
from __future__ import annotations

import argparse
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from scg2ecg.data import ECG_BAND, SCG_BAND, bandpass, zscore
from scg2ecg.metrics import detect_r_peaks
from scg2ecg.paths import CACHE, RESULTS, ROOT
from scg2ecg.splits import get_splits
from scg2ecg.windows import normalize_scg, stitch_predict

from . import in_context, lookup, rhc
from .external import load_models, load_rec, recordings, scored
from .heart_rate import finetune_clips
from .in_context import MARGIN
from .pooled import SST_TUNE
from .simple_models import DEV, FS, LEN, SEEDS, segs

OUT = RESULTS / "more_people"
FOSTER = ROOT / "data" / "external" / "foster" / "raw" / "FOSTER_dataset_CSV.zip"  # https://osf.io/3u6yb/, CC BY 4.0
HERE = "../more_people/"  # where in_context.model() finds the new weights
NEW, SAME, STEP3, UNET = "reads the clip, all people", "fine-tuned, all people", "reads the clip, CEBS people", "fine-tuned, CEBS people"


def load(person: str) -> list[dict]:
    """All training recordings of "cebs 5", "sst 7" or "rhc 107". Recordings after exercise count as another state of the heart."""
    kind, k = person.split()
    if kind == "cebs":
        return segs([int(k)], "all")
    if kind == "sst":
        return [{**load_rec(r), "state": int(r["state"] == "A")} for r in recordings().query("subject == @k", local_dict={"k": int(k)}).to_dict("records")]
    recs, out = pd.read_csv(rhc.OUT / "records.csv"), []  # patients: the same minutes that are used for the clip and the test
    for r in recs[recs.patient == int(k)].record:
        d = rhc.cut(rhc.load(r), 0, (rhc.TEST_START_S + rhc.TEST_LEN_S) * FS)
        out.append({c: d[c].copy() for c in ("x", "y", "r")})  # copies: a slice would keep the whole recording in memory
    return out


def everybody() -> dict:
    return {"cebs": get_splits()["dev"], "sst": sorted(recordings().subject.unique()),
            "rhc": sorted(pd.read_csv(rhc.OUT / "records.csv").patient.unique())}


def names(people: dict) -> list[str]:
    return [f"{kind} {k}" for kind, ks in people.items() for k in ks]


def foster(k: int) -> dict:
    """Person k of FOSTER, prepared like the other datasets: chest vibration (dorso-ventral), ECG (lead II here), R-peaks, at 500 Hz."""
    path = CACHE / f"foster_{k:03d}.npz"
    if not path.exists():
        with zipfile.ZipFile(FOSTER) as z, z.open(f"sub{k:03d}.csv") as f:
            raw = pd.read_csv(f, usecols=["ECG", "ACC"])
        ecg, acc = (resample_poly(raw[c].to_numpy(np.float64) - raw[c].median(), 1, 20) for c in ("ECG", "ACC"))  # from 10 kHz
        y = zscore(bandpass(ecg, *ECG_BAND, FS))
        np.savez(path, x=normalize_scg(bandpass(acc, *SCG_BAND, FS), FS).astype(np.float32), y=y.astype(np.float32), r=detect_r_peaks(y, FS))
    return dict(np.load(path))


def left_out() -> list[dict]:
    """4 groups of people, each scored by models that never saw them: the CEBS folds, the 27 SensSmartTech people not used for
    development, and the patients (first visits) in the groups of scripts/rhc.py (B5)."""
    split = lambda ks: np.array_split(np.random.default_rng(20261119).permutation(np.array(ks)), 4)
    sst, patients = (sorted(pd.read_csv(lookup.OUT / f"{t}.csv")[c].unique()) for t, c in (("sst", "subject"), ("rhc", "patient")))
    return [{"cebs": f["test"], "sst": a.tolist(), "rhc": b.tolist()} for f, a, b in zip(get_splits()["folds"], split(sst[SST_TUNE:]), split(patients))]


def without(out: dict) -> list[str]:
    return names({k: [p for p in ps if p not in out.get(k, [])] for k, ps in everybody().items()})


# ---------------------------------------------------------------- training and tests

def run_train():
    """fold0-3: without that group of people; all: everybody, for FOSTER. Each also as a plain U-Net, to be fine-tuned."""
    jobs = {f"fold{i}": without(out) for i, out in enumerate(left_out())} | {"all": without({})}
    for seed in SEEDS:
        rec = None
        for name, people in jobs.items():
            for kind, reads in (("", True), ("control_", False)):
                path = OUT / f"{kind}{name}_seed{seed}.pt"
                if not path.exists():
                    t0, rec = time.time(), rec or in_context.Recordings(jobs["all"], seed, load=load)
                    torch.save(in_context.train(people, seed, reads, rec=rec).state_dict(), path)
                    print(f"trained {path.stem} on {len(people)} people ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_foster(fit, people=None) -> pd.DataFrame:
    """Calibrated on seconds 10 to 20, tested from second 60 to the end (the patients' protocol)."""
    rows, c = [], 10 * FS
    for k in people or range(1, 41):
        d = foster(k)
        test = {"x": d["x"][6 * c:], "y": d["y"][6 * c:], "r": d["r"][d["r"] >= 6 * c] - 6 * c}
        rows.append(scored({"subject": k}, test, fit([(d["x"][c:2 * c], d["y"][c:2 * c])], None)(test["x"])))
    return pd.DataFrame(rows)


def one_test(job):
    test, model, seed, group = job
    if model == "lookup":
        fit = lookup.fit_lookup
    elif model == UNET:
        fit = lambda clips, _: partial(stitch_predict, finetune_clips(load_models("unet")[seed], clips, seed), length=LEN, device=DEV)
    elif model in (NEW, STEP3):
        fit = lambda clips, _: in_context.read_clip(seed, clips, None, f"{HERE}{group}" if model == NEW else "final")
    else:
        fit = lambda clips, _: in_context.fine_tune(seed, clips, None, f"{HERE}control_{group}")
    run = run_foster if test == "foster" else getattr(lookup, f"run_{test}")
    t0, d = time.time(), run(fit, None if test == "foster" else left_out()[int(group[-1])][test])
    d.assign(model=model, seed=seed, group=group).to_csv(part(job), index=False)
    print(f"{test}, {model}, seed {seed}, {group} ({(time.time() - t0) / 60:.1f} min)", flush=True)


part = lambda job: OUT / "parts" / "{} {} {} {}.csv".format(*job)


def run_test(models=(NEW, STEP3, "lookup")):
    """Resumable; leaves out models that are not trained yet."""
    (OUT / "parts").mkdir(exist_ok=True)
    jobs = [(t, m, k, f"fold{i}") for k in SEEDS for i in range(4) for t in ("sst", "rhc", "cebs") for m in models if m in (NEW, SAME)]
    jobs += [("foster", m, k, "all") for m in models for k in (SEEDS if m != "lookup" else [0])]
    ready = lambda m, k, g: m not in (NEW, SAME) or (OUT / f"{'control_' if m == SAME else ''}{g}_seed{k}.pt").exists()
    with ProcessPoolExecutor(2) as pool:  # each takes 1-2 GB of memory
        list(pool.map(one_test, [j for j in jobs if ready(*j[1:]) and not part(j).exists()]))
    for test in ("sst", "rhc", "cebs", "foster"):
        pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob(f"{test} *.csv")))).to_csv(OUT / f"{test}.csv", index=False)


def run_why():
    """Added after the plan, description only. What helps after exercise? The model that reads the clip, trained without any SensSmartTech
    people (3 seeds), and with them but without their recordings after exercise (4 groups, one seed). And does it still read the clip?
    FOSTER with the clip of the person before."""
    rest, out = lambda p: [d for d in load(p) if not d.get("state")], []
    jobs = [("no SensSmartTech people", 0, k, without({"sst": everybody()["sst"]}), None) for k in SEEDS]
    jobs += [("SensSmartTech people at rest only", i, 0, without(g), g["sst"]) for i, g in enumerate(left_out())]
    rec = seed_of_rec = None
    for way, i, seed, people, test in sorted(jobs, key=lambda j: j[2]):
        path = OUT / f"{way} {i}_seed{seed}.pt"
        if not path.exists():
            if seed != seed_of_rec:
                rec, seed_of_rec = None, seed  # frees the memory first
                rec = in_context.Recordings(without({}), seed, load=rest)
            torch.save(in_context.train(people, seed, rec=rec).state_dict(), path)
        out.append(lookup.run_sst(lambda clips, _: in_context.read_clip(seed, clips, None, f"{HERE}{way} {i}"), test).assign(model=way, seed=seed))
        print(f"{way}, group {i}, seed {seed}: done", flush=True)
    clips = []
    run_foster(lambda c, _: clips.append(c) or (lambda x: x))  # first round: only collect the clips
    before = iter(clips[-1:] + clips[:-1])
    out.append(run_foster(lambda c, _: in_context.read_clip(0, next(before), None, f"{HERE}all")).assign(model="clip of another person", seed=0))
    pd.concat(out).to_csv(OUT / "why.csv", index=False)


# ---------------------------------------------------------------- summary

SETTINGS = {  # test, which rows; the first five decide
    "SensSmartTech, at rest (10 s)": ("sst", "method == 'rest_10s' and state == 'B'"),
    "after exercise, rest clip only": ("sst", "method == 'rest_10s' and state == 'A'"),
    "after exercise, rest + exercise clip": ("sst", "method == 'rest_fast' and state == 'A'"),
    "heart-failure patients (10 s)": ("rhc", "calib_s == 10"),
    "FOSTER, never touched before (10 s)": ("foster", "subject > 0"),
    "heart-failure patients (30 s)": ("rhc", "calib_s == 30"),
    **{f"CEBS ({c} s)": ("cebs", f"calib_s == {c}") for c in (3, 10, 30)}}


def results() -> dict:
    """{model: {test: table}}: the new results, and the stored ones of the models trained on CEBS people only."""
    stored = {STEP3: in_context.OUT, "lookup": lookup.OUT}
    out = {m: {t: pd.read_csv(d / f"{t}.csv") for t in ("sst", "rhc", "cebs")} for m, d in stored.items()}
    cebs = [pd.read_csv(RESULTS / "calibration_parts" / "parts.csv").query("part == 'all'"),
            pd.read_csv(RESULTS / "calibration" / "per_person.csv").query("method == 'unet_finetune' and calib_s == 30")]
    out[UNET] = {"sst": pd.read_csv(RESULTS / "heart_rate" / "per_recording.csv"), "cebs": pd.concat(cebs),
                 "rhc": pd.read_csv(rhc.OUT / "transfer.csv").query("visit == 1 and method == 'unet_finetune'")}
    for t in ("sst", "rhc", "cebs", "foster"):
        for m, d in pd.read_csv(OUT / f"{t}.csv").groupby("model"):
            out.setdefault(m, {})[t] = d
    return out


def person(d: pd.DataFrame, rows: str, col: str = "r") -> pd.Series:
    """Mean over seeds, then over a person's recordings."""
    who = "patient" if "patient" in d else "subject"
    rec = next(c for c in ("file", "record", who) if c in d)
    return d.query(rows).groupby([who, rec])[col].mean().groupby(who).mean()


def summarize():
    res, wide, rows, other = results(), {}, {}, {}
    for i, (name, (test, pick)) in enumerate(SETTINGS.items()):
        new = person(res[NEW][test], pick)
        for m in (STEP3, SAME, UNET, "lookup"):
            if test not in res[m]:
                continue
            c = lookup.compare(new, person(res[m][test], pick))
            won = int(c["lookup better"].split(" of ")[0])
            wide[name] = {"people": c["people"], NEW: c["lookup"], **wide.get(name, {}), m: c["fine-tuned U-Net"]}
            if i < 5 and (m != "lookup" or test == "foster"):
                verdict = "better" if c["difference"] > MARGIN and 3 * won >= 2 * c["people"] else "as good" if c["difference"] >= -MARGIN else "falls short"
                rows[(name, m)] = {"difference": c["difference"], "95%": c["95% interval"], "higher for": c["lookup better"], "verdict": verdict}
        for m in (NEW, SAME, UNET) if test != "cebs" else ():
            other[(name, m)] = {k: person(res[m][test], pick, k).reindex(new.index).mean() for k in ("beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r")}
    table = lambda d, digits=3: pd.DataFrame(d).T.infer_objects().round(digits).to_markdown()
    hr, bands, extra = res[UNET]["sst"].drop_duplicates("file").set_index("file"), {}, pd.read_csv(OUT / "why.csv")
    people, one = person(res[NEW]["sst"], "state == 'A'").index, lambda d: d[d.seed == 0]
    for m in (NEW, SAME, STEP3, UNET):
        d = res[m]["sst"].query("method == 'rest_10s' and state == 'A' and subject in @people").groupby("file").r.mean()
        bands[m] = d.groupby(pd.cut((hr.hr / hr.calib_hr_rest)[d.index], [0, 1.15, 1.3, 1.5, 3], labels=["<1.15x", "1.15-1.3x", "1.3-1.5x", ">1.5x"]), observed=True).mean()
    sets = {"CEBS only": res[STEP3]["sst"], "CEBS and patients": extra.query("model == 'no SensSmartTech people'"), "all people": res[NEW]["sst"],
            "one run: SensSmartTech at rest only": extra.query("model == 'SensSmartTech people at rest only'"), "one run: all people": one(res[NEW]["sst"])}
    why = {name: {k: person(d, SETTINGS[name][1]).reindex(people).mean() for k, d in sets.items()} for name in list(SETTINGS)[:3]}
    mixed = person(extra.query("model == 'clip of another person'")[["subject", "r"]], "subject > 0").mean()
    lines = ["# The model that reads the clip, trained on 87 people instead of 16 (generated by scripts/more_people.py)", "",
             "r per person (mean over 3 seeds, then over recordings), then averaged. Every person is scored by models that never saw them. "
             "Models trained on CEBS people only: stored results of the earlier steps, except on FOSTER.", "", "## Mean r", "", table(wide), "",
             f"## '{NEW}' minus each of the others, in the five deciding settings", "", table(rows), "",
             f"Rule fixed in advance: 'better' = more than {MARGIN} above and higher for at least two thirds of the people; 'as good' = at most {MARGIN} below. "
             "95%: bootstrap over people.", "", "## After exercise with the rest clip, by heart rate relative to the rest clip (mean over recordings)", "", table(bands), "",
             "## What helps? The model that reads the clip, by the people it learned from (added after the plan)", "", table(why), "",
             f"FOSTER with the clip of another person (one run): r {mixed:.3f}, with the person's own clip {person(one(res[NEW]['foster']), 'subject > 0').mean():.3f}.", "", "## Other scores", "", table(other), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """Mean r in the five deciding settings. Colour: what is done with the clip. From the open to the filled dot: learning from all people
    instead of the CEBS people only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, ORANGE, SURFACE
    res, rows = results(), list(SETTINGS.items())[:5]
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=SURFACE)
    for i, (name, (test, pick)) in enumerate(rows):
        people = person(res[NEW][test], pick).index
        for few, many, color, up in ((UNET, SAME, ORANGE, 0.16), (STEP3, NEW, BLUE, -0.16)):
            x = [person(res[m][test], pick).reindex(people).mean() for m in (few, many)]
            ax.plot(x, [up - i] * 2, color=color, lw=2, zorder=2)
            for r, m, fill in zip(x, (few, many), (SURFACE, color)):
                ax.plot(r, up - i, "o", ms=9, mec=color, mew=2, mfc=fill, label=None if i else m, ls="none", zorder=3)
            side = 1 if x[1] >= x[0] else -1
            ax.text(x[1] + side * 0.012, up - i, f"{x[1]:.2f}", va="center", ha="left" if side > 0 else "right", fontsize=9, color=INK2)
    ax.set_yticks([-i for i in range(5)], [f"{n}\n{len(person(res[NEW][t], q))} people" for n, (t, q) in rows], fontsize=9, color=INK)
    ax.set_xlabel("mean r between drawn and real ECG, for people the model never saw", fontsize=9, color=INK2)
    ax.legend(fontsize=9, frameon=False, labelcolor=INK2, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    ax.margins(x=0.1)
    ax.grid(axis="x", color=MUTED, lw=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2, length=0)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"train": run_train, "test": run_test, "control": lambda: run_test((SAME, UNET)), "why": run_why, "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
