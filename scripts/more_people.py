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
Run from the repo root:  .venv\\Scripts\\python -m scripts.more_people [--part train test control]
"""
from __future__ import annotations

import argparse
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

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
from .pooled import SST_TUNE
from .simple_models import DEV, FS, LEN, SEEDS, segs

OUT = RESULTS / "more_people"
FOSTER = ROOT / "data" / "external" / "foster" / "raw" / "FOSTER_dataset_CSV.zip"  # https://osf.io/3u6yb/, CC BY 4.0
HERE = "../more_people/"  # where in_context.model() finds the new weights
NEW, SAME, STEP3, UNET = "reads the clip, all people", "fine-tuned, all people", "reads the clip, CEBS people", "fine-tuned, CEBS people"


@lru_cache(maxsize=None)
def load(person: str) -> list[dict]:
    """All training recordings of "cebs 5", "sst 7" or "rhc 107". Recordings after exercise count as another state of the heart."""
    kind, k = person.split()
    if kind == "cebs":
        return segs([int(k)], "all")
    if kind == "sst":
        return [{**load_rec(r), "state": int(r["state"] == "A")} for r in recordings().query("subject == @k", local_dict={"k": int(k)}).to_dict("records")]
    recs = pd.read_csv(rhc.OUT / "records.csv")  # patients: the same minutes that are used for the clip and the test
    return [rhc.cut(rhc.load(r), 0, (rhc.TEST_START_S + rhc.TEST_LEN_S) * FS) for r in recs[recs.patient == int(k)].record]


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


# ---------------------------------------------------------------- training and tests

def run_train():
    """fold0-3: without that group of people; all: everybody, for FOSTER. Each also as a plain U-Net, to be fine-tuned."""
    who = everybody()
    jobs = {f"fold{i}": names({k: [p for p in ps if p not in out[k]] for k, ps in who.items()}) for i, out in enumerate(left_out())}
    jobs["all"] = names(who)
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
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(one_test, [j for j in jobs if ready(*j[1:]) and not part(j).exists()]))
    for test in ("sst", "rhc", "cebs", "foster"):
        pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob(f"{test} *.csv")))).to_csv(OUT / f"{test}.csv", index=False)


def main():
    parts = {"train": run_train, "test": run_test, "control": lambda: run_test((SAME, UNET))}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
