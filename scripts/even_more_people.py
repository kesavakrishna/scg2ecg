"""Do even more people help? The model that reads the clip (scripts/in_context.py) learned from 16 people first, then from 87, which gave
the largest gain of the project after exercise (scripts/more_people.py). Now 243 people from six datasets: also the 100 heart-valve patients, the
40 people of FOSTER and 16 of Vib2ECG (sensor at V4, first 10 minutes; its person with eight days is left out).

Plan, fixed before any of these models was trained. The recipe is unchanged. One trial without the people below (227 people, one seed) judged on the
development people of the earlier steps: three times as many training steps did not help (mean of five tests 0.831 against 0.832).
  Unseen people. The four groups of scripts/more_people.py, now with a quarter of the 90 heart-valve patients (without the 10 of the first look) and of FOSTER in each.
    Every person is scored by models trained on everybody outside their group (189 to 192 people), 3 seeds. The models of 87 people are scored again
    on the same people, clips and recordings, with every clip scaled by itself.
  1. Does the model that reads the clip get better? Six settings, 10 s clips: SensSmartTech at rest, after exercise with the clip at rest and with both clips, heart failure,
     FOSTER, heart valves. Mean r per person over seeds, then recordings. Rule as before: 'better' = more than 0.02 above and higher for at least two thirds of
     the people, 'as good' = at most 0.02 below, otherwise 'falls short'. In the first four the new people come from other datasets; for FOSTER and the
     heart valves the models of 87 people knew nobody from the same dataset, so a gain there may come from knowing the sensor.
  2. Can a model do without the clip if it learns from enough people? The plain U-Net trained in the same way, no calibration, on the same people (one setting less: without a clip there
     is only one test after exercise). 'Yes' = as good as the model with the clip. Compared with the U-Net of 87 people by the same rule.
  CEBS is description only.
  These people were tested before, and nothing was tuned on them for this step.

Writes results/even_more_people/{scores.csv, summary.md}; weights (*.pt) and parts/ are not in git.
Run from the repo root:  .venv\\Scripts\\python -m scripts.even_more_people [--part train test summary]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from scg2ecg.data import ECG_BAND, SCG_BAND, bandpass, zscore
from scg2ecg.metrics import detect_r_peaks
from scg2ecg.paths import RESULTS
from scg2ecg.windows import normalize_scg

from . import in_context, lookup, more_people, next_day, valve
from .more_people import foster, left_out, names, person, run_foster
from .simple_models import DEV, FS, SEEDS

OUT = RESULTS / "even_more_people"
READS, NO_CLIP = "reads the clip", "no clip"
KINDS = {READS: "", NO_CLIP: "control_"}  # as the weights are called in results/more_people


def load(who: str) -> list[dict]:
    """All training recordings of one person, e.g. "valve CP-07", "foster 12", "vib 05" or those of scripts/more_people.py."""
    kind, k = who.split()
    if kind == "valve":
        return [valve.load(k)]
    if kind == "foster":
        return [foster(int(k))]
    if kind == "vib":
        d, n = np.load(next_day.RAW / f"{next_day.OTHERS[k].replace('/', '_')}.npz"), 600 * FS
        z, e = d["z"][next_day.SPOTS.index(next_day.SPOT), :n], d["ecg"][0, :n]
        y = zscore(bandpass(e - np.median(e), *ECG_BAND, FS))
        return [{"x": normalize_scg(bandpass(z - np.median(z), *SCG_BAND, FS), FS), "y": y, "r": detect_r_peaks(y, FS)}]
    return more_people.load(who)


def everybody() -> dict:
    return more_people.everybody() | {"valve": list(valve.usable()), "foster": list(range(1, 41)), "vib": list(next_day.OTHERS)}


def groups() -> list[dict]:
    """The four groups of scripts/more_people.py, plus a quarter of the 90 heart-valve patients and of the 40 FOSTER people each."""
    split = lambda ks: [a.tolist() for a in np.array_split(np.random.default_rng(20261227).permutation(np.array(ks)), 4)]
    return [{**g, "valve": v, "foster": f} for g, v, f in zip(left_out(), split([p for p in valve.usable() if p not in valve.FIRST_LOOK]), split(range(1, 41)))]


def without(out: dict) -> list[str]:
    return names({k: [p for p in ps if p not in out.get(k, [])] for k, ps in everybody().items()})


def recordings_of(people: list[str], seed: int) -> in_context.Recordings:
    """in_context.Recordings, made one dataset at a time and kept on the graphics card in half precision (0.8 GB instead of 3.3 GB of memory)."""
    out, parts, X, Y, n = None, {}, [], [], 0
    for kind in dict.fromkeys(p.split()[0] for p in people):
        out = in_context.Recordings([p for p in people if p.split()[0] == kind], seed, load=load)
        parts |= {p: [(a + n, *rest) for a, *rest in v] for p, v in out.parts.items()}
        X.append(out.X.half().to(DEV))
        Y.append(out.Y.half().to(DEV))
        n += len(out.X)
    out.people, out.parts, out.X, out.Y = people, parts, torch.cat(X), torch.cat(Y)
    return out


# ---------------------------------------------------------------- training and tests

def run_train():
    """Resumable. Per group of people left out and seed: the model that reads the clip, and a plain U-Net for use without a clip."""
    for seed in SEEDS:
        rec = None
        for i, out in enumerate(groups()):
            for kind, reads in ((READS, True), (NO_CLIP, False)):
                path = OUT / f"{KINDS[kind]}fold{i}_seed{seed}.pt"
                if not path.exists():
                    t0, rec, people = time.time(), rec or recordings_of(without({}), seed), without(out)
                    torch.save(in_context.train(people, seed, reads, rec=rec).state_dict(), path)
                    print(f"trained {path.stem} on {len(people)} people ({(time.time() - t0) / 60:.1f} min)", flush=True)


def fit_of(folder: str, kind: str, name: str, seed: int):
    """As a function of (clips, fold), see scripts/lookup.py. Every clip is scaled by itself (docs/25_next_day.md)."""
    where = f"../{folder}/{KINDS[kind]}{name}"
    if kind == NO_CLIP:
        m = in_context.model(f"{where}_seed{seed}")
        return lambda clips, _: lambda x: in_context.stitch_predict(m, x, in_context.LEN, DEV)
    return lambda clips, _: in_context.read_clip(seed, [(x, y / y.std()) for x, y in clips], None, where)


TESTS = {"sst": lookup.run_sst, "rhc": lookup.run_rhc, "cebs": lookup.run_cebs, "foster": run_foster,
         "valve": lambda fit, people: run_foster(fit, people, valve.load)}
SIZES = {87: "more_people", 243: "even_more_people"}


def run_test():
    """Resumable. The models of 87 people never saw anyone from FOSTER or the valve patients, so all of them can be scored with those trained on everybody."""
    (OUT / "parts").mkdir(exist_ok=True)
    for seed in SEEDS:
        for i, group in enumerate(groups()):
            for size, folder in SIZES.items():
                for kind in KINDS:
                    for test, run in TESTS.items():
                        path = OUT / "parts" / f"{size} {kind} {test} fold{i} seed{seed}.csv"
                        if not path.exists():
                            name = "all" if size == 87 and test in ("foster", "valve") else f"fold{i}"
                            run(fit_of(folder, kind, name, seed), group[test]).assign(test=test, model=kind, trained_on=size, seed=seed).to_csv(path, index=False)
            print(f"tested seed {seed}, group {i}", flush=True)
    keep = ["test", "model", "trained_on", "seed", "subject", "patient", "file", "record", "method", "state", "calib_s", "r", "beat_se", "beat_ppv", "r_timing_abs_ms", "beat_r"]
    pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob("*.csv"))))[keep].to_csv(OUT / "scores.csv", index=False, float_format="%.5g")


# ---------------------------------------------------------------- summary

SETTINGS = {  # test, which rows; the first six decide
    "SensSmartTech, at rest": ("sst", "method == 'rest_10s' and state == 'B'"),
    "after exercise, clip at rest": ("sst", "method == 'rest_10s' and state == 'A'"),
    "after exercise, two clips": ("sst", "method == 'rest_fast' and state == 'A'"),
    "heart-failure patients": ("rhc", "calib_s == 10"),
    "FOSTER": ("foster", "r > -2"),
    "heart-valve patients": ("valve", "r > -2"),
    "CEBS": ("cebs", "calib_s == 10")}


def scores() -> dict:
    """{(setting, model, trained on): r per person}. Without a clip the two exercise settings are the same."""
    d, out = pd.read_csv(OUT / "scores.csv", low_memory=False), {}
    for (test, kind, size), g in d.groupby(["test", "model", "trained_on"]):
        g = g.dropna(axis=1, how="all")
        out |= {(name, kind, size): person(g, pick) for name, (t, pick) in SETTINGS.items() if t == test}
    return out


def summarize():
    r, wide, rows, noclip = scores(), {}, {}, {}
    for i, name in enumerate(SETTINGS):
        wide[name] = {"people": len(r[name, READS, 243]), **{f"{kind}, {size} people": r[name, kind, size].mean() for kind in KINDS for size in SIZES}}
        for kind in KINDS:
            if i < 6 and not (kind == NO_CLIP and "two clips" in name):
                c = lookup.compare(r[name, kind, 243], r[name, kind, 87])
                rows[f"{kind}: {name}"] = {"difference": c["difference"], "95%": c["95% interval"], "higher for": c["lookup better"], "verdict": lookup.verdict(c)}
        s = r[name, NO_CLIP, 243]
        noclip[name] = {"people": len(s), "median r": s.median(), "people with r of at least 0.8": f"{(s >= 0.8).mean():.0%}", "the same with a clip": f"{(r[name, READS, 243] >= 0.8).mean():.0%}"}
    table = lambda d: pd.DataFrame(d).T.infer_objects().round(3).to_markdown()
    lines = ["# 243 people instead of 87 (generated by scripts/even_more_people.py)", "",
             "r per person (mean over 3 seeds, then over recordings), then averaged. 10 s clips. Every person is scored by models that never saw them.", "", "## Mean r", "", table(wide), "",
             "## 243 minus 87 people", "", table(rows), "", f"Rule fixed in advance: 'better' = more than {lookup.MARGIN} above and higher for at least two thirds of the people; 'as good' = at most {lookup.MARGIN} below.", "",
             "## Can it do without a clip? (243 people)", "", table(noclip), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parts = {"train": run_train, "test": run_test, "summary": summarize}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
