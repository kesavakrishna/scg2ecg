"""Does a heart-sound microphone beside the vibration sensor improve the drawn ECG?

Two of the datasets also recorded the heart sound: SensSmartTech (32 people, at rest and after exercise) and FOSTER (40 people,
sitting). The microphone becomes a second input channel: the loudness curve of the sound between 20 and 150 Hz, prepared like the
vibration.

Plan, fixed before any of these models was scored on the test people:
  Every model is trained twice, with the vibration alone and with vibration and sound: the same recipe (scripts/in_context.py), people,
    moments of the recordings and seeds. Only the microphone differs. Two methods:
    No clip: the plain U-Net, trained on the other people of the same dataset (without a clip it cannot know that FOSTER shows ECG
      lead II and SensSmartTech lead I).
    Reads the clip: the model of scripts/in_context.py, trained on the other people of both datasets.
  Test people: the 27 people of SensSmartTech in the groups of scripts/more_people.py, and FOSTER 21 to 40 in 4 groups. Each group is
    scored by models that never saw it, 3 seeds. Clips, recordings and scores as in scripts/lookup.py and scripts/more_people.py.
  Seven comparisons decide. No clip: FOSTER; SensSmartTech at rest; after exercise. Reads the clip: FOSTER (10 s); SensSmartTech at
    rest (10 s); after exercise with the rest clip; after exercise with both clips. Mean r per person over seeds, then recordings.
    Rule as before: 'better' = more than 0.02 above and higher for at least two thirds of the people, 'as good' = at most 0.02 below,
    otherwise 'falls short'. The microphone is worth adding to a method if it is better in one of its settings and falls short in none.
  Could the ECG leak into the microphone through the cables? At test time 72 ms of sound per beat are replaced by quiet pieces of other
    beats: around the R-wave, where a leak would sit and the first heart sound has not started, and as a control in quiet time. A gain
    only counts if the first costs at most 0.01 more than the second. Seed 0.
  Description only: the sound alone (seed 0), the stored models of scripts/more_people.py on the same people, the heartbeats.

Development (SensSmartTech 1 to 4 and FOSTER 1 to 20, trained on the others, one seed), without -> with sound. No clip: FOSTER 0.73 ->
0.79, at rest 0.75 -> 0.73, after exercise 0.75 -> 0.76. Reads the clip: 0.91 -> 0.91, 0.84 -> 0.84, 0.72 -> 0.71 (rest clip) and
0.79 -> 0.82 (both clips). Training the U-Net on both datasets, and changing the sound as if it came from somebody else, did not help.

Writes results/heart_sound/{scores.csv, summary.md, comparison.png}; weights (*.pt) and parts/ are not in git.
Run from the repo root:  .venv\\Scripts\\python -m scripts.heart_sound [--part run summary figure]
"""
from __future__ import annotations

import argparse
import time
import zipfile
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import hilbert, resample_poly

from scg2ecg.data import SCG_BAND, bandpass
from scg2ecg.models import UNet1d
from scg2ecg.paths import CACHE, RESULTS
from scg2ecg.windows import normalize_scg, stitch_predict

from . import in_context, lookup, more_people
from .external import SST, TRIM_S, load_rec, recordings
from .lookup import MARGIN, compare, verdict
from .more_people import person
from .simple_models import DEV, FS, LEN, SEEDS

OUT = RESULTS / "heart_sound"
INPUTS = {"vibration": [0], "vibration + sound": [0, 1], "sound": [1]}
METHODS = {"no clip": ["sst", "foster"], "reads the clip": ["sst foster"]}  # each trained on the people of these datasets
SOUND_BAND = (20, 150)
QUIET = -150  # ms from the R-peak: where the quiet pieces come from, see blank()
AS_IT_IS = "as recorded"
LEAK = {AS_IT_IS: None, "at the R-wave (-60 to 12 ms)": -60, "as a control (-150 to -78 ms)": QUIET, "at the first heart sound (15 to 87 ms)": 15}


# ---------------------------------------------------------------- the sound

def blank(s: np.ndarray, r: np.ndarray, start: int, seed: int = 1) -> np.ndarray:
    """The sound at 500 Hz with 72 ms per beat, from `start` ms after the R-peak, replaced by quiet pieces of other beats."""
    ms, n = (lambda t: int(t * FS / 1000)), int(0.072 * FS)
    fade = np.minimum(1, np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / 4)  # soft edges
    out, r = s.copy(), r[(r > ms(300)) & (r < len(s) - ms(300))]
    for i, q in zip(r + ms(start), np.random.default_rng(seed).permutation(r) + ms(QUIET)):
        out[i:i + n] = (1 - fade) * out[i:i + n] + fade * s[q:q + n]
    return out


def loudness(s: np.ndarray, r=None, start=None) -> np.ndarray:
    """Loudness curve of the heart sound s (500 Hz), prepared like the vibration: 1 to 40 Hz, divided by its moving SD."""
    s = s if start is None else blank(s, r, start)
    return normalize_scg(bandpass(np.abs(hilbert(bandpass(s, *SOUND_BAND, FS))), *SCG_BAND, FS), FS)


def foster(k: int, start=None) -> dict:
    """more_people.foster with x in two columns: vibration and loudness of the heart sound."""
    path, d = CACHE / f"foster_sound_{k:03d}.npy", more_people.foster(k)
    if not path.exists():
        with zipfile.ZipFile(more_people.FOSTER) as z, z.open(f"sub{k:03d}.csv") as f:
            s = pd.read_csv(f, usecols=["PCG"])["PCG"].to_numpy(np.float64)
        np.save(path, resample_poly(s - np.median(s), 1, 20).astype(np.float32))  # from 10 kHz
    return {**d, "x": np.stack([d["x"], loudness(np.load(path), d["r"], start)], 1)}


def sst(row: dict, start=None) -> dict:
    """external.load_rec with x in the same two columns."""
    d, k = load_rec(row), int(TRIM_S * FS)
    s = wfdb.rdrecord(str(SST / "WFDB" / row["acc"].replace("_acc", "_pcg")))
    s = resample_poly(s.p_signal[:, 0] - np.median(s.p_signal[:, 0]), 1, s.fs // FS)
    return {**d, "x": np.stack([d["x"], loudness(s, d["r"] + k, start)[k:k + len(d["y"])]], 1)}


def load(who: str) -> list[dict]:
    """All training recordings of "sst 7" or "foster 21"."""
    kind, k = who.split()
    if kind == "foster":
        return [foster(int(k))]
    return [{**sst(r), "state": int(r["state"] == "A")} for r in recordings().query("subject == @k", local_dict={"k": int(k)}).to_dict("records")]


# ---------------------------------------------------------------- training

class Recordings(in_context.Recordings):
    """The vibration as in scripts/in_context.py, and the sound of the same moments, also in the made-up states of the heart."""

    def __init__(self, people, seed, load=load):
        column = lambda c: lambda s: [{**d, "x": d["x"][:, c]} for d in load(s)]
        super().__init__(people, seed, load=column(0))
        self.S, self.heard = in_context.Recordings(people, seed, load=column(1)).X, []

    def cut(self, starts, n, speed, delay):
        self.heard.append(self.read(self.S, starts, n, speed))
        return super().cut(starts, n, speed, delay)


def examples(rec: Recordings, rng, clip_len, clips, new_people=True, columns=(0, 1)):
    """The examples of scripts/in_context.py with the sound as a second column. Like the vibration it differs from recording to recording
    (strength, noise), but it is never turned upside down or changed as if it came from somebody else."""
    rec.heard.clear()
    own = rng.spawn(1)[0]  # the vibration gets the same random numbers with and without the sound
    c, x, y = in_context.examples(rec, rng, clip_len, clips, new_people)
    both = [torch.cat([v, in_context.recorded_again(s, own)[:, None]], 1)[:, list(columns)] for v, s in zip([*(a for a, _ in c), x], rec.heard)]
    return [(a, b) for a, (_, b) in zip(both, c)], both[-1], y


def groups() -> list[dict]:
    """4 groups of people, each scored by models that never saw them: SensSmartTech as in scripts/more_people.py, FOSTER 21 to 40."""
    split = np.array_split(np.random.default_rng(20261226).permutation(np.arange(21, 41)), 4)
    return [{"sst": g["sst"], "foster": f.tolist()} for g, f in zip(more_people.left_out(), split)]


def without(out: dict) -> list[str]:
    everybody = {"sst": sorted(recordings().subject.unique()), "foster": range(1, 41)}
    return [f"{kind} {k}" for kind, ks in everybody.items() for k in ks if k not in out[kind]]


def fit_of(m, reads: bool, columns):
    """The method as a function of (clips, fold), see scripts/lookup.py. x has two columns, the model gets those it knows."""
    def fit(clips, _):
        if reads:
            m.set_clip([(x[:, columns], y) for x, y in clips])
        return lambda x: stitch_predict(m, x[:, columns], LEN, DEV, batch=16)
    return fit


def check():
    """The sound must go through the same made-up states and be cut at the same moments as the vibration; and blank() must change
    the sound only where it should."""
    noise = np.random.default_rng(0).standard_normal(60_000).astype(np.float32)
    rec = Recordings(["a", "b"], 0, lambda s: [{"x": np.stack([noise, noise], 1), "y": noise, "r": np.arange(100, 60_000, 400)}])
    assert torch.equal(rec.S, rec.X) and len(rec.X) > 170_000
    x, _ = rec.cut(torch.tensor([500, 90_000], device=DEV), 1000, torch.tensor([1.1, 0.9], device=DEV), torch.tensor([30.0, -20.0], device=DEV))
    assert torch.equal(rec.heard[0], x)
    r, s = np.arange(1000, 59_000, 400), noise.astype(np.float64)
    changed = blank(s, r, -60) != s
    assert changed[r - 15].all() and not changed[r + 10].any() and not changed[r - 40].any()


# ---------------------------------------------------------------- training and test

def run():
    """Trains each model and scores it on the group it never saw. One after the other, resumable."""
    for seed in SEEDS:
        rec = None
        for (name, columns), (method, sets), (i, out) in product(INPUTS.items(), METHODS.items(), enumerate(groups())):
            for kinds in sets if name != "sound" or seed == 0 else []:  # the sound alone is description only: one seed
                job, reads = f"{method}, {name}, {kinds}, group{i}, seed{seed}", method == "reads the clip"
                path, weights, t0 = OUT / "parts" / f"{job}.csv", OUT / f"{job}.pt", time.time()
                if path.exists():
                    continue
                if weights.exists():
                    m = (in_context.InContext(cin=len(columns)) if reads else UNet1d(cin=len(columns))).to(DEV)
                    m.load_state_dict(torch.load(weights, map_location=DEV))
                else:
                    rec = rec or Recordings(without({"sst": [], "foster": []}), seed)
                    people = [p for p in without(out) if p.split()[0] in kinds]
                    m = in_context.train(people, seed, reads, rec=rec, cin=len(columns), draw=partial(examples, columns=columns))
                    torch.save(m.state_dict(), weights)
                fit, tables = fit_of(m, reads, columns), []
                for sound, start in LEAK.items() if len(columns) == 2 and seed == 0 else [(AS_IT_IS, None)]:
                    if "sst" in kinds:
                        tables.append(lookup.run_sst(fit, out["sst"], partial(sst, start=start)).assign(test="sst", sound=sound))
                    if "foster" in kinds:
                        tables.append(more_people.run_foster(fit, out["foster"], partial(foster, start=start)).assign(test="foster", file=0, sound=sound))
                pd.concat(tables).assign(way=method, input=name, seed=seed).to_csv(path, index=False)
                print(f"{job} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob("*.csv")))).to_csv(OUT / "scores.csv", index=False)


# ---------------------------------------------------------------- summary

REST, FAST = "test == 'sst' and state == 'B'", "test == 'sst' and state == 'A'"
SETTINGS = {("no clip", "FOSTER, sitting"): "test == 'foster'", ("no clip", "SensSmartTech at rest"): f"{REST} and method == 'rest_10s'",
            ("no clip", "SensSmartTech after exercise"): f"{FAST} and method == 'rest_10s'",
            ("reads the clip", "FOSTER, sitting, 10 s clip"): "test == 'foster'", ("reads the clip", "SensSmartTech at rest, 10 s clip"): f"{REST} and method == 'rest_10s'",
            ("reads the clip", "SensSmartTech after exercise, rest clip"): f"{FAST} and method == 'rest_10s'",
            ("reads the clip", "SensSmartTech after exercise, two clips"): f"{FAST} and method == 'rest_fast'"}


def scores() -> dict:
    d = pd.read_csv(OUT / "scores.csv")
    return {k: g for k, g in d.groupby(["way", "input", "sound"])}


def summarize():
    d, best, main, wide, other, leak, who = scores(), more_people.results(), {}, {}, {}, {}, {}
    for (way, name), rows in SETTINGS.items():
        get = lambda i, col="r", sound=AS_IT_IS: person(d[way, i, sound], rows, col)
        with_sound, without_it = get("vibration + sound"), get("vibration")
        c = compare(with_sound, without_it)
        main[f"{way}: {name}"] = {"people": c["people"], "vibration": c["fine-tuned U-Net"], "vibration + sound": c["lookup"], "difference": c["difference"], "95%": c["95% interval"], "higher for": c["lookup better"], "verdict": verdict(c)}
        wide[f"{way}: {name}"] = {**{i: get(i).mean() for i in INPUTS}}
        if way == "reads the clip":
            test = "foster" if "foster" in rows else "sst"
            for m in (more_people.NEW, more_people.UNET):
                wide[f"{way}: {name}"][f"{m} (stored)"] = person(best[m][test], rows.split(" and ", 1)[1] if test == "sst" else "subject == subject").reindex(with_sound.index).mean()
        for i in ("vibration", "vibration + sound"):
            other[f"{way}: {name}, {i}"] = {k: get(i, k).mean() for k in ("beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r")}
        gain = with_sound - without_it
        who[f"{way}: {name}"] = {"median difference": gain.median(), "gain more than 0.05": (gain > 0.05).sum(), "lose more than 0.05": (gain < -0.05).sum(),
                                 "below r 0.5 with vibration": (without_it < 0.5).sum(), "below r 0.5 with vibration + sound": (with_sound < 0.5).sum()}
        one = person(d[way, "vibration + sound", AS_IT_IS].query("seed == 0"), rows)
        leak[f"{way}: {name}"] = {"as recorded": one.mean(), **{f"quiet {s}": (get("vibration + sound", sound=s) - one).mean() for s in LEAK if s != AS_IT_IS}}
    table = lambda x, digits=3: pd.DataFrame(x).T.infer_objects().round(digits).to_markdown()
    lines = ["# A heart-sound microphone beside the vibration sensor (generated by scripts/heart_sound.py)", "",
             "Mean r between drawn and real ECG, for people the models never saw. Mean over 3 seeds (the sound alone: 1), then over a person's recordings, then over people.", "",
             "## 1. Does the microphone help?", "", table(main), "",
             f"Rule fixed in advance: 'better' = more than {MARGIN} above and higher for at least two thirds of the people; 'as good' = at most {MARGIN} below; otherwise 'falls short'.", "",
             "## 2. The sound alone, and the best models so far on the same people (description only)", "", table(wide), "",
             "## 3. The heartbeats (description only)", "", table(other), "",
             "## 4. Does the model live off an electrical leak of the ECG into the microphone?", "",
             "Change of mean r when 72 ms of the sound per beat are replaced by quiet pieces of other beats (seed 0).", "", table(leak), "",
             "## 5. Who gains? (description, added after the results were known)", "", table(who), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """Mean r in the seven settings, from the open dot (vibration only) to the filled one (vibration and sound)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, ORANGE, SURFACE
    d = scores()
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=SURFACE)
    for i, ((way, name), rows) in enumerate(SETTINGS.items()):
        color, x = (BLUE if way == "reads the clip" else ORANGE), [person(d[way, k, AS_IT_IS], rows).mean() for k in ("vibration", "vibration + sound")]
        ax.plot(x, [-i] * 2, color=color, lw=2, zorder=2)
        for v, k, fill in zip(x, ("vibration only", "vibration and heart sound"), (SURFACE, color)):
            ax.plot(v, -i, "o", ms=9, mec=color, mew=2, mfc=fill, ls="none", zorder=3, label=f"{way}: {k}" if name.startswith("FOSTER") else None)
        side = 1 if x[1] >= x[0] else -1
        ax.text(x[1] + side * 0.012, -i, f"{x[1]:.2f}", va="center", ha="left" if side > 0 else "right", fontsize=9, color=INK2)
    ax.set_yticks([-i for i in range(len(SETTINGS))], [n for _, n in SETTINGS], fontsize=9, color=INK)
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
    parts = {"run": run, "summary": summarize, "figure": figure}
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
