"""Does a calibration still work the next day, with the sensor put on anew?

So far every clip came from the same session as the test. Vib2ECG (Lu et al. 2026, arXiv 2603.15539; data: https://doi.org/10.21227/d0ex-qf92,
CC BY 4.0) has one person on eight days in a row, an hour each, about 24 hours apart, and 16 other people for one hour. All lying down, ECG
lead I, vibration sensors at the six chest-lead spots V1 to V6. The paper does not say whether the sensors stayed on. Their tilt
does: gravity turns by about 1 degree in them within a day, and by up to 25 degrees from one day to the next. So they were put on anew.

Plan, fixed before any model was run on the person with the eight days (only the signals were checked):
  Clips. Five of 10 s from the first 10 minutes of a day. Each is used alone and the scores are averaged, because with one person a
    single clip would be luck. Test: two minutes of each of the later 10 minutes. Every day's clips are tested on every day.
  Spot: V4, the best of the six on the 16 other people (r 0.90 with the model that reads the clip, one seed; V3 0.89, V2 0.88, V5 0.81,
    V6 0.80, V1 0.75). Day 3 starts with its third recording, since the sensor at V1 was dead in the first two.
  Four comparisons decide, over the test days 1 to 7: the clip of the day before, and the clip of the first day, against the clip of the
    same day; for the model that reads the clip (trained on 87 people of other datasets) and for the fine-tuned U-Net. Mean r per day
    over clips, 3 seeds and test pieces. Rule as before, with days in place of people: 'better' = more than 0.02 above and higher
    for at least two thirds of the days, 'as good' = at most 0.02 below, otherwise 'falls short'. A calibration lasts until the next day,
    or for the week, if the older clip does not fall short.
  Description only: the lookup, no clip, the other five spots (one seed), one clip of each earlier day read together, the heartbeats, the
    loss by the number of days in between. And the 16 other people: a clip of the first 10 minutes against one of the fifth, tested on the
    sixth. This was seen before the plan was fixed, at V2: the older clip was 0.03 lower, for 15 of 16 people.
  One person can show that a calibration may last or may fail, not how often it does.

Corrected after the first results (kept in results/next_day/*_as_planned.csv): every ECG was scaled by its whole recording. The one with the clips of
day 7 has a huge spike after 9 minutes, which left those clips at an eighth of their usual size. The model that reads the clip learned only from
clips scaled by themselves, and failed on that day (r 0.47 even on the same day), which made older clips look better than new ones. Now every
clip is scaled by itself, for all methods. Clips, tests, comparisons and rule are unchanged.

The download (13 GB) is turned into 1.3 GB on the way. Writes results/next_day/{others.csv, days.csv, the same *_as_planned.csv, tilt.csv, summary.md, days.png}.
Run from the repo root:  .venv\\Scripts\\python -m scripts.next_day [--part prep others days summary figure]
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from scg2ecg.data import ECG_BAND, SCG_BAND, bandpass, zscore
from scg2ecg.metrics import detect_r_peaks
from scg2ecg.paths import RESULTS, ROOT
from scg2ecg.windows import normalize_scg, stitch_predict

from .external import load_models, scored
from .lookup import MARGIN, compare, verdict
from .more_people import NEW, UNET, fit_of
from .simple_models import DEV, FS, LEN, SEEDS
from .valve import NO_CLIP

OUT = RESULTS / "next_day"
RAW = ROOT / "data" / "external" / "vib2ecg"
LINK = "https://leidenuniv1-my.sharepoint.com/:f:/g/personal/lug_vuw_leidenuniv_nl/IgDg5j2CIATlQ56qjY4YIf-vAanPDRScblrc056wRheo7Us?e=KZEeAS"  # in arXiv 2603.15539
FILE = "https://leidenuniv1-my.sharepoint.com/personal/lug_vuw_leidenuniv_nl/_api/web/GetFileByServerRelativePath(decodedurl='/personal/lug_vuw_leidenuniv_nl/Documents/Vib2ECG/{}')/$value"
SPOTS = ["V1", "V2", "V3", "V4", "V5", "V6"]
SPOT = "V4"
CLIPS = (10, 130, 250, 370, 490)  # s: the 10 s clips in the first 10 minutes of an hour
TEST = (240, 360)  # s: the two minutes tested of each of the later 10 minutes
OTHERS = {p: f"{p}/0{i}" for p, i in zip("00 01 02 09 11 12 13 14 15 16 17 18 19 20 21 22".split(), (5, 1, 2, 3, 2, 3, 3, 3, 2, 2, 2, 2, 3, 2, 4, 3))}  # one hour each
DAYS = [["23/day00_03"]] + [[f"23/day0{d}_{i:02d}" for i in files] for d, files in enumerate(  # an hour, then 10 minutes per file
    ((2, 3, 5, 6, 7, 8), (4, 5, 7, 8, 9, 10), (5, 6, 7, 8, 9), (3, 4, 5, 6, 7, 8), (2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7), (2, 3, 4, 5, 6, 7)), 1)]


# ---------------------------------------------------------------- the raw files

def packets(path, step=1 << 26) -> dict:
    """{sensor: (seconds, values)}: 0 to 5 the vibration sensors (3 axes of acceleration), 16 the ECG (leads I and II in mV). Format as in the
    authors' read_adc_imu_20ns_12leads.m. A packet counts if the next one starts exactly where it ends."""
    raw, out = np.memmap(path, np.uint8, "r"), {k: [] for k in (*range(6), 16)}
    for a in range(0, len(raw), step):
        b = np.array(raw[a:a + step + 98])
        head = (b[:-3] == 0xAA) & (b[1:-2] == 0xAA) & (b[2:-1] == 0xAA) & (b[3:] == 0)
        p = np.flatnonzero(head[:step])
        p = p[p + 8 < len(b)]
        kind, end = b[p + 7], p + np.where(b[p + 7] == 16, 94, 25)
        whole = (end < len(head)) & head[np.minimum(end, len(head) - 1)]
        for k, parts in out.items():
            q = p[whole & (kind == k)][:, None]
            t = b[q + np.arange(8, 13)].astype(np.int64) @ (1 << np.arange(32, -1, -8, dtype=np.int64)) / 5e7  # a 50 MHz clock for all
            if k == 16:
                v = b[q + 70 + np.arange(6)].reshape(-1, 2, 3).astype(np.int32)
                v = ((v[..., 0] << 24 | v[..., 1] << 16 | v[..., 2] << 8) >> 8) * (200 / (2 ** 23 - 1))
            else:
                v = np.ascontiguousarray(b[q + 13 + np.arange(6)]).view(">i2")
            parts.append((t, v.astype(np.float32)))
    out = {k: [np.concatenate(c) for c in zip(*parts)] for k, parts in out.items()}
    new = {k: np.diff(np.maximum.accumulate(t), prepend=-1) > 0 for k, (t, _) in out.items()}  # now and then a time stamp comes twice
    return {k: (t[new[k]], v[new[k]]) for k, (t, v) in out.items()}


def convert(name: str):
    """Downloads one recording and keeps the leads and the axis perpendicular to the chest of all six sensors, at 500 Hz (a tenth of the size)."""
    path = RAW / f"{name.replace('/', '_')}.npz"
    if path.exists():
        return
    raw = path.with_suffix(".raw")
    subprocess.run(["curl", "-sS", "-g", "--fail", "--retry", "3", "-b", RAW / "cookies.txt", "-o", raw, FILE.format(name)], check=True)
    d = packets(raw)
    raw.unlink()
    ends = [t[-1] for t, _ in d.values()]
    a, b = max(t[0] for t, _ in d.values()), min(e for e in ends if e > ends[-1] - 1)
    at, (t, v) = np.arange(a, b, 1 / FS), d.pop(16)
    ecg = np.stack([resample_poly(np.interp(np.arange(a, b, 1 / 1000), t, lead).astype(np.float64), 1, 2)[:len(at)] for lead in v.T])
    z = np.stack([np.interp(at, t, v[:, 2]) if t[-1] >= b else np.full(len(at), np.nan) for t, v in d.values()])  # a few sensors died on the way
    tilt = np.full((6, 9, 3), np.nan)  # per minute
    for of_sensor, (_, v) in zip(tilt, d.values()):
        n = min(9, len(v) // (60 * FS))
        of_sensor[:n] = np.median(v[:n * 60 * FS].reshape(n, 60 * FS, 3), 1)
    np.savez(path, ecg=ecg.astype(np.float32), z=z.astype(np.float32), tilt=tilt, start=a,
             lost=max(np.diff(t)[np.diff(t) > 0.02].sum() for t, _ in [(t, v), *d.values()]))
    print(f"{name}: {len(at) / FS / 60:.1f} min", flush=True)


def prep():
    RAW.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "--fail", "-L", "-c", RAW / "cookies.txt", "-o", RAW / "folder.html", LINK], check=True)  # the link hands out a cookie
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(convert, [*OTHERS.values(), *sum(DAYS, [])]))


def check():
    """Raw bytes with known values, one packet cut short: packets() must give back all the others exactly, also across the edges of its steps."""
    rng, raw, want = np.random.default_rng(0), b"", {k: [] for k in (*range(6), 16)}
    for i in range(800):
        k = (*range(6), 13, 16)[i % 8]  # 13: not explained by the authors
        v = rng.integers(-2 ** 15, 2 ** 15, 6) if k < 16 else rng.integers(-2 ** 23, 2 ** 23, 2)
        body = v.astype(">i2").tobytes() if k < 16 else bytes(54) + b"\xc0\0\0" + b"".join(int(a).to_bytes(3, "big", signed=True) for a in v) + bytes(18)
        packet = b"\xaa\xaa\xaa\0" + k.to_bytes(4, "big") + (10 ** 11 + i).to_bytes(5, "big") + body
        raw += packet[:20] if i == 401 else packet
        if k in want and i not in (401, 799):  # the last one has no successor
            want[k].append([(10 ** 11 + i) / 5e7, *(v[:3] if k < 16 else v * (200 / (2 ** 23 - 1)))])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "raw"
        path.write_bytes(raw)
        for k, (t, v) in packets(path, step=1000).items():
            assert np.allclose(np.column_stack([t, v]), want[k], rtol=1e-6), k


# ---------------------------------------------------------------- clips, drawings, scores

def hour(names: list[str]) -> dict:
    """One hour of one person, prepared like the other datasets (x vibration at the six spots, y ECG lead I, r its R-peaks): the clips of the first and of
    the fifth 10 minutes, and two minutes of each 10 minutes after the first."""
    tens = []
    for name in names:
        d = np.load(RAW / f"{name.replace('/', '_')}.npz")
        x = np.stack([normalize_scg(bandpass(z - np.median(z), *SCG_BAND, FS), FS) for z in d["z"]], 1)
        y = zscore(bandpass(d["ecg"][0] - np.median(d["ecg"][0]), *ECG_BAND, FS))
        r = detect_r_peaks(y, FS)
        cut = lambda a, b: {"x": x[a:b].copy(), "y": y[a:b].copy(), "r": r[(r >= a) & (r < b)] - a}
        tens += [{"clips": [{**k, "y": k["y"] / k["y"].std()} for k in (cut(a + c * FS, a + (c + 10) * FS) for c in CLIPS)], "test": cut(a + TEST[0] * FS, a + TEST[1] * FS)}
                 for a in range(0, len(y) - TEST[1] * FS, 600 * FS)]
    return {"clips": tens[0]["clips"], "late": tens[4]["clips"], "test": [t["test"] for t in tens[1:]]}


def drawn(model: str, seed: int, spot: str, jobs) -> pd.DataFrame:
    """jobs: (names, clips, tests). Reads the clips, then draws and scores every test piece."""
    fit = (lambda clips, _: partial(stitch_predict, load_models("unet")[seed], length=LEN, device=DEV)) if model == NO_CLIP else fit_of(model, seed)
    k, rows = SPOTS.index(spot), []
    for about, clips, tests in jobs:
        draw = fit([(c["x"][:, k], c["y"]) for c in clips], None)
        rows += [{**about, **where, **scored({}, t, draw(t["x"][:, k]))} for where, t in tests]
    return pd.DataFrame(rows).assign(model=model, seed=seed, spot=spot)


def once(name: str, model, seed, spot, jobs):
    """Resumable."""
    path, t0 = OUT / "parts" / f"{name}, {model}, {spot}, seed{seed}.csv", time.time()
    if not path.exists():
        drawn(model, seed, spot, jobs).to_csv(path, index=False)
        print(f"{path.stem} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def gather(name: str, files: str):
    pd.concat(map(pd.read_csv, sorted((OUT / "parts").glob(files)))).to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")


def run_others():
    """The 16 other people: every spot (seed 0), and the chosen one with all seeds. Clips of the first 10 minutes, and for the last two minutes also those of the fifth."""
    for p, name in OTHERS.items():
        h = hour([name])
        tests = [({"piece": i}, t) for i, t in enumerate(h["test"], 2)]
        jobs = [({"person": p, "clips_of": 1, "clip": i}, [c], tests) for i, c in enumerate(h["clips"])]
        jobs += [({"person": p, "clips_of": 5, "clip": i}, [c], tests[-1:]) for i, c in enumerate(h["late"])]
        for spot in SPOTS:
            if np.isfinite(h["clips"][0]["x"][0, SPOTS.index(spot)]):
                for seed in SEEDS if spot == SPOT else [0]:
                    once(f"person {p}", NEW, seed, spot, jobs)
    gather("others", "person *.csv")


def run_days():
    """The person with the eight days (numbered 0 to 7). A clip of any day, read alone, for all days; one clip of each earlier day, read together (clip_day
    -1); at the other spots only what the comparisons need, with one seed. And how the sensors were tilted in every recording."""
    days = [hour(names) for names in DAYS]
    tests = [[({"day": d, "piece": i}, t) for i, t in enumerate(h["test"], 2)] for d, h in enumerate(days)]
    alone = lambda wanted: [({"clip_day": c, "clip": i}, [clip], [t for d in range(8) if wanted(c, d) for t in tests[d]]) for c, h in enumerate(days) for i, clip in enumerate(h["clips"])]
    together = [({"clip_day": -1, "clip": i}, [h["clips"][i] for h in days[:d]], tests[d]) for d in range(1, 8) for i in range(len(CLIPS))]
    everything = alone(lambda c, d: True) + together

    def by_clip_day(model, seed, spot, jobs):  # a file for each, so that little is lost if the run is stopped
        for c in sorted({about["clip_day"] for about, *_ in jobs}):
            once(f"days, clip {c}", model, seed, spot, [j for j in jobs if j[0]["clip_day"] == c])
    for seed in SEEDS:
        by_clip_day(NEW, seed, SPOT, everything)
    by_clip_day("lookup", 0, SPOT, everything)
    for spot in SPOTS:
        by_clip_day(NEW, 0, spot, alone(lambda c, d: c in (0, d - 1, d)))
    for seed in SEEDS:
        by_clip_day(NO_CLIP, seed, SPOT, everything[:1])  # it does not look at the clip
        by_clip_day(UNET, seed, SPOT, everything)
    tilt = [{"day": d, "recording": i, "spot": s, **dict(zip("xyz", np.nanmedian(v, 0)))} for d, names in enumerate(DAYS) for i, name in enumerate(names)
            for s, v in zip(SPOTS, np.load(RAW / f"{name.replace('/', '_')}.npz")["tilt"])]
    pd.DataFrame(tilt).to_csv(OUT / "tilt.csv", index=False)
    gather("days", "days*.csv")


# ---------------------------------------------------------------- summary

SOURCES = {"same day": lambda g: g.clip_day == g.day, "the day before": lambda g: g.clip_day == g.day - 1, "the first day": lambda g: g.clip_day == 0,
           "one clip of each earlier day": lambda g: g.clip_day == -1}


def per_day(d: pd.DataFrame, source: str, col="r") -> pd.Series:
    """Days 1 to 7, each the mean over clips, seeds and pieces."""
    d = d[d.day > 0]
    return d[SOURCES[source](d)].groupby("day")[col].mean()


def turned(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Angle in degrees between the directions of gravity in two recordings, per spot."""
    a, b = (v.set_index("spot")[["x", "y", "z"]] for v in (a, b))
    return np.degrees(np.arccos(((a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))).clip(-1, 1)))


def comparisons(d: pd.DataFrame, o: pd.DataFrame) -> dict:
    rows, main = {}, {m: d[(d.model == m) & (d.spot == SPOT)] for m in (NEW, UNET)}
    row = lambda c, old, new: {"units": c["people"], new: c["fine-tuned U-Net"], old: c["lookup"], "difference": c["difference"], "95%": c["95% interval"],
                               "higher for": c["lookup better"], "verdict": verdict(c)}
    for m in (NEW, UNET):
        for source in ("the day before", "the first day"):
            rows[f"{m}: clip of {source}"] = row(compare(per_day(main[m], source), per_day(main[m], "same day")), "older clip", "newer clip")
    last = o[(o.spot == SPOT) & (o.piece == 6)]
    first, fifth = (last[last.clips_of == k].groupby("person").r.mean() for k in (1, 5))
    rows[f"{NEW}: clip 40 minutes older, 16 people"] = row(compare(first, fifth), "older clip", "newer clip")
    return rows


def summarize():
    d, o, tilt = pd.read_csv(OUT / "days.csv"), pd.read_csv(OUT / "others.csv"), pd.read_csv(OUT / "tilt.csv")
    main = {m: d[(d.model == m) & (d.spot == SPOT)] for m in (NEW, UNET, "lookup", NO_CLIP)}
    wide, spots = {}, {}
    for m in (NEW, UNET, "lookup"):
        wide[m] = {s: per_day(main[m], s).mean() for s in SOURCES}
    wide[NO_CLIP] = {"no clip": main[NO_CLIP].query("day > 0").groupby("day").r.mean().mean()}
    beats = {s: {k: per_day(main[NEW], s, k).mean() for k in ("beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r")} for s in SOURCES}
    seed0 = o[(o.seed == 0) & (o.clips_of == 1)].groupby(["spot", "person"]).r.mean().unstack()
    for s in SPOTS:
        g = d[(d.model == NEW) & (d.spot == s) & (d.seed == 0)]
        spots[s] = {"16 other people": seed0.loc[s].mean(), "lowest of them": seed0.loc[s].min(), **{f"8 days: {k}": per_day(g, k).mean() for k in list(SOURCES)[:3]}}
    grid = main[NEW][main[NEW].clip_day >= 0].groupby(["clip_day", "day"]).r.mean().unstack()
    apart = {k: {"pairs of days": 8 - k, "loss of r": np.mean([grid.loc[c + k, c + k] - grid.loc[c, c + k] for c in range(8 - k)])} for k in range(1, 8)}
    recording = lambda day, i: tilt[(tilt.day == day) & (tilt.recording == (tilt[tilt.day == day].recording.max() if i < 0 else i))]
    angles = {"within a day (first to last recording)": pd.concat([turned(recording(k, 0), recording(k, -1)) for k in range(1, 8)], axis=1).T,
              "from one day to the next": pd.concat([turned(recording(k - 1, 0), recording(k, 0)) for k in range(1, 8)], axis=1).T}
    table = lambda x, digits=3: pd.DataFrame(x).T.infer_objects().round(digits).to_markdown()
    lines = ["# Does a calibration still work the next day? (generated by scripts/next_day.py)", "",
             f"Mean r between drawn and real ECG, sensor at {SPOT}. One person on eight days in a row (day 0 to 7), sensors put on anew every day. Every number is the mean over",
             "5 clips of 10 s, 3 seeds and two minutes of each later 10 minutes of the hour, then over days 1 to 7.", "",
             "## 1. The comparisons", "", table(comparisons(d, o)), "",
             f"Rule fixed in advance: 'as good' = at most {MARGIN} below, 'better' = more than {MARGIN} above and higher for at least two thirds of the days or people, otherwise 'falls short'.", "",
             "## 2. All methods", "", table(wide), "", "## 3. The heartbeats, " + NEW, "", table(beats), "",
             "## 4. Every pair of days, " + NEW, "", "Rows: day of the clip. Columns: day of the test.", "", grid.round(3).to_markdown(), "",
             "Loss against the clip of the same day, by the number of days between clip and test:", "", table(apart), "",
             f"## 5. The six spots on the chest, {NEW} (seed 0)", "", table(spots), "",
             "## 6. How far the sensors turned (degrees, median over the days)", "", table({k: v.median() for k, v in angles.items()}, 1), "",
             "## 7. The comparisons as planned, with clips scaled by their whole recording (see scripts/next_day.py)", "",
             table(comparisons(*(pd.read_csv(OUT / f"{k}_as_planned.csv") for k in ("days", "others")))), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """Mean r on days 1 to 7, for three ages of the clip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK2, MUTED, ORANGE, SURFACE
    d = pd.read_csv(OUT / "days.csv")
    d = d[(d.model == NEW) & (d.spot == SPOT)]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    for source, color, side in zip(("same day", "the day before", "the first day"), (INK2, BLUE, ORANGE), (-0.15, 0, 0.15)):
        r = per_day(d, source)
        ax.plot(r.index + side, r, "o", ms=9, color=color, label=f"clip of the {source}".replace("the the", "the"))
    ax.set_xlabel("day of the test (the first day is day 0)", fontsize=9, color=INK2)
    ax.set_ylabel("mean r between drawn and real ECG", fontsize=9, color=INK2)
    ax.legend(fontsize=9, frameon=False, labelcolor=INK2, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    ax.grid(axis="y", color=MUTED, lw=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "days.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"prep": prep, "others": run_others, "days": run_days, "summary": summarize, "figure": figure}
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
