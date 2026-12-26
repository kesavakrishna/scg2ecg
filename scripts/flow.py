"""A flow-matching model in place of the 2022 GAN: it draws several possible ECGs for the same chest vibration.

A GAN learns from a second network that judges its drawings. Flow matching needs no judge: the network learns to turn random
noise into an ECG in small steps, and every new noise gives another possible ECG. The network is the U-Net used throughout
(1.9 million numbers, two more input channels), with the same people, folds, seeds and test data as the GANs (scripts/gans.py).

Plan, fixed before any of the final models was trained and before any test person was drawn:
  Two versions, 4 folds x 3 seeds each. 'plain': the GANs' training data. 'made-up people': every training window is changed as if
    it came from another person: the ECG earlier or later by a random delay (SD 20 ms), and both signals slightly changed in
    shape. On the development people the plain version was sure of itself even where it was wrong; it has seen only 10 people.
  Each of the 16 people is drawn 8 times by models that never saw them, without calibration and after fine-tuning on the
    person's first 30 s (100 steps, as the U-Net). Scored: one drawing, and the average of the 8. [Correction, after the plan: the
    stored U-Net results used 50 to 400 steps, chosen per fold on the tuning people (results/calibration/finetune_choice.csv).]
  1. Score. The average against the U-Net (r 0.616 without calibration, 0.973 with it) and the GANs (best: 0.617). Rule as before:
     'better' = more than 0.02 above and higher for at least two thirds of the people, 'as good' = at most 0.02 below, otherwise
     'falls short'. Expected: no better than the U-Net. One drawing has to score lower than the average.
  2. Honesty. How often does the real ECG lie between the lowest and the highest of the 8 drawings? 78% (7 in 9) would be right.
     Expected: the plain version is far too sure of itself, made-up people bring it closer.
  3. Warning. Does the agreement between the drawings of a beat tell good beats from bad ones (Spearman with the beat's r)? The
     agreement of three U-Nets gave 0.356 (results/confidence); 'better' = more than 0.05 above that.
  4. Pure noise as input (as in scripts/clinical.py). Do the drawings disagree more than for a real vibration?

Development (seed 0, trained on fold 0's people; judged on its two tuning people, who are test people of other folds, as for the GANs,
and on SensSmartTech people 1-4). Average r / agreement between the drawings without calibration: plain 0.21 / 0.82, made-up
people 0.26 / 0.26. White instead of band-limited noise, and 4 or 25 instead of 10 steps from noise to ECG, changed nothing.
Delays of 40 ms were more honest, but cost the easiest person 0.16. Half the training was slightly worse on CEBS. 300 steps on the
clip made the drawings too sure again. The size of the delays was set knowing how early or late the U-Net is for the 16 people (SD 27 ms,
results/gans/lags.csv), so the made-up-people version is not blind to them.

Writes results/flow/{per_person.csv, noise.csv, summary.md, drawings.png}; weights (*.pt) and parts/ are not in git.
Run from the repo root:  .venv\\Scripts\\python -m scripts.flow [--part train test noise summary figure]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from scg2ecg.data import ECG_BAND
from scg2ecg.gate import seed_agreement
from scg2ecg.metrics import detect_r_peaks, pearson
from scg2ecg.models import UNet1d
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import load_segments, normalize_scg, stitch_predict

from .calibration import calib_segment, load_unet, scored
from .confidence import POST, PRE
from .heart_rate import finetune_clips
from .in_context import MARGIN, filtered, random_filters
from .lookup import compare
from .simple_models import DEV, FS, LEN, SEEDS, segs

OUT = RESULTS / "flow"
STEPS, BATCH, LR = 2000, 96, 2e-3
DELAY_MS, SHAPE_X, SHAPE_Y = 20, 1.0, 0.6  # how much made-up people differ from the real ones
DRAWS, EULER = 8, 10  # ECGs drawn per recording; steps from noise to ECG
CLIP_S = 30
VERSIONS = ("plain", "made-up people")


def noise(k: int, n: int, g=None):
    """(k, n) Gaussian noise in the ECG's own frequency band, SD 1."""
    f = torch.fft.rfftfreq(2 * n, 1 / FS, device=DEV)
    keep = ((f >= ECG_BAND[0]) & (f <= ECG_BAND[1])).float()
    z = torch.fft.irfft(torch.fft.rfft(torch.randn(k, 2 * n, device=DEV, generator=g)) * keep, 2 * n)[:, :n]
    return z / keep.mean().sqrt()


def loss(m, x, y):
    """x, y: (B, 1, n) vibration and ECG. On the straight line from noise (t = 0) to the ECG (t = 1), at a random point, the network
    has to name the direction of the line."""
    t, z = torch.rand(len(y), 1, 1, device=DEV), noise(len(y), y.shape[-1])[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
        v = m(torch.cat([(1 - t) * z + t * y, x, t.expand_as(y)], 1))
    return F.mse_loss(v.float(), y - z)


@torch.no_grad()
def draw(m, x: np.ndarray, seed: int, k: int = DRAWS, steps: int = EULER) -> np.ndarray:
    """(k, n): k possible ECGs for a vibration of any length. The overlapping 4 s windows take every step together, blended as in
    stitch_predict, so each ECG is one continuous signal."""
    n = len(x)
    at = torch.tensor([*range(0, n - LEN, LEN // 2), n - LEN], device=DEV)[:, None] + torch.arange(LEN, device=DEV)
    w = torch.hann_window(LEN, periodic=False, device=DEV) + 1e-3
    total = torch.zeros(n, device=DEV).index_add_(0, at.flatten(), w.repeat(len(at)))
    X, z = torch.from_numpy(x).to(DEV)[at].expand(k, -1, -1), noise(k, n, torch.Generator(DEV).manual_seed(seed))
    for i in range(steps):
        now = torch.stack([z[:, at], X, torch.full_like(X, i / steps)], 2).flatten(0, 1)  # (k x windows, 3, LEN)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            v = torch.cat([m(b).float() for b in now.split(256)])[:, 0].unflatten(0, (k, -1))
        z = z + torch.zeros_like(z).index_add_(1, at.flatten(), (v * w).flatten(1)) / total / steps
    return z.cpu().numpy()


def fit(m, batches, steps: int):
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, steps, pct_start=0.1)
    for _, (x, y) in zip(range(steps), batches):
        l = loss(m, x.to(DEV), y.to(DEV))
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m.eval()


def train(people, seed: int, made_up: bool = False):
    """made_up: every window is changed as if it came from another person, so that the network learns that people differ: the ECG comes a
    little earlier or later, and both signals change their shape a little."""
    torch.manual_seed(seed)
    rec = segs(people, "all")
    X, Y = (torch.from_numpy(np.concatenate([d[c] for d in rec]).astype(np.float32)).to(DEV) for c in "xy")
    ends = np.cumsum([len(d["x"]) for d in rec])
    starts = torch.cat([torch.arange(e - len(d["x"]), e - LEN, 32) for e, d in zip(ends, rec)]).to(DEV)  # windows inside one recording

    def batches():
        while True:
            at = starts[torch.randint(len(starts), (BATCH, 1), device=DEV)] + torch.arange(LEN, device=DEV)
            if not made_up:
                yield X[at][:, None], Y[at][:, None]
                continue
            late = (torch.randn(BATCH, 1, device=DEV) * DELAY_MS * FS / 1000).round().long()
            x, y = X[at], Y[(at + late).clamp(0, len(Y) - 1)]
            x = x + SHAPE_X * torch.rand(BATCH, 1, device=DEV) * filtered(x, random_filters(BATCH, 65))
            y = y + SHAPE_Y * torch.rand(BATCH, 1, device=DEV) * filtered(y, random_filters(BATCH, 33))
            yield (x / x.std(1, keepdim=True))[:, None], (y / y.std(1, keepdim=True))[:, None]
    return fit(UNet1d(cin=3).to(DEV), batches(), STEPS)


def check():
    """Planted case: the ECG is the vibration's pulses, upright or upside down at random (one sign per window). A network that predicts
    has to answer zero; drawings must be of full height, and some must be upright and some upside down."""
    torch.manual_seed(0)
    rng, pulse = np.random.default_rng(0), np.exp(-0.5 * (np.arange(-60, 61) / 12) ** 2)

    def batches():
        while True:
            x = np.stack([np.convolve(np.bincount(rng.integers(0, LEN, 4), minlength=LEN), pulse, "same") for _ in range(16)])[:, None]
            yield (torch.from_numpy(a).float() for a in (3 * x, 3 * x * rng.choice([-1, 1], (16, 1, 1))))
    m = fit(UNet1d(ch=(16, 32, 64), cin=3).to(DEV), batches(), 400)
    x = 3 * np.convolve(np.isin(np.arange(LEN), [300, 900, 1500]), pulse, "same").astype(np.float32)
    size = draw(m, x, 0, k=32) @ x / (x @ x)  # 1: as the vibration, -1: upside down
    print("planted case, size of 32 drawings:", np.sort(size).round(2))
    assert (np.abs(np.abs(size) - 1) < 0.3).mean() > 0.8 and 6 < (size > 0).sum() < 26, size


# ---------------------------------------------------------------- training and tests

weights = lambda version, k, seed: OUT / f"{version} fold{k} seed{seed}.pt"
part = lambda kind, version, k, seed: OUT / "parts" / f"{kind} {version} {k} {seed}.csv"
JOBS = [(v, k, seed) for seed in SEEDS for v in VERSIONS for k in range(4)]


def run_train():
    torch.backends.cudnn.benchmark = True
    for version, k, seed in JOBS:
        path = weights(version, k, seed)
        if not path.exists():
            t0 = time.time()
            torch.save(train(get_splits()["folds"][k]["train"], seed, version == "made-up people").state_dict(), path)
            print(f"trained {path.stem} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def load(version: str, k: int, seed: int):
    m = UNet1d(cin=3).to(DEV)
    m.load_state_dict(torch.load(weights(version, k, seed), map_location=DEV))
    return m.eval()


def judge(m, test: list[dict], seed: int, base: dict) -> tuple[list[dict], pd.DataFrame]:
    """Scores of one drawing and of the average drawing; and per beat how alike the drawings are and how good the average is."""
    draws = [draw(m, t["x"], seed) for t in test]
    rows = [scored({**base, "output": name}, test, [f(d) for d in draws]) for name, f in (("one drawing", lambda d: d[0]), ("average", lambda d: d.mean(0)))]
    # if the drawings covered the truth as they should, the real ECG would lie between the lowest and the highest 7 times in 9
    inside = np.concatenate([(t["y"] >= d.min(0)) & (t["y"] <= d.max(0)) for t, d in zip(test, draws)]).mean()
    beats = [{**base, "alike": seed_agreement(list(d[:, r - PRE:r + POST])), "quality": pearson(t["y"][r - PRE:r + POST], d[:, r - PRE:r + POST].mean(0))}
             for t, d in zip(test, draws) for r in t["r"] if PRE < r < len(t["y"]) - POST]
    return [{**r, "inside": inside} for r in rows], pd.DataFrame(beats)


def one_test(job):
    """The fold's test people, without calibration and after calibration on their first 30 s."""
    version, k, seed = job
    t0, m, rows, beats = time.time(), load(*job), [], []
    for s in get_splits()["folds"][k]["test"]:
        test, clip = segs([s], "late"), load_segments([calib_segment(s, CLIP_S)], FS)[0]
        for c, net in ((0, m), (CLIP_S, finetune_clips(m, [(clip["x"], clip["y"])], seed, loss_fn=loss))):
            r, b = judge(net, test, seed, {"version": version, "fold": k, "seed": seed, "subject": s, "calib_s": c})
            rows += r
            beats.append(b)
    pd.concat(beats).round(4).to_csv(part("beats", *job), index=False)
    pd.DataFrame(rows).to_csv(part("scores", *job), index=False)
    print(f"{version}, fold {k}, seed {seed} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_test():
    """Skips what is done, so an interrupted run can go on."""
    (OUT / "parts").mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(one_test, [j for j in JOBS if not part("scores", *j).exists()]))
    pd.concat(pd.read_csv(part("scores", *j)) for j in JOBS).to_csv(OUT / "per_person.csv", index=False)


def run_noise():
    """The inputs of scripts/clinical.py (flatline): one minute of real vibration, of the same shuffled, and of white noise.
    How alike are the 8 drawings, and for comparison the outputs of the fold's three U-Nets?"""
    rows, rng, n, b = [], np.random.default_rng(0), 60 * FS, int(0.05 * FS)
    for k, fold in enumerate(get_splits()["folds"]):
        x = segs(fold["test"][:1], "late")[0]["x"][:n]
        for name, xi in (("real vibration", x), ("shuffled vibration", normalize_scg(x.reshape(-1, b)[rng.permutation(n // b)].ravel(), FS)),
                         ("white noise", rng.standard_normal(n).astype(np.float32))):
            sets = {(v, seed): draw(load(v, k, seed), xi, seed) for v in VERSIONS for seed in SEEDS}
            sets[("three U-Nets", -1)] = np.stack([stitch_predict(load_unet(k, seed), xi, LEN, DEV) for seed in SEEDS])
            rows += [{"fold": k, "input": name, "outputs": o, "seed": seed, "alike": seed_agreement(list(d)), "sd": d.std(1).mean(),
                      "beats_per_min": np.mean([len(detect_r_peaks(e, FS)) for e in d])} for (o, seed), d in sets.items()]
    pd.DataFrame(rows).to_csv(OUT / "noise.csv", index=False)


# ---------------------------------------------------------------- summary

M = ["r", "rmse", "beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r", "r_amp_ratio"]


def summarize():
    d, alone = pd.read_csv(OUT / "per_person.csv"), pd.read_csv(OUT / "noise.csv")
    beats = pd.concat(pd.read_csv(f) for f in sorted((OUT / "parts").glob("beats *.csv")))
    gans = pd.read_csv(RESULTS / "gans" / "per_person.csv")
    tuned = pd.read_csv(RESULTS / "calibration" / "per_person.csv").query("method == 'unet_finetune' and calib_s == @CLIP_S")
    unet = {0: gans[gans.method == "unet"].groupby("subject")[M].mean(), CLIP_S: tuned.groupby("subject")[M].mean()}
    pix = gans[gans.method == "pix2pix_adv0.1"].groupby("subject")[M].mean()
    scores, rows, trust = {}, {}, {}
    for c, way in ((0, "no calibration"), (CLIP_S, f"{CLIP_S} s of ECG")):
        for v in VERSIONS:
            by = {o: g.groupby("subject")[[*M, "inside"]].mean() for o, g in d[(d.version == v) & (d.calib_s == c)].groupby("output")}
            for o in ("average", "one drawing"):
                scores[(way, f"{v}: {o}")] = by[o][M].mean()
                for name, other in {"U-Net": unet[c], **({"pix2pix_adv0.1 (best GAN)": pix} if c == 0 else {})}.items():
                    r = compare(by[o].r, other.r)
                    won = int(r["lookup better"].split(" of ")[0])
                    verdict = "better" if r["difference"] > MARGIN and 3 * won >= 2 * r["people"] else "as good" if r["difference"] >= -MARGIN else "falls short"
                    rows[(way, f"{v}: {o}", name)] = {"flow": r["lookup"], "other": r["fine-tuned U-Net"], "difference": r["difference"], "95%": r["95% interval"], "higher for": r["lookup better"], "verdict": verdict}
            b = beats[(beats.version == v) & (beats.calib_s == c)]
            rho = lambda g: spearmanr(g.alike, g.quality).correlation
            trust[(way, v)] = {"real ECG between lowest and highest": by["average"].inside.mean(), "drawings alike": b.alike.mean(), "r of the average beat": b.quality.mean(),
                               "Spearman, all beats": b.groupby("seed").apply(rho).mean(), "Spearman within a person, median": b.groupby(["seed", "subject"]).apply(rho).groupby("subject").mean().median(),
                               **{f"beats with r < 0.5, {q}% hidden": (b[b.alike >= b.alike.quantile(q / 100)].quality < 0.5).mean() for q in (0, 10, 30)}}
        scores[(way, "U-Net")] = unet[c].mean()
    scores |= {("no calibration", m): gans[gans.method == m].groupby("subject")[M].mean().mean() for m in ("pix2pix_adv0.1", "pix2pix_adv1", "cycle_paired", "cgan_2g6d", "cycle_unpaired")}
    inside = d[(d.calib_s == 0) & (d.output == "average")].groupby(["subject", "version"]).inside.mean().unstack()
    closer = int(((inside["made-up people"] - 7 / 9).abs() < (inside["plain"] - 7 / 9).abs()).sum())
    each = pd.concat({"U-Net": unet[0].r, **{v: g.groupby("subject").r.mean() for v, g in d[(d.calib_s == 0) & (d.output == "average")].groupby("version")}}, axis=1)
    hard = each["U-Net"] < 0.55  # looked at afterwards
    groups = {f"{name} ({len(g)} people)": {**g.mean(), "made-up people higher than the U-Net": (g["made-up people"] > g["U-Net"]).sum()}
              for name, g in (("U-Net below 0.55", each[hard]), ("the others", each[~hard]))}
    table = lambda x: pd.DataFrame(x).T.infer_objects().round(3).to_markdown()
    lines = ["# A flow-matching model that draws several possible ECGs (generated by scripts/flow.py)", "",
             f"{d.subject.nunique()} people, each drawn by models that never saw them, mean over {d.seed.nunique()} seeds. {DRAWS} drawings per recording; 'average' is their mean. "
             "U-Net and GANs: stored results on the same data.", "", "## 1. Score: r against the U-Net and the best GAN", "", table(rows), "",
             f"Rule fixed in advance: 'better' = more than {MARGIN} above and higher for at least two thirds of the people; 'as good' = at most {MARGIN} below.", "",
             "## 2 and 3. Do the drawings know when they are wrong?", "", table(trust), "",
             f"If the drawings covered the truth, the real ECG would lie between the lowest and the highest of them {(DRAWS - 1) / (DRAWS + 1):.0%} of the time. Without calibration, "
             f"made-up people bring this closer for {closer} of {len(inside)} people. Spearman: how alike the drawings of a beat are, against r of their average with the "
             "real beat. The agreement of three U-Nets gave 0.356 over all beats and 0.334 within a person (results/confidence).", "",
             "## 4. Pure noise as input", "", alone.groupby(["outputs", "input"])[["alike", "sd", "beats_per_min"]].mean().round(2).to_markdown(), "",
             "'alike': mean r between the 8 drawings (or between the outputs of the fold's three U-Nets) over one minute.", "",
             "## r per person, no calibration, average drawing", "", each.round(2).to_markdown(), "", table(groups), "",
             "The split at 0.55 was made after seeing the results.", "", "## All scores", "", table(scores), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """All 8 drawings over the real ECG: both versions for a person they never saw, the made-up-people version after calibration, and on
    white noise. The person with the median r (plain version, seed 0, without calibration)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import BLUE, INK, INK2, MUTED, SURFACE
    r = pd.read_csv(OUT / "per_person.csv").query("version == 'plain' and seed == 0 and calib_s == 0 and output == 'average'").sort_values("r")
    row = r.iloc[len(r) // 2]
    s, (plain, m) = int(row.subject), (load(v, int(row.fold), 0) for v in VERSIONS)
    t, clip = segs([s], "late")[0], load_segments([calib_segment(s, CLIP_S)], FS)[0]
    a, n = len(t["x"]) // 2, 20 * FS
    x, y = t["x"][a:a + n], t["y"][a:a + n]
    panels = {f"Trained on 10 real people: 8 drawings for person {s}, whom it has never seen": (draw(plain, x, 0), y),
              "Trained on made-up variations of those people: the same moments, 8 drawings": (draw(m, x, 0), y),
              f"That model after calibration on {CLIP_S} s of this person's ECG": (draw(finetune_clips(m, [(clip["x"], clip["y"])], 0, loss_fn=loss), x, 0), y),
              "That model without calibration, fed pure noise instead of a vibration": (draw(m, np.random.default_rng(0).standard_normal(n).astype(np.float32), 0), None)}
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, sharey=True, facecolor=SURFACE)
    w = slice(8 * FS, 12 * FS)
    for ax, (title, (d, real)) in zip(axes, panels.items()):
        ax.plot(np.arange(4 * FS) / FS, d[:, w].T, color=BLUE, lw=1.1, alpha=0.55, label=[f"{DRAWS} drawings"] + [None] * (DRAWS - 1))
        if real is not None:
            ax.plot(np.arange(4 * FS) / FS, real[w], color=INK, lw=1.4, label="real ECG")
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, labelcolor=INK2, ncol=2)
        ax.set_facecolor(SURFACE)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[-1].set_xlabel("seconds", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "drawings.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"train": run_train, "test": run_test, "noise": run_noise, "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "train" in args.part:
        with ProcessPoolExecutor(1) as pool:  # in a process of its own, which gives its memory back
            pool.submit(check).result()
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
