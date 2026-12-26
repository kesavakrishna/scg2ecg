"""A model that reads the calibration clip instead of being fine-tuned on it ("in-context learning").

Model: the trained version of scripts/lookup.py.
  1. compare  a U-Net turns vibration into 4 sets of 24 numbers every 8 ms (the lookup compares the raw 400 ms).
  2. look up  each new moment takes the clip's ECG and vibration from the moments that compare best (attention), 4 times.
  3. draw     a second U-Net sees the new vibration and what was looked up, and draws the ECG.
Nothing in it changes for a new person. It only gets their clip.

Training: only 16 people, so every example is a made-up person. A window of a real recording and one to three clips of the
same recording get the same random delay, playing speed, vibration filter and ECG filter, so the only way to know the
"person" is to read the clips. Clips and windows also differ from each other the way recordings do: noise, strength, a
slightly different vibration, and another state of the heart (another_state). About 2 minutes per model.

Development: 13 runs of 10 versions, trained on 14 CEBS people and judged on the tune set of scripts/pooled.py: CEBS people 12
and 13 and the first 4 SensSmartTech people (results/in_context/development.csv). Chosen: version H. Training on the real
recordings only (N: no made-up people, heart states or noise) was clearly worse, a vibration speed tied to the heart rate was
worse after exercise, longer training slightly worse.

Plan, fixed before the final models were trained, and before anything was run on the other 27 people or on patients:
  models     version H trained on all 16 CEBS development people, seeds 0-2; and one set per CEBS fold.
  tests      the clips and recordings of scripts/lookup.py, without the 4 SensSmartTech people used for development.
  rule       four comparisons with the fine-tuned U-Net (stored scores) decide: the new sensor at rest (10 s clip), after
             exercise (rest clip; rest + exercise clip), patients (10 s). The model is 'better' if its mean r is more than
             0.02 above and higher for at least two thirds of the people, 'as good' if at most 0.02 below, else it
             'falls short'.
  control    the plain U-Net trained in the same way on the same made-up states of the heart, then fine-tuned as before:
             does a gain come from reading the clip, or from the training examples?
  also       description only: the lookup, CEBS (3, 10, 30 s), patients with 30 s.
Nothing is changed after seeing these results.
Added afterwards, to explain them (description only): everybody with another person's clip, training without the made-up states
of the heart, what exercise does to the vibration, and three development runs (marked in development.csv).

Writes results/in_context/{cebs,sst,rhc,control_sst,control_rhc,wrong_clip,no_states_sst}.csv, summary.md, example.png and the models (*.pt, not in git).
Run from the repo root:  .venv\\Scripts\\python -m scripts.in_context [--part train test control wrong_clip no_states summary figure]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from scg2ecg.models import UNet1d
from scg2ecg.paths import RESULTS
from scg2ecg.splits import get_splits
from scg2ecg.windows import stitch_predict

from . import lookup
from .external import load_rec, recordings
from .heart_rate import finetune_clips
from .pooled import SST_TUNE
from .simple_models import DEV, FS, LEN, SEEDS, segs

OUT = RESULTS / "in_context"
STEPS, PEOPLE, WINDOWS, LR = 600, 24, 4, 2e-3  # per step: 24 made-up people with 4 windows each
CLIPS = (1488, 2496, 4992)  # 3, 5 and 10 s, as multiples of 16
MARGIN = 0.02
ms = lambda t: int(t * FS / 1000)


# ---------------------------------------------------------------- the model

class InContext(nn.Module):
    def __init__(self, heads: int = 4, d: int = 24, cin: int = 1):
        super().__init__()
        self.heads, self.compare, self.draw, self.clip = heads, UNet1d(cin=cin), UNet1d(cin=cin + 2 * heads), None
        self.compare.out = nn.Conv1d(16, heads * d, 4, stride=4)
        self.log_t = nn.Parameter(torch.full((heads, 1, 1), 2.5))

    def features(self, x):  # (B, cin, n) -> (B, heads, n/4, d), unit length
        return F.normalize(self.compare(x).float().unflatten(1, (self.heads, -1)), dim=2).transpose(2, 3)

    def read(self, clips):  # [(SCG, ECG), ...], (B, cin, n) and (B, 1, n): what to compare with, and the 4 ECG + 4 SCG samples there
        return (torch.cat([self.features(x) for x, _ in clips], 2),
                torch.cat([torch.cat([a.unflatten(-1, (-1, 4))[:, 0] for a in (y, x)], -1) for x, y in clips], 1))

    def forward(self, x, clip=None):
        K, V = clip or self.clip
        rep = len(x) // len(K)  # windows per person
        K, V = K.repeat_interleave(rep, 0), V.repeat_interleave(rep, 0)[:, None].expand(-1, self.heads, -1, -1)
        got = F.scaled_dot_product_attention((self.log_t.exp() * self.features(x)).contiguous(), K.contiguous(), V.contiguous(), scale=1.0)
        got = got.unflatten(-1, (2, 4)).transpose(2, 3).flatten(1, 2).flatten(-2)  # (B, 2 x heads, n): ECG and SCG per head
        looked_up = got[:, ::2].mean(1, keepdim=True)
        y = looked_up + self.draw(torch.cat([x, got.to(x.dtype)], 1)).float()
        return (y, looked_up) if clip else y

    @torch.no_grad()
    def set_clip(self, clips):  # the ECG of a clip must have a standard deviation of about 1, as in training; see docs/25_next_day.md
        self.eval()
        t = lambda a: torch.from_numpy(a[:len(a) // 16 * 16].reshape(1, len(a) // 16 * 16, -1).copy()).transpose(1, 2).to(DEV)
        self.clip = self.read([(t(x), t(y)) for x, y in clips])
        return self


# ---------------------------------------------------------------- made-up people

def another_state(x, y, r, rng, block: int = 40):
    """The same recording with the heart in another state, redrawn every 40 beats: beats 0.85 to 1.9 times faster, and the
    vibration after each R-peak played at its own speed, so its delay changes too. The speed is mostly independent of the heart
    rate, as in real exercise. The ECG keeps its QRS; its QT shrinks by about the square root of the rate, and the P wave
    stays close to the QRS. Returns x, y, R-peaks."""
    xs, ys, rs = [], [], [0]
    for i, (a, b) in enumerate(zip(r[:-1], r[1:])):
        if i % block == 0:
            f = np.exp(rng.uniform(np.log(0.85), np.log(1.9)))
            length, qt_power = f ** -0.4 * np.exp(rng.uniform(np.log(0.65), np.log(1.15))), rng.uniform(0.3, 0.6)
        L = b - a
        N, old = max(round(L / f), min(ms(360), L)), np.arange(a, b + 1)
        t, systole = np.arange(N), min(ms(420), 0.6 * L)
        xs.append(np.interp(a + np.interp(t, [0, min(systole * length, 0.85 * N), N], [0, systole, L]), old, x[a:b + 1]))
        qt, pq = min(0.42 * np.sqrt(L * FS), 0.62 * L), min(ms(200), 0.25 * L)
        new_pq = min(pq * f ** -0.3, 0.4 * N)
        new_qt = min(ms(50) + (qt - ms(50)) * f ** -qt_power, N - new_pq - 5)
        ys.append(np.interp(a + np.interp(t, [0, ms(50), new_qt, N - new_pq, N - ms(50), N], [0, ms(50), qt, L - pq, L - ms(50), L]), old, y[a:b + 1]))
        rs.append(rs[-1] + N)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32), np.array(rs[:-1])


class Recordings:
    """Everybody's recordings in one long tensor, each as recorded and in two versions with other states.
    load(person): their recordings; "state": 1 marks one that already is in another state (after exercise)."""

    def __init__(self, people, seed, states: bool = True, load=lambda s: segs([s], "all")):
        rng, self.people, self.states, self.parts, X, Y, n = np.random.default_rng(seed), people, states, {}, [], [], 0
        for s in people:
            rec = load(s)
            both = [(d["x"], d["y"], d.get("state", 0)) for d in rec]
            both += [(*another_state(d["x"], d["y"], d["r"], rng)[:2], 1) for d in rec if not d.get("state") for _ in range(2)]
            self.parts[s] = []
            for x, y, changed in both:
                self.parts[s].append((n, len(x), changed))
                X.append(x)
                Y.append(y)
                n += len(x)
        self.X = torch.from_numpy(np.concatenate(X))
        X.clear()  # frees memory for the second half
        self.Y = torch.from_numpy(np.concatenate(Y))

    def place(self, s, need, changed, rng) -> int:
        """A random start for this person with room for `need` samples (and 200 on both sides)."""
        parts = [p for p in self.parts[s] if p[2] == (changed and self.states) and p[1] > need + 400]
        size = np.array([p[1] for p in parts])
        a, n, _ = parts[rng.choice(len(parts), p=size / size.sum())]
        return a + 200 + int(rng.integers(0, n - need - 400))

    def read(self, Z, starts, n, speed):
        p = starts[:, None].double() + torch.arange(n, device=DEV) * speed[:, None]
        i = p.long()
        w, i = (p - i).float(), i.cpu()
        return Z[i].to(DEV) * (1 - w) + Z[i + 1].to(DEV) * w

    def cut(self, starts, n, speed, delay):
        """(B, n) SCG and ECG, played at `speed`, the ECG moved by `delay` samples."""
        return self.read(self.X, starts, n, speed), self.read(self.Y, starts.double() + delay, n, speed)


def random_filters(b, k):
    w = torch.randn(b, 1, k, device=DEV) * torch.hann_window(k + 2, periodic=False, device=DEV)[1:-1]
    return w / w.norm(dim=-1, keepdim=True)


def filtered(z, w):  # each row with its own filter
    return F.conv1d(z[None], w, padding=w.shape[-1] // 2, groups=len(z))[0]


def wobble(b, n, every):  # slow random curve, drawn every `every` samples
    return F.interpolate(torch.randn(b, 1, n // every + 2, device=DEV), size=n, mode="linear")[:, 0]


def recorded_again(x, rng):
    """What differs from recording to recording: the vibration a little, its strength, and noise below about 40 Hz."""
    b, n = x.shape
    U = lambda lo, hi: torch.from_numpy(rng.uniform(lo, hi, b)).float().to(DEV)[:, None]
    x = (x + U(0, 0.7) * filtered(x, random_filters(b, 65))) * torch.exp(U(0, 0.6) * wobble(b, n, 80))
    noise = filtered(wobble(b, n, 6), random_filters(b, int(rng.choice([17, 65, 129]))))
    x = x / x.std(1, keepdim=True) + U(0, 0.8) * noise / noise.std(1, keepdim=True)
    return x / x.std(1, keepdim=True)


def examples(rec: Recordings, rng, clip_len: int, clips: int, new_people: bool = True):
    """Clips [(SCG, ECG), ...] of PEOPLE made-up people and WINDOWS new windows of each: (P, 1, n), (P x W, 1, LEN)."""
    who = rng.choice(rec.people, PEOPLE)
    U = lambda lo, hi: torch.from_numpy(rng.uniform(lo, hi, PEOPLE)).float().to(DEV)
    on = float(new_people)
    speed, delay, flip = 1 + on * U(-0.15, 0.15), on * U(-ms(100), ms(100)), 1 - 2 * on * (U(0, 1) < 0.3).float()
    fx, fy, ax, ay = random_filters(PEOPLE, 65), random_filters(PEOPLE, 33), on * U(0, 1.5), on * U(0, 0.6)

    def cut(n, changed, rep=1):
        same = lambda a: a.repeat_interleave(rep, 0)  # what makes the person: shared by all their clips and windows
        at = [rec.place(s, int(1.2 * n) + 60, c, rng) for s, c in zip(np.repeat(who, rep), changed)]
        x, y = rec.cut(torch.tensor(at, device=DEV), n, same(speed), same(delay))
        x = (x + same(ax)[:, None] * filtered(x, same(fx))) * same(flip)[:, None]
        y = y + same(ay)[:, None] * filtered(y, same(fy))
        return recorded_again(x, rng)[:, None], y[:, None]

    c = [cut(clip_len, (rng.random(PEOPLE) < (0.7 if j else 0.2)).astype(int)) for j in range(clips)]
    x, y = cut(LEN, (rng.random(PEOPLE * WINDOWS) < 0.6).astype(int), WINDOWS)
    sd = torch.cat([b for _, b in c], -1).std(-1, keepdim=True)
    return [(a, b / sd) for a, b in c], x, y / sd.repeat_interleave(WINDOWS, 0)


# ---------------------------------------------------------------- training

def train(people, seed: int, in_context: bool = True, states: bool = True, rec: Recordings | None = None, cin: int = 1, draw=examples) -> nn.Module:
    """in_context=False: the control, a plain U-Net trained in the same way on the same made-up states of the heart, but on
    the real people (without the clip it could not know who a made-up person is). states=False: without these states.
    rec: prepared recordings of these people, and maybe of others, who are then left out. cin, draw: for other inputs than the
    vibration alone (scripts/heart_sound.py)."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    rng, rec, m = np.random.default_rng(seed), rec or Recordings(people, seed, states), (InContext(cin=cin) if in_context else UNet1d(cin=cin)).to(DEV)
    rec.people = people
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, STEPS, pct_start=0.1)
    for _ in range(STEPS):
        clips, x, y = draw(rec, rng, int(rng.choice(CLIPS)) if in_context else CLIPS[0], int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])) if in_context else 1, in_context)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            if in_context:
                p, looked_up = m(x, m.read(clips))
                loss = F.l1_loss(p, y) + 0.5 * F.l1_loss(looked_up, y)
            else:
                loss = F.l1_loss(m(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m.eval()


def run_train():
    """Final models (all 16 CEBS development people) for the other datasets, one set per CEBS fold, and the control."""
    sp = get_splits()
    jobs = {f"final_seed{k}": (sp["dev"], k, True) for k in SEEDS}
    jobs |= {f"control_seed{k}": (sp["dev"], k, False) for k in SEEDS}
    jobs |= {f"no_states_seed{k}": (sp["dev"], k, True, False) for k in SEEDS}  # added after the plan, see run_no_states
    jobs |= {f"fold{i}_seed{k}": (f["train"], k, True) for k in SEEDS for i, f in enumerate(sp["folds"])}
    for name, job in jobs.items():
        path = OUT / f"{name}.pt"
        if not path.exists():
            t0 = time.time()
            torch.save(train(*job).state_dict(), path)
            print(f"trained {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ---------------------------------------------------------------- the tests: same clips and recordings as scripts/lookup.py

@lru_cache(maxsize=5)
def model(name: str) -> nn.Module:
    m = (UNet1d() if "control" in name else InContext()).to(DEV)
    m.load_state_dict(torch.load(OUT / f"{name}.pt", map_location=DEV))
    return m.eval()


def read_clip(seed, clips, fold, name="final"):
    m = model(f"{name}_seed{seed}" if fold is None else f"fold{fold}_seed{seed}").set_clip(clips)
    return lambda x: stitch_predict(m, x, LEN, DEV, batch=16)  # on the CPU, 64 windows and a 30 s clip take 5 GB


def fine_tune(seed, clips, fold, name="control"):
    m = finetune_clips(model(f"{name}_seed{seed}"), clips, seed)
    return lambda x: stitch_predict(m, x, LEN, DEV)


def one_test(job) -> pd.DataFrame:
    test, fit, seed = job
    return getattr(lookup, f"run_{test}")(partial(fit, seed)).assign(seed=seed)


def run_test(tests=("sst", "rhc", "cebs")):
    with ProcessPoolExecutor(3) as pool:
        for test in tests:
            pd.concat(pool.map(one_test, [(test, read_clip, k) for k in SEEDS])).to_csv(OUT / f"{test}.csv", index=False)


def run_control():
    for test in ("sst", "rhc"):
        pd.concat([one_test((test, fine_tune, k)) for k in SEEDS]).to_csv(OUT / f"control_{test}.csv", index=False)


def run_wrong_clip():
    """Added after the plan, description only: does the model use the clip? The same test, everybody with the clip of the person
    before them."""
    clips = []
    lookup.run_sst(lambda c, _: clips.append(c) or (lambda x: x))  # first round: only collect the clips, two sets per person
    before = iter(clips[-2:] + clips[:-2])
    lookup.run_sst(lambda _, fold: read_clip(0, next(before), fold)).to_csv(OUT / "wrong_clip.csv", index=False)


def run_no_states():
    """Added after the plan, description only: the same model, trained without the made-up states of the heart."""
    pd.concat([one_test(("sst", partial(read_clip, name="no_states"), k)) for k in SEEDS]).to_csv(OUT / "no_states_sst.csv", index=False)


def check():
    """Planted case: ECG spikes at known R-peaks and a vibration pulse 100 ms after each. In other states of the heart the spikes must
    sit at the returned R-peaks, and the pulse must follow after 50 to 125 ms. And the clip must matter."""
    r, kernel = np.arange(1, 400) * 430, np.hanning(9)
    pulses = lambda late: np.convolve(np.isin(np.arange(len(r) * 430 + 900), r + ms(late)), kernel, "same")
    x, y, new_r = another_state(pulses(100), pulses(0), r, np.random.default_rng(0))
    at = np.array([np.argmax(x[k:k + ms(400)]) for k in new_r[1:-1]]) * 1000 / FS
    assert 48 <= at.min() and at.max() <= 125 and at.std() > 10, (at.min(), at.max(), at.std())
    assert all(np.argmax(y[k - 40:k + 40]) == 40 for k in new_r[1:-1])
    m, noise = InContext().to(DEV), np.random.default_rng(0).standard_normal((3, 4096)).astype(np.float32)
    a, b = (stitch_predict(m.set_clip([(noise[0], c)]), noise[2], LEN, DEV) for c in (noise[1], -noise[1]))
    assert np.abs(a - b).mean() > 1e-3


# ---------------------------------------------------------------- summary

def exercise_effect() -> str:
    """What exercise does to the vibration: each person's average beat, 10 to 300 ms after the R-peak, at rest against a second
    rest recording and against the first one after exercise, as it is and played faster or slower for the best match."""
    lag, w, rows = np.arange(-ms(20), ms(620)), np.arange(ms(10), ms(300)), []
    for _, g in recordings().groupby("subject"):
        rest, fast = (g[g.state == k].to_dict("records") for k in "BA")
        if len(rest) < 2 or len(fast) < 2:
            continue
        beats = []
        for d in map(load_rec, (rest[0], rest[1], fast[0])):
            r = d["r"][(d["r"] >= -lag[0]) & (d["r"] < len(d["x"]) - lag[-1])]
            beats.append(d["x"][r[:, None] + lag].mean(0) if len(r) > 9 else None)
        if any(b is None for b in beats):  # no usable heartbeats in the ECG
            continue
        match = lambda b, length: np.corrcoef(np.interp(w / length, lag, beats[0]), b[w - lag[0]])[0, 1]
        best = max(np.arange(0.5, 1.31, 0.01), key=lambda v: match(beats[2], v))
        rows.append((match(beats[1], 1), match(beats[2], 1), best, match(beats[2], best)))
    a = np.median(rows, 0)
    return (f"Average vibration beat, 10 to 300 ms after the R-peak, median of {len(rows)} people: at rest against another rest recording r {a[0]:.2f}; "
            f"against the first recording after exercise r {a[1]:.2f}; the same with the rest beat played in {a[2]:.2f} of its time (best match) r {a[3]:.2f}.")


def summarize():
    old = {"sst": pd.read_csv(RESULTS / "heart_rate" / "per_recording.csv"),
           "rhc": pd.read_csv(RESULTS / "rhc" / "transfer.csv").query("visit == 1 and method == 'unet_finetune'")}
    get = lambda folder, name: {t: pd.read_csv(folder / f"{name}{t}.csv") for t in ("sst", "rhc")}
    methods = {"in-context": get(OUT, ""), "fine-tuned U-Net": old, "control": get(OUT, "control_"), "lookup": get(lookup.OUT, "")}
    used = sorted(recordings().subject.unique())[:SST_TUNE]
    tests = {"new sensor, at rest (10 s)": ("sst", "rest_10s", "B"), "after exercise, rest clip only": ("sst", "rest_10s", "A"),
             "after exercise, rest + exercise clip": ("sst", "rest_fast", "A"), "heart-failure patients (10 s)": ("rhc", 10),
             "new sensor, at rest, rest + exercise clip": ("sst", "rest_fast", "B"), "heart-failure patients (30 s)": ("rhc", 30)}

    def pick(d, key):
        if key[0] == "rhc":
            return d["rhc"][d["rhc"].calib_s == key[1]].assign(person=lambda t: t.patient, rec=lambda t: t.record)
        d = d["sst"]
        return d[(d.method == key[1]) & (d.state == key[2]) & ~d.subject.isin(used)].assign(person=lambda t: t.subject, rec=lambda t: t.file)

    person = lambda d, col="r": d.groupby(["person", "rec"])[col].mean().groupby("person").mean()  # seeds, then recordings
    rows, other, verdicts = {}, {}, []
    M = ["beat_se", "beat_ppv", "r_timing_abs_ms", "template_r", "beat_r"]
    for i, (name, key) in enumerate(tests.items()):
        r = {m: person(pick(d, key)) for m, d in methods.items()}
        net, con = (lookup.compare(r["in-context"], r[m]) for m in ("fine-tuned U-Net", "control"))
        rows[name] = {"people": net["people"], **{m: r[m].mean() for m in methods}, "minus U-Net": net["difference"],
                      "95%": net["95% interval"], "better for": net["lookup better"], "minus control": con["difference"],
                      "95% ": con["95% interval"], "better for ": con["lookup better"]}
        for m in ("in-context", "fine-tuned U-Net"):
            other[(name, m)] = {c: person(pick(methods[m], key), c).mean() for c in M}
        if i < 4:
            won, n = map(int, net["lookup better"].split(" of "))
            v = "better" if net["difference"] > MARGIN and 3 * won >= 2 * n else "as good" if net["difference"] >= -MARGIN else "falls short"
            verdicts.append(f"- {name}: **{v}** ({net['difference']:+.3f}, higher for {won} of {n})")
    hr = old["sst"].drop_duplicates("file").set_index("file")
    gain, bands = hr.hr / hr.calib_hr_rest, {}
    for m, d in methods.items():
        for clip in ("rest_10s", "rest_fast"):
            t = pick(d, ("sst", clip, "A")).groupby("file").r.mean()
            bands[(clip, m)] = t.groupby(pd.cut(gain[t.index], [0, 1.15, 1.3, 1.5, 3], labels=["<1.15x", "1.15-1.3x", "1.3-1.5x", ">1.5x"]), observed=True).mean()
    cebs, look = pd.read_csv(OUT / "cebs.csv"), pd.read_csv(lookup.OUT / "cebs.csv")
    unet = pd.concat([pd.read_csv(RESULTS / "calibration_parts" / "parts.csv").query("part == 'all'"),
                      pd.read_csv(RESULTS / "calibration" / "per_person.csv").query("method == 'unet_finetune' and calib_s == 30")])
    by = lambda d, c: d[d.calib_s == c].groupby("subject").r.mean()
    rest = {f"CEBS ({c} s)": {"in-context": by(cebs, c).mean(), "fine-tuned U-Net": by(unet, c).mean(), "lookup": by(look, c).mean(),
                              "better than U-Net for": f"{(by(cebs, c) > by(unet, c)).sum()} of {cebs.subject.nunique()}"} for c in (3, 10, 30)}
    dev, wrong, none = pd.read_csv(OUT / "development.csv"), {"sst": pd.read_csv(OUT / "wrong_clip.csv")}, {"sst": pd.read_csv(OUT / "no_states_sst.csv")}
    mix_up = [f"{name} {person(pick(wrong, ('sst', 'rest_10s', state))).mean():.3f}" for name, state in (("at rest", "B"), ("after exercise", "A"))]
    four = {way: {f"{name}, {kind} simulated hearts": person(pick(d, key)).mean() for name, key in list(tests.items())[:3] for kind, d in (("without", a), ("with", b))}
            for way, a, b in (("fine-tuned on the clip", old, methods["control"]), ("reads the clip", none, methods["in-context"]))}
    gap = lookup.compare(*(person(pick(d, ("sst", "rest_10s", "A"))) for d in (methods["in-context"], none)))
    table = lambda d: pd.DataFrame(d).T.infer_objects().round(3).to_markdown()
    lines = ["# A model that reads the calibration clip (generated by scripts/in_context.py)", "",
             f"r per person (mean over 3 seeds, then over recordings), then averaged. Same clips and recordings for every method. The {SST_TUNE} "
             "SensSmartTech people used for development are left out. 95%: bootstrap over people of the mean difference.", "",
             "## The four planned comparisons, and two more", "", table(rows), "", *verdicts, "",
             f"Rule fixed in advance: 'better' = more than {MARGIN} above the fine-tuned U-Net and higher for at least two thirds of the people; "
             f"'as good' = at most {MARGIN} below. Control: the U-Net trained on the same made-up states of the heart, then fine-tuned.", "",
             "## After exercise, by heart rate relative to the rest clip (mean over recordings)", "", pd.DataFrame(bands).T.round(3).to_markdown(), "", exercise_effect(), "",
             "## Does it use the clip?", "", f"With the 10 s rest clip of another person instead (seed 0): r {', '.join(mix_up)}.", "",
             "## Which part of the change matters? (the model without simulated hearts was added after the plan)", "", table(four), "",
             f"After exercise, rest clip, reading the clip: with minus without simulated hearts {gap['difference']:+.3f} (95% {gap['95% interval']}), "
             f"higher for {gap['lookup better']}.", "", "## CEBS (each person tested with a model that never saw them; description only)", "", table(rest), "",
             "## Other scores", "", table(other), "",
             "## Development: versions tried on 2 CEBS people and 4 SensSmartTech people", "", dev.astype(object).where(dev.notna(), "").to_markdown(index=False), ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure():
    """One person after exercise, calibrated only at rest. The person with the median difference between the new model and the
    fine-tuned U-Net; of their recordings, the one closest to their own mean r."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .external import load_models
    from .figures import AQUA, BLUE, INK, INK2, MUTED, ORANGE, SURFACE
    recs = recordings()
    r = {}
    for name, path in (("lookup", lookup.OUT / "sst.csv"), ("fine-tuned U-Net", RESULTS / "heart_rate" / "per_recording.csv"), ("new model", OUT / "sst.csv")):
        d = pd.read_csv(path)
        r[name] = d[(d.method == "rest_10s") & (d.state == "A") & (d.subject > sorted(recs.subject.unique())[SST_TUNE - 1])].groupby(["subject", "file"]).r.mean()
    person = pd.DataFrame({k: v.groupby("subject").mean() for k, v in r.items()})
    gain = (person["new model"] - person["fine-tuned U-Net"]).sort_values()
    s = gain.index[len(gain) // 2]
    file = (r["new model"][s] - person["new model"][s]).abs().idxmin()
    g = recs[recs.subject == s]
    rest, after = (load_rec(g[g.file == f].iloc[0].to_dict()) for f in (g[g.state == "B"].file.iloc[0], file))
    clip = (rest["x"][:10 * FS], rest["y"][:10 * FS])
    unet = finetune_clips(load_models("unet")[0], [clip], 0)
    draws = {"lookup": lookup.lookup([clip], after["x"]), "fine-tuned U-Net": stitch_predict(unet, after["x"], LEN, DEV),
             "new model": read_clip(0, [clip], None)(after["x"])}

    fig, axes = plt.subplots(4, 1, figsize=(11, 8.8), facecolor=SURFACE, height_ratios=[1.3, 1, 1, 1])
    lag, hr = np.arange(-ms(100), ms(400)), g.set_index("file").hr
    for d, style, label in ((rest, dict(color=INK2, ls="--", lw=1.5), f"at rest ({hr[g[g.state == 'B'].file.iloc[0]]:.0f} beats a minute)"), (after, dict(color=INK, lw=2), f"after exercise ({hr[file]:.0f} beats a minute)")):
        beats = [d["x"][k + lag] for k in d["r"] if k + lag[0] >= 0 and k + lag[-1] < len(d["x"])]
        axes[0].plot(lag * 1000 / FS, np.mean(beats, 0), label=label, **style)
    axes[0].axvline(0, color=MUTED, lw=1)
    axes[0].set_title(f"Subject {s}: average chest vibration after each heartbeat (0 = R-peak of the ECG)", fontsize=9, loc="left", color=INK)
    axes[0].set_xlabel("milliseconds", color=INK2, fontsize=8)
    t, a = np.arange(5 * FS) / FS, len(after["y"]) // 3
    for ax, (name, color) in zip(axes[1:], (("lookup", AQUA), ("fine-tuned U-Net", ORANGE), ("new model", BLUE))):
        ax.plot(t, after["y"][a:a + len(t)], color=INK, lw=1, alpha=0.55, label="real ECG")
        ax.plot(t, draws[name][a:a + len(t)], color=color, lw=1.6, label=name)
        ax.set_title(f"{name[0].upper()}{name[1:]}, calibrated on 10 s at rest: r = {person.loc[s, name]:.2f} over this person's recordings after exercise", fontsize=9, loc="left", color=INK)
    axes[-1].set_xlabel("seconds", color=INK2, fontsize=8)
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, labelcolor=INK2, ncol=2)
        ax.set_facecolor(SURFACE)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "example.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    parts = {"train": run_train, "test": run_test, "control": run_control, "wrong_clip": run_wrong_clip, "no_states": run_no_states, "summary": summarize, "figure": figure}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(parts), choices=list(parts))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check()
    for p in args.part:
        parts[p]()
        print(f"{p} done", flush=True)


if __name__ == "__main__":
    main()
