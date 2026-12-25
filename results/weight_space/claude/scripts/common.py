"""Shared helpers: measured average beats (saved once to averages.npz), a made-up test signal, and leave-one-person-out scoring.

leave_one_out(build, why) writes, for each person in turn, weights built WITHOUT that person's recording, and scores them with
check_weights.py. It does not compare or choose anything: it only reports how a finished design does on a person it has not seen.
"""
import csv
import os
import subprocess
import sys

import numpy as np

FS, P = 125, "ABCDE"
FAST, SLOW = "BCE", "AD"      # the two families seen in look3_crossmatch.py
PRE, POST = 100, 150          # samples kept before / after R in the averages


def averages():
    if not os.path.exists("averages.npz"):
        d, out = np.load("practice.npz"), {}
        for p in P:
            r = d[f"{p}_r"]; r = r[(r > PRE) & (r < len(d[f"{p}_ecg"]) - POST)]
            for s in ("scg", "ecg"):
                out[f"{p}_{s}"] = np.stack([d[f"{p}_{s}"][k - PRE:k + POST] for k in r]).mean(0)
        np.savez("averages.npz", **out)
    z = np.load("averages.npz")
    return {p: z[f"{p}_scg"] for p in P}, {p: z[f"{p}_ecg"] for p in P}


SCG, ECG = averages()


def scg(p, a, n):
    """average vibration of person p, n samples starting a samples after R"""
    return SCG[p][PRE + a:PRE + a + n]


def ecg(p, a, n):
    """average ECG of person p with its resting level (380-480 ms after R) removed"""
    return ECG[p][PRE + a:PRE + a + n] - np.median(ECG[p][PRE + 48:PRE + 60])


unit = lambda v: v / np.linalg.norm(v)


def empty():
    return {"w1": np.zeros((8, 1, 33)), "b1": np.zeros(8), "w2": np.zeros((8, 8, 33)), "b2": np.zeros(8), "w3": np.zeros((1, 8, 97)), "b3": np.zeros(1)}


def write(w):
    np.savez("weights.npz", **{k: np.asarray(v, np.float32) for k, v in w.items()})


def check(why, show=True):
    out = subprocess.run([sys.executable, "check_weights.py", why], capture_output=True, text=True)
    if show:
        print(out.stdout, out.stderr[-500:], flush=True)
    row = list(csv.reader(open("runs.csv", encoding="utf-8")))[-1]
    return dict(zip(P, map(float, row[4:])))


def leave_one_out(build, why):
    res = {}
    for q in P:
        write(build([p for p in P if p != q]))
        r = check(f"{why} [built without {q}]", show=False)
        res[q] = r[q]
        print(f"built without {q}: " + " ".join(f"{'*' if p == q else ' '}{p} {r[p]:+.3f}" for p in P), flush=True)
    print(f"LEFT-OUT MEAN {np.mean(list(res.values())):.3f}   ({why})", flush=True)
    write(build(list(P)))


def made_up(p, n_beats=60, rr=106, noise=0.4, seed=0, speed=1.0, second=1.0):
    """made-up vibration: person p's average beat repeated at slightly irregular intervals plus smooth noise. Returns signal, R times.
    speed: play the beat this many times slower, R fixed; second: make the second heart sound this many times bigger"""
    beat = np.interp(np.arange(-40, 66) / speed, np.arange(-PRE, POST), SCG[p] * np.where(np.arange(-PRE, POST) >= 38, second, 1.0))
    rng = np.random.default_rng(seed)
    r = 200 + np.cumsum(rng.integers(rr - 6, rr + 7, n_beats))
    x = np.zeros(r[-1] + 300)
    for k in r:
        x[k - 40:k + 66] += beat
    return x + noise * np.convolve(rng.normal(size=len(x)), np.hanning(5) / np.linalg.norm(np.hanning(5)), "same"), r


CROSS = {"A": 5, "B": 2, "C": 3, "D": 5, "E": 3}      # zero crossing of the first big swing, samples after R (look4_quiet.py)


def report(tests, build, why):
    """tests: list of (people used to build, people to judge on). One scored run each; keeps the printed line and the layer
    outputs of the judged people (trace_<people used>.npz) for looking at afterwards."""
    import shutil
    res = {}
    for used, judged in tests:
        write(build(list(used)))
        out = subprocess.run([sys.executable, "check_weights.py", f"{why} [built from {''.join(used)}]"], capture_output=True, text=True)
        shutil.copy("last_run.npz", f"trace_{''.join(used)}.npz")
        for line in out.stdout.splitlines():
            if line[:1] in judged and line[1:4] == "   ":
                print(f"built from {''.join(used):5s} -> {line}", flush=True)
                res[line[0]] = float(line.split()[1])
        if out.returncode:
            print(out.stderr[-800:])
    print(f"mean over judged people {np.mean(list(res.values())):.3f}   ({why})", flush=True)
    write(build(list(P)))


LOPO = [([p for p in P if p != q], q) for q in P]     # leave one person out
FAMILY = [(FAST, SLOW), (SLOW, FAST)]                 # leave the whole family out: imitates a person of an unknown type
