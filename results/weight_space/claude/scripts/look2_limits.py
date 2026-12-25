"""How good can 'draw a fixed ECG beat at every heartbeat' be, and how much does a timing error cost?
Uses the marked R-peaks only (no network, no vibration): gives upper limits to aim for."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 125
d = np.load("practice.npz")
PRE, POST = 48, 72
r_of = lambda a, b: np.corrcoef(a, b)[0, 1]


def avg(sig, r, pre=PRE, post=POST):
    k = r[(r > pre) & (r < len(sig) - post)]
    return np.stack([sig[i - pre:i + post] for i in k]).mean(0)


def draw(n, times, shape, pre=PRE):
    y = np.zeros(n + 400)
    for t in times:
        y[t - pre + 200:t - pre + 200 + len(shape)] += shape
    return y[200:200 + n]


beats = {p: avg(d[f"{p}_ecg"], d[f"{p}_r"]) for p in "ABCDE"}
base = {p: b - np.median(b[-20:]) for p, b in beats.items()}
rng = np.random.default_rng(0)
print("r of ECG with itself shifted by 0..5 samples (8 ms each)")
for p in "ABCDE":
    e = d[f"{p}_ecg"]
    print(p, " ".join(f"{r_of(e[:len(e)-k], e[k:]):.2f}" for k in range(6)))
print("\nown = person's own average beat at true R; others = average of the other four people's beats at true R;")
print("late/early k = same but every beat k samples off; jit s = random timing error with SD s ms")
for p in "ABCDE":
    e, r = d[f"{p}_ecg"], d[f"{p}_r"]
    r = r[(r > 100) & (r < len(e) - 100)]
    oth = np.mean([base[q] for q in "ABCDE" if q != p], 0)
    out = [f"own {r_of(draw(len(e), r, base[p]), e):.2f}", f"others {r_of(draw(len(e), r, oth), e):.2f}"]
    out += [f"off {k:+d}: {r_of(draw(len(e), r + k, oth), e):.2f}" for k in (-3, -2, -1, 1, 2, 3)]
    out += [f"jit {s}: {r_of(draw(len(e), r + np.round(rng.normal(0, s / 8, len(r))).astype(int), oth), e):.2f}" for s in (8, 16, 24)]
    print(p, " ".join(out))
print("\nshare of the energy of the average beat (baseline removed) in QRS (-48..+48 ms), T (+120..+400 ms), P (-240..-56 ms)")
for p in "ABCDE":
    b = base[p] ** 2
    print(p, f"QRS {b[PRE-6:PRE+7].sum()/b.sum():.2f} T {b[PRE+15:PRE+51].sum()/b.sum():.2f} P {b[PRE-30:PRE-7].sum()/b.sum():.2f}")

# zoomed averages of the vibration, all people on one axis
fig, ax = plt.subplots(2, 1, figsize=(20, 14))
t = np.arange(-PRE, POST) * 8
for p in "ABCDE":
    ax[0].plot(t, avg(d[f"{p}_scg"], d[f"{p}_r"]), ".-", label=p)
    ax[1].plot(t, base[p], ".-", label=p)
for a in ax:
    a.grid(); a.legend(); a.set_xticks(range(-380, 580, 20)); a.tick_params(axis="x", rotation=90); a.set_xlim(-380, 570)
plt.tight_layout(); plt.savefig("look2_overlay.png", dpi=60)
np.set_printoptions(linewidth=200, precision=2, suppress=True)
print("\naverage SCG around R, sample by sample from -6 to +26 (8 ms steps)")
print("ms   ", " ".join(f"{k*8:5d}" for k in range(-6, 27)))
for p in "ABCDE":
    print(p, "   ", " ".join(f"{v:5.1f}" for v in avg(d[f'{p}_scg'], d[f'{p}_r'])[PRE-6:PRE+27]))
