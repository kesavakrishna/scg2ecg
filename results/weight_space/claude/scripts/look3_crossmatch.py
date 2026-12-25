"""Compare the people's AVERAGE vibration beats with each other (linear cross-correlation of averages, no network):
if person p's average S1 shape is slid along person q's average beat, how high does it peak, where (ms from q's R), and how high is
the next peak elsewhere? Also: beat-to-beat spread of the timing (each beat against the person's own average)."""
import numpy as np

FS = 125
d = np.load("practice.npz")
PRE, POST = 48, 100
P = "ABCDE"


def cut(sig, r, pre=PRE, post=POST):
    k = r[(r > pre) & (r < len(sig) - post)]
    return np.stack([sig[i - pre:i + post] for i in k])


avg = {p: cut(d[f"{p}_scg"], d[f"{p}_r"]).mean(0) for p in P}


def slide(tmpl, a, sig):
    """tmpl starts a samples after R; returns output m[l] = match with the pattern placed l samples late, l = -20..+60"""
    lags = np.arange(-20, 61)
    out = []
    for l in lags:
        i0 = PRE + a + l
        seg = np.array([sig[i] if 0 <= i < len(sig) else 0 for i in range(i0, i0 + len(tmpl))])
        out.append(seg @ tmpl)
    return lags, np.array(out)


for name, a, n in (("S1 only: -48..+208 ms", -6, 33), ("first swing: -24..+72 ms", -3, 13), ("S1..S2: -48..+464 ms", -6, 65)):
    print(f"\n== template window {name}.  rows: template from, columns: applied to.  value: peak height / own norm, lag ms | next peak >40 ms away, lag")
    for p in P:
        t = avg[p][PRE + a:PRE + a + n]; t = t / np.linalg.norm(t)
        row = []
        for q in P:
            lags, m = slide(t, a, avg[q])
            own = np.linalg.norm(avg[q][PRE + a:PRE + a + n])
            k = np.argmax(m); far = np.abs(lags - lags[k]) > 5
            loc = np.r_[False, (m[1:-1] > m[:-2]) & (m[1:-1] > m[2:]), False] & far
            k2 = max(np.flatnonzero(loc), key=lambda i: m[i]) if loc.any() else k
            row.append(f"{m[k]/own:.2f} {lags[k]*8:+4d} | {m[k2]/own:.2f} {lags[k2]*8:+4d}")
        print(p, "   ".join(row))
    print("norms", " ".join(f"{q}:{np.linalg.norm(avg[q][PRE+a:PRE+a+n]):.1f}" for q in P))

print("\nbeat-to-beat timing: lag of best match of each beat (window -48..+208 ms) with own average, within +-40 ms")
for p in P:
    x, r = d[f"{p}_scg"], d[f"{p}_r"]
    r = r[(r > 60) & (r < len(x) - 60)]
    t = avg[p][PRE - 6:PRE + 27]
    c = np.stack([[x[k - 6 + l:k + 27 + l] @ t for l in range(-5, 6)] for k in r])
    lag = (c.argmax(1) - 5) * 8
    own = c.max(1) / (t @ t)
    print(p, f"lag mean {lag.mean():+.1f} SD {lag.std():.1f} ms, share |lag|<=8: {(np.abs(lag) <= 8).mean():.2f}, <=16: {(np.abs(lag) <= 16).mean():.2f}; "
          f"height/average 5,25,50,75,95%: " + " ".join(f"{v:.2f}" for v in np.percentile(own, [5, 25, 50, 75, 95])))
