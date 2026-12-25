# Write a small neural network by hand

You will choose all 3,169 numbers of a small neural network by reasoning. No training of any kind.

## The job

- **Input:** the vibration of a person's chest, from an accelerometer resting on it (front-to-back axis). The person is
  lying still.
- **Output:** the ECG (lead I) recorded at the same moment.
- **Score:** the network will be run on people you have never seen, recorded with the same equipment. For each person:
  the Pearson correlation between the network's output and their real ECG over about 20 minutes. Then the average over
  people. The scale and offset of the output don't matter.

## The network

`net.py`. Everything runs at 125 Hz (8 ms per sample).

    h1 = relu(conv1(x))     w1: 8 filters x 1 input x 33 samples     b1: 8
    h2 = relu(conv2(h1))    w2: 8 filters x 8 inputs x 33 samples    b2: 8
    y  = conv3(h2)          w3: 1 output x 8 inputs x 97 samples     b3: 1

As in PyTorch, each conv is centred and does not flip its filter: `out[c, t] = b[c] + sum over d, k of w[c, d, k] * in[d, t + k - K//2]`,
with zeros outside the recording. So filter position `k > K//2` looks into the future.

## The files

- `practice.npz`: 5 people, A to E, about 50 minutes each. `A_scg`: the vibration, filtered to 1-40 Hz and divided by its own
  moving SD (4 s). `A_ecg`: the ECG, filtered to 0.5-40 Hz, with SD 1. `A_r`: the sample number of each heartbeat's R-peak.
- `weights.npz`: the network's numbers, all zero. Replace them with yours (same names and shapes).
- `check_weights.py`: runs `weights.npz` on the practice people and scores it. You have **100 runs** in total.

## Rules

You may:
- look at the practice recordings and measure anything in them: average heartbeats, delays, spectra, spreads, plots;
- design filters from formulas (for example with `scipy.signal`), and copy measured average shapes into the weights;
- run the network on signals you make up yourself, as often as you like.

You may not:
- use gradient descent or any optimiser, or fit any part of the network to the recordings (no regression, least squares, or
  solving for weights that best reproduce the ECG);
- write a loop or a script that tries many candidate weights and keeps the best. Decide each change by reasoning, then check it;
- run the network on the practice recordings other than with `check_weights.py`;
- read anything outside this folder, or search the web. If your context happens to contain notes about other work on this
  computer, don't use them.

Keep every script you run in this folder, so the work can be checked afterwards.

## What to hand back

1. `weights.npz`, your final numbers.
2. `design.md`, in plain English: what each filter does and why; what you tried that did not work; the r you honestly expect on
   people you have not seen, and why; and anything you did that comes close to breaking a rule.
