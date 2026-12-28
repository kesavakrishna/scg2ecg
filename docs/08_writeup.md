# SCG to ECG, rebuilt (draft write-up)

*Draft for part 2 of the "revisiting my papers" series. Every number links to a generated file in this
repo. To edit before posting: the voice, the intro, and anything about the coauthors. Give them a heads-up
before it goes out.*

## The question

Can a model draw a usable ECG from chest vibrations (a seismocardiogram, SCG) for a person it has never
seen? And does a CycleGAN beat a plain supervised model at it?

In 2022 a paper reported SCG-to-ECG with an attentive CycleGAN: Pearson r of 0.89 / 0.91 / 0.88 on the
CEBS database. I coauthored a 2023 follow-up that built on that model. This is a rebuild in PyTorch, on
the same public data, with the evaluation done the way I would do it now.

## What the original number measured

Reading the original code (`docs/01_original.md`):

- **It was a same-person, same-recording score.** One model per person, trained on the first 75% of a
  5-minute recording and tested on the last 25%.
- **The "CycleGAN" trained as a supervised model.**
  - The supervised Huber loss carried all the learning.
  - The "cycle" loss compared the model's output with its own earlier output, so it was about zero.
  - The discriminator ended in an instance normalisation over its single output channel, which makes its
    loss the same whatever the input. It could not tell real from fake.
- **For 19 of 20 people, two of the three result columns came from the same data.** In CEBS 1.0.0 the
  rest recordings of subjects 2-20 are byte-identical copies of the after-music recordings, so
  "basal" and "post-music" were two runs on one dataset. PhysioNet prepared a corrected version in 2015
  but never released it, so this is still what you download today. On the real rest recordings the original model scores
  about the same (0.85 against 0.83), and still loses to the average heartbeat (0.94).
- **A faithful PyTorch port reproduces the saved numbers** (subject 1: 0.88 against 0.877 saved). Deleting
  the GAN parts entirely changes nothing (0.84 against 0.83 over 16 people).
- **Pasting the person's average heartbeat at beats found in the SCG scores higher**, 0.94, beating the
  model for 15 of 16 people. Within one short recording, the ECG is close to one repeated beat.

## Evaluating on people the model has not seen

- 4 people are locked away as a holdout. The other 16 are split into 4 folds.
- In each fold the model trains on 10 people, early-stops on 2 and is tested on 4.
- Every number below is on the last 30% of each person's music recording plus their after-music
  recording, with a 10 s gap.
- Every model is compared, person by person, with the average-heartbeat baseline.

| model (unseen people) | mean r | median r | worst person |
|---|---|---|---|
| average-heartbeat baseline | 0.37 | 0.42 | 0.01 |
| ridge regression (a linear filter) | -0.01 | 0.00 | -0.60 |
| 1D U-Net, supervised | **0.62** | 0.71 | 0.03 |
| same U-Net, tested on the same people it trained on | 0.99 | 0.99 | 0.98 |

The U-Net beats the baseline for 14 of 16 development people, though not on the holdout (below). The
step from "same person" (0.99) to "new person" (0.62) is the real story. The spread is wide: 0.90 for some people, near zero for others.

## Does a GAN help?

Five GAN set-ups, all on the same U-Net generator, data, folds and seeds (`docs/04_gans.md`):

| model | mean r | better than U-Net for |
|---|---|---|
| pix2pix (adversarial weight 0.1) | 0.62 | 7 / 16 |
| pix2pix (adversarial weight 1) | 0.59 | 4 / 16 |
| CycleGAN, paired | 0.61 | 4 / 16 |
| cGAN with 2 generators and 6 discriminators | 0.61 | 6 / 16 |
| CycleGAN, unpaired | 0.12 | 1 / 16 |

**No.** With paired data, the GANs tie the supervised model at best. Without paired data, the CycleGAN
falls below even the average-heartbeat baseline.

The reason shows when the discriminator is trained against the finished U-Net. On the people it trains
on, it can barely tell the U-Net's output from real ECG (50-58% accuracy), because the generator is
already close to perfect there. The errors are on new people, whom the discriminator never sees. An
adversarial loss sharpens what the model does on its training data. It does not fix generalisation.

A newer kind of generator does not fix it either (`docs/22_flow.md`). A flow-matching model, which draws several possible ECGs for the
same vibration, gets 0.56 without calibration and ties the U-Net after 30 s of it.

## Where the error comes from: timing

If each output is moved by the single best time shift, U-Net r goes from 0.62 to 0.75. Most people are
within 10 ms, and the near-zero scores come from a few large shifts:

- subject 6: 38 ms early, r 0.03 → 0.84 after the shift;
- subject 7: 18 ms late, 0.46 → 0.91.

The delay between the heart's electrical R-wave and the main chest vibration is personal (22-122 ms
across people in CEBS). A narrow QRS shifted by its own width correlates at about zero, even if its shape
is perfect.

The unpaired CycleGAN is consistently 47 ms late. Nothing in unpaired training says when the output
beat should happen.

## Ten seconds of calibration

If each new person contributes a short paired recording, the 10-60 s at the start of their session
(`docs/05_calibration.md`):

| method | 10 s | 30 s | 60 s |
|---|---|---|---|
| shift the U-Net output by the delay measured on the clip | 0.73 | 0.72 | 0.72 |
| the person's own average beat from the clip | 0.82 | 0.91 | 0.91 |
| **fine-tune the U-Net on the clip** | **0.96** | **0.97** | **0.98** |

- **Fine-tuning on 10 s lifts every one of the 16 people.** Subject 6 goes from 0.03 to 0.98, and the
  lowest score is now 0.90 (subject 2).
- **At rest, the network isn't what makes this work** (`docs/18_lookup.md`). For each moment of new vibration, find the
  most similar moments in the clip and average the ECG recorded there: no network, no training. That scores 0.94 with
  3 s and 0.95 with 10 s here, and 0.88 against the network's 0.86 on a new sensor.
- **The network earns its place when the heart changes.** After exercise it leads the lookup by 0.13 with the better
  calibration (0.65 against 0.52), and on heart-failure patients by 0.06 (0.61 against 0.55).
- **A network can also learn to read the clip, with no retraining for each person** (`docs/20_in_context.md`). Trained once, with
  simulated faster hearts among its examples, it ties fine-tuning at rest. After exercise it is better when the clip is from
  rest (0.61 against 0.52), but on heart-failure patients it falls short (0.58 against 0.61).
- **With more people it becomes the best method after exercise** (`docs/21_more_people.md`). Trained on 87 people instead of 16, real
  exercise and heart-failure patients among them, it reaches 0.72 there with one clip at rest. The fine-tuned network gets 0.52 with
  that clip, and 0.64 with a second one after exercise. At rest, on the patients and on a fourth dataset the two are level.
- **It holds for 90 heart-valve patients, 35 of them with an irregular heartbeat** (`docs/23_valve_patients.md`): r 0.82, and 0.81 on
  single irregular beats. Every irregular rhythm is recognised, but 14% of the regular ones raise a false alarm. For QRS, PR and QT the
  10 s of real ECG are the better source.
- **A heart-sound microphone as a second sensor helps after exercise** (`docs/24_heart_sound.md`): 0.80 instead of 0.73 with one clip at
  rest, 0.83 instead of 0.78 with two. It rescues the people for whom the vibration alone fails. At rest it adds little to the clip.
- **It also holds across recordings:** calibrating on the separate after-music recording works as well.
- **It nearly survives a new day and a re-attached sensor, in the one person tested** (`docs/25_next_day.md`): over eight days, 0.92 to 0.93
  with a clip from another day against 0.94 with one of the same day. Whether that holds for most people is open.
- **The drawing is more than a copy of the clip, but not for a new kind of heartbeat** (`docs/28_new_or_copied.md`). It moves the T wave after exercise by the right
  amount (32 ms), with a sensor it knows. A beat shape that the clip does not contain is noticed, but drawn wrongly (r 0.20).
- **More people do not help further** (`docs/29_even_more_people.md`): 243 instead of 87 changes nothing with a clip, and does not replace the clip.
- **It can mostly tell when it is wrong** (`docs/30_knows_when_wrong.md`): bad stretches are recognised with an AUC of 0.91, and an error band learned from other people
  holds 90% of the real ECG. At the heartbeat's spike it holds only 54 to 67%, so it is no error limit for a measurement there.
- **What it means in practice:** record an ECG once, then monitor with the SCG sensor alone. It does not
  mean no ECG at all.

## Would a clinician accept it?

From `docs/07_clinical.md`:

- **Intervals.** Without calibration, every model's QRS, PR and QT errors are 34-52 ms per beat; the QRS
  error is half a QRS. After 30 s of calibration they are 8-15 ms.
- **Irregular beats.** The person's own average beat pastes the same shape everywhere, so it fails at the
  beats that differ: per-beat r 0.73. The fine-tuned U-Net follows the actual vibration and keeps their
  shape: 0.97. So does the lookup (0.965), at rest. On heart-failure patients the network does it better (0.57 against
  0.44 with 10 s).
- **Noise.** Every model draws a full-size, convincing ECG from white noise or scrambled SCG. A detached
  sensor would produce a believable fake ECG. Any real use needs a check that there is a heartbeat in the
  SCG before showing the output.

## The holdout

The four holdout people were scored once, by a plan committed beforehand (`docs/06_holdout_plan.md`,
results in `docs/09_holdout.md`).

| method | development (16) | holdout (4) |
|---|---|---|
| average-heartbeat baseline | 0.37 | **0.69** |
| U-Net | 0.62 | 0.60 |
| best GAN (paired CycleGAN) | 0.61 | 0.69 |
| U-Net fine-tuned on 10 s | 0.96 | **0.94** |

- **The calibration result held.** Fine-tuning on 10 s was the best method for all four holdout people
  (0.89-0.98).
- **The unseen-person ranking did not.** On these four people the plain average-beat baseline beat the
  U-Net, for all four. Its SCG beat detector happened to work well on them (8 ms timing error, against
  24 ms in development). In development, the same baseline ranged from 0.01 to 0.68 across people.
- **The GANs did not reliably win either.** The paired CycleGAN came out ahead of the U-Net on the holdout
  (4 of 4) after tying it in development (4 of 16). One seed of the six-discriminator cGAN failed to draw
  QRS complexes at all at its pre-set epoch count.

Small test sets swing. The pre-registered plan is what makes this result reportable rather than
something to quietly re-run.

## After the holdout: four follow-ups

These came after the holdout, so they are development or external evidence, not holdout results.

- **A new sensor, a new lab, 32 new people** (`docs/11_external.md`, SensSmartTech on PhysioNet).
  - Without calibration, every CEBS-trained model scores r ≈ 0.1-0.2. A different accelerometer and chest
    position are enough to break them.
  - Fine-tuning on 10 s from a different recording of the same person reaches 0.86, or 0.90 with 26 s,
    better than no calibration for every person.
  - After exercise, at higher heart rates, it falls to about 0.5: a calibration at rest does not cover a
    faster heart.
- **How little calibration?** (`docs/12_cheap_calibration.md`)
  - 3 s of ECG, about three beats, already gives 0.94 on CEBS.
  - Beat times alone, without the ECG's shape, give 0.84, and only if the times are accurate to a few ms.
  - So both parts count: the timing closes about 60% of the gap, the person's own beat shape the rest.
- **A heartbeat check** (`docs/10_gate.md`).
  - The periodicity of the SCG's energy envelope passes 92% of real 8 s windows and essentially none of the
    noise or scrambled SCG. That stops the models from drawing an ECG out of nothing.
  - It is weakest on the person with the most irregular rhythm.
- **Was the holdout reversal about training-set size?** No (`docs/13_loso.md`). Trained on 15 people, the
  U-Net still beats the baseline for 14 of 16 development people (0.65 against 0.41). The four holdout
  people just suited the baseline.

![One unseen person, four steps](../results/figures/journey.png)

*Subject 6, whom no model saw in training (`scripts/figures.py`). From top:
- the SCG input;
- the U-Net without calibration;
- the same output shifted by a lag measured on 10 s of the person's ECG;
- the U-Net fine-tuned on 3 s of their ECG;
- the same U-Net fed white noise, which still draws ECG-like beats and is stopped by the heartbeat check.

Grey is the real ECG.*

## A second round: heart rate, timing, irregular rhythms, confidence

- **Calibrating across heart rates** (`docs/14_heart_rate.md`).
  - Adding 10 s recorded right after exercise to the 10 s at rest lifts after-exercise r from 0.52 to 0.65
    (better for 28 of 31 people).
  - Where the heart rate is more than 1.5 times the calibration's, r goes from 0.31 to 0.68.
  - Time-warping the rest clip to fake a faster heart does nothing. The chest vibration itself changes
    with effort, not just its timing.
- **Guessing the timing offset from the SCG alone** (`docs/17_delay_and_confidence.md`). It doesn't work on
  the training sensor (13.4 ms error against 7.7 ms for no correction). It partly works on a new sensor
  (21 ms against 35 ms), mostly because the new sensor's average offset is consistent. A few seconds of ECG
  does far better (2-3 ms).
- **A heartbeat check that is fair to irregular hearts** (`docs/16_gate_irregular.md`).
  - Beat-shape consistency plus interval regularity keeps 97% of windows with an irregular beat, where
    periodicity keeps only 46%.
  - But it also passes a third of brown noise and half of coarsely scrambled SCG.
  - So the check should have two levels: show, show flagged, or withhold.
- **Per-beat confidence from seed disagreement** (`docs/17_delay_and_confidence.md`).
  - It is weak: Spearman 0.36 with beat quality.
  - It is blind to errors the seeds share. Subject 6 is confidently wrong: seed agreement 0.90, beat
    quality -0.05.
  - The model's inner features don't help either. Subject 6 looks no more unfamiliar than most (11th farthest
    of 16 from the training people).
- **Where calibration changes the model** (`docs/12_cheap_calibration.md`).
  - It changes every block of the U-Net by 1-4%. No single block is essential, and none is enough on its own.
  - Updating only the normalisation layers, one scale and one offset per channel, gives 0.958 after 10 s of ECG
    against 0.965 for updating everything. That is 2,944 numbers out of 1.9 million.
  - So the features look shared between people: a new person mostly needs them re-weighted, not relearned.
- **Heart-failure patients** (`docs/15_patients.md`, SCG-RHC on PhysioNet, 39 patients).
  - The first run looked hopeless. Part of the reason was that the ECG and SCG recorders' clocks drift apart by
    1.6 ms per minute. Correcting that lifted r from 0.57 to 0.66 on the same patients.
  - Without calibration r is 0.05. With 10 s it is 0.61, with 30 s 0.66 (median patient 0.73).
  - Their ECG varies more: even a fixed beat pasted at the true R-peaks reaches only 0.73, against 0.97 on CEBS.
  - Training on two datasets instead of one does not help on this third one.
  - Training on the patients themselves does not replace calibration either: r is still about zero on a new patient,
    with one axis or all three. After 10 s of calibration it is slightly ahead of training on CEBS (0.65 against 0.61).
  - The reason is timing first, shape second. Other people's average beat pasted at the true R-peaks scores 0.48
    here (0.85 on CEBS). Pasted 40 ms off, about the error of these uncalibrated models, it scores zero everywhere.
  - In the 3 patients with two usable visits, a calibration from the earlier visit was much worse.

## One more experiment: a network nobody trained

A paper from November 2026 let a language model choose the weights of small EEG and ECG networks by reasoning, instead of
training them. I tried the same here (`docs/19_weight_space.md`). A separate Claude agent, not told what this
project had found, got 5 people's recordings and wrote all 3,169 numbers of a small network, with a reason for each filter.

| on 11 people none of them had seen | mean r |
|---|---|
| written by Claude, no training | 0.56 |
| the same network, trained normally on the same 5 people | 0.58 |
| the U-Net above, 1.9 million numbers | 0.57 |

- **It ties normal training, and a network 600 times larger.** All three end up at about the same place. That fits everything above:
  without calibration the limit is mostly what a model can't know about a new person, not its size or how it was made.
- **It was too confident:** it expected 0.74. Leaving out each of its 5 people in turn it had scored 0.81, but it had made its
  design choices looking at all five. Part of the drop is that the 11 are harder people. The rest looks like overfitting, done by hand.

## What I would tell my 2022 self

- **Split by person, and say which question the number answers.** Same-person r of 0.9 and new-person r
  of 0.6 are different results.
- **Compare against the dumbest baseline that could work, and do it again for your own best result.** The person's
  average beat beat the published model. Later, a lookup with no network tied my calibrated one at rest.
- **Check that every loss term moves.** A discriminator whose loss cannot depend on its input is easy to
  miss if you only look at the final r.
- **Look at the data files.** Two of three result columns were the same recording.
- **Lock a holdout and write the plan down before you look.** Here it overturned a 14-of-16 result.
- **The interesting result is not the architecture.** It is that the person-specific part is small: a few
  seconds of their own ECG. It survives a new sensor and lab (0.86-0.90), but not a big change in heart rate.
  On CEBS, updating 0.15% of the model is nearly enough to hold it.
- **Test what the model does when there is nothing to see.** Every model here drew a convincing ECG from
  noise. A ten-line periodicity check stops that.

## Reproduce

Everything runs from the repo root (`README.md`). It takes about 46 hours on a laptop RTX 4060, 12 of
them for the GANs.
