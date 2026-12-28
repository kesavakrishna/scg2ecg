# scg2ecg

Rebuilding a 2021/2023 SCG-to-ECG model in PyTorch and asking one question honestly: can a model draw a
usable ECG from chest vibrations (seismocardiogram, SCG) for a person it has never seen, and does a GAN beat
a plain supervised model at it?

Data: the [CEBS database](https://physionet.org/content/cebsdb/1.0.0/) on PhysioNet (20 people; ECG leads
I and II, respiration and SCG at 5 kHz; ODC-By 1.0).
External test data: [SensSmartTech](https://physionet.org/content/senssmarttech/1.0.0/) on PhysioNet
(Lazović et al.; 32 people; ECG, a chest accelerometer and heart sound; CC BY 4.0).
Heart-failure data: [SCG-RHC](https://physionet.org/content/scg-rhc-wearable-database/1.0.0/) on PhysioNet
(Chan et al., 2023; 73 patients; lead I ECG, and a chest patch with a 3-axis accelerometer; ODC-By 1.0).
Fourth dataset: [FOSTER](https://osf.io/3u6yb/) on OSF (Parlato et al., 2025; 40 healthy people, sitting; ECG lead II, a
chest accelerometer and heart sound; CC BY 4.0).
Heart-valve patients: [Yang et al., 2021](https://zenodo.org/records/5279448) on Zenodo (100 patients; ECG lead I and a wireless
vibration sensor on the breastbone; CC BY 4.0).
Eight days in a row: [Vib2ECG](https://doi.org/10.21227/d0ex-qf92) (Lu et al., 2026, [paper](https://arxiv.org/abs/2603.15539); 17 healthy
men lying down for an hour, one of them on eight days; ECG and a vibration sensor at each of the six chest-lead spots; CC BY 4.0).

## Setup

```
python -m venv --system-site-packages .venv      # reuses a system torch with CUDA, if present
.venv\Scripts\pip install -r requirements.txt
curl -L -o data/cebsdb-1.0.0.zip https://physionet.org/content/cebsdb/get-zip/1.0.0/
# unzip so that the records sit in data/files/ (b001.dat, b001.hea, b001.atr, ...)
# for the external test only (CC BY 4.0, 265 MB):
curl -L -o data/external/senssmarttech/senssmarttech.zip https://physionet.org/content/senssmarttech/get-zip/1.0.0/
# unzip and rename the extracted folder to data/external/senssmarttech/sst
# for the heart-failure patients only (3.9 GB): put the processed_data folder of
# https://physionet.org/files/scg-rhc-wearable-database/1.0.0/ in data/external/scg_rhc/
# for the test on the fourth dataset only (2.4 GB, stays zipped):
curl -L --create-dirs -o data/external/foster/raw/FOSTER_dataset_CSV.zip https://osf.io/download/yz5ch/
# for the heart-valve patients only (415 MB, stays zipped):
curl -L --create-dirs --output-dir data/external/valve/raw --remote-name-all "https://zenodo.org/records/5279448/files/{MAT_Files.zip,JSON_Files.zip,Summary_Pub_Deidentified.xlsx}"
# for the eight days only: the script downloads the files itself, from the link in the paper (13 GB, of which it keeps 1.3 GB)
.venv\Scripts\python -m scripts.next_day --part prep
# for the original test on the real rest recordings only: a001 to a020 (.hea, .atr, .dat; 190 MB for the 16 people used) of
# https://archive.physionet.org/pn6/cebsdb-tmp/ in data/external/cebs_rest/
```

## Reproduce

Run from the repo root, in this order (later steps load earlier steps' models). Times are approximate on a
laptop RTX 4060 (8 GB) and 16 CPU cores, about 46 hours in total, 12 of them for the GANs.

| step | command | writes | time |
|---|---|---|---|
| data check | `.venv\Scripts\python -m scripts.data_check` | results/data_check | minutes |
| baselines | `.venv\Scripts\python -m scripts.baselines` | results/baselines | ~15 min |
| original model, ported | `.venv\Scripts\python -m scripts.replicate_original` | results/replication | ~2 h |
| the same on the real rest recordings | `.venv\Scripts\python -m scripts.replicate_original --real-rest` | results/replication/real_rest.* | ~30 min |
| ridge, U-Net | `.venv\Scripts\python -m scripts.simple_models` | results/simple_models | ~1.5 h |
| GANs | `.venv\Scripts\python -m scripts.gans` | results/gans | ~12 h |
| calibration | `.venv\Scripts\python -m scripts.calibration` (then `--part transfer`) | results/calibration | ~1.5 h |
| clinical scoring | `.venv\Scripts\python -m scripts.clinical` | results/clinical | ~1.5 h (CPU) |
| holdout, once | `.venv\Scripts\python -m scripts.holdout` | results/holdout | ~3 h |
| heartbeat check | `.venv\Scripts\python -m scripts.gate` | results/gate | ~20 min |
| external test | `.venv\Scripts\python -m scripts.external` | results/external | ~30 min |
| cheaper calibration | `.venv\Scripts\python -m scripts.cheap_calibration` | results/cheap_calibration | ~1 h |
| calibration without a network | `.venv\Scripts\python -m scripts.lookup` | results/lookup | ~15 min (mostly CPU) |
| a model that reads the clip | `.venv\Scripts\python -m scripts.in_context` | results/in_context | ~3 h |
| the same, trained on 87 people | `.venv\Scripts\python -m scripts.more_people` | results/more_people | ~2 h |
| 90 heart-valve patients | `.venv\Scripts\python -m scripts.valve` | results/valve | ~40 min |
| a heart-sound microphone as a second input | `.venv\Scripts\python -m scripts.heart_sound` | results/heart_sound | ~2 h |
| does a calibration last until the next day? | `.venv\Scripts\python -m scripts.next_day` | results/next_day | ~1.2 h, plus the download |
| does breathing matter? | `.venv\Scripts\python -m scripts.breathing` | results/breathing | ~15 min |
| which part of the vibration drives each beat? | `.venv\Scripts\python -m scripts.what_drives` | results/what_drives | ~40 min |
| does the drawing show something new, or copy the clip? | `.venv\Scripts\python -m scripts.new_or_copied` | results/new_or_copied | not timed |
| the model that reads the clip, trained on 243 people | `.venv\Scripts\python -m scripts.even_more_people` | results/even_more_people | ~1.1 h |
| can the model tell when it is wrong? | `.venv\Scripts\python -m scripts.knows_when_wrong` | results/knows_when_wrong | ~20 min |
| a flow-matching model in place of the GAN | `.venv\Scripts\python -m scripts.flow` | results/flow | ~1.5 h |
| a network written by Claude | `.venv\Scripts\python -m scripts.weight_space --part train test shape summary figure` | results/weight_space | ~25 min |
| calibrating a part of the model | `.venv\Scripts\python -m scripts.calibration_parts` | results/calibration_parts | ~1.6 h |
| leave one out | `.venv\Scripts\python -m scripts.loso` | results/loso | ~1.5 h |
| check for irregular rhythms | `.venv\Scripts\python -m scripts.gate2` | results/gate2 | ~2 min |
| timing guess from SCG | `.venv\Scripts\python -m scripts.delay_features` | results/delay_features | < 1 min |
| per-beat confidence | `.venv\Scripts\python -m scripts.confidence` | results/confidence | not timed |
| heart-rate calibration | `.venv\Scripts\python -m scripts.heart_rate` | results/heart_rate | not timed |
| pooled training | `.venv\Scripts\python -m scripts.pooled` | results/pooled | ~1 h |
| heart-failure patients | `.venv\Scripts\python -m scripts.rhc --part prep transfer revisit axes summary` | results/rhc | ~4 h |
| fixed beat at perfect timing | `.venv\Scripts\python -m scripts.ceiling` | results/ceiling | ~1 min (CPU) |
| model's inner distance | `.venv\Scripts\python -m scripts.feature_distance` | results/feature_distance | ~5 min (CPU) |
| summary figure | `.venv\Scripts\python -m scripts.figures` | results/figures | ~1 min |

Long steps are resumable: re-running one skips the work already saved.

Set `SCG_DEVICE=cpu` to keep a step off a GPU that other programs are using.

## Results in brief

Mean Pearson r over the 16 development people. The first two rows use the original protocol (same
person, same 5 min recording); the others score each person's 'late' data.

| method | r |
|---|---|
| the original model and protocol (same person, same 5 min recording) | 0.83 |
| average-heartbeat baseline on that protocol | 0.94 |
| average-heartbeat baseline, unseen people | 0.37 |
| 1D U-Net, unseen people | 0.62 |
| paired GANs (pix2pix, CycleGAN, 2-generator / 6-discriminator cGAN) | 0.59-0.62 |
| CycleGAN, unpaired | 0.12 |
| flow matching, average of 8 drawings | 0.55-0.56 |
| U-Net fine-tuned on 10 s of the new person's data | 0.96 |
| no network: look up the most similar moments of the same 10 s | 0.95 |
| U-Net, same people it was trained on | 0.99 |

Holdout (4 people, scored once): the U-Net fine-tuned on 10 s reaches 0.94, the best method for every
holdout person. Without calibration, the average-heartbeat baseline (0.69) beat the U-Net (0.60) on these
four people, reversing the development result. See `docs/09_holdout.md`.

Follow-ups, after the holdout:
- **Does calibration need the network?** Not at rest. Averaging the ECG at the most similar moments of the person's clip,
  with nothing trained, does as well on CEBS (0.937 against 0.934 with 3 s) and on a new sensor (0.875 against 0.863).
  After exercise (0.52 against 0.65) and on heart-failure patients (0.55 against 0.61) the network wins
  (`docs/18_lookup.md`).
- **Can a network read the clip instead of being fine-tuned on it?** Mostly yes. Trained once, with simulated faster hearts among its
  examples ("in-context learning"), it is as good as fine-tuning at rest (0.874 against 0.873 on a new sensor) and better after
  exercise when the clip is from rest (0.61 against 0.52). Neither the reading nor the simulated hearts give that gain alone. On
  heart-failure patients it falls short (0.58 against 0.61) (`docs/20_in_context.md`).
- **Does that model get better with more people?** Yes, most of all after exercise. Trained on 87 people instead of 16 (other sensors,
  real exercise, heart-failure patients) and tested on people left out, it scores 0.72 after exercise with one clip at rest, against
  0.52 for fine-tuning (0.64 if nobody with that sensor was in its training). At rest, on the patients (0.62 against 0.61) and on a
  dataset never used before (FOSTER, 0.904 against 0.895) it is as good as fine-tuning (`docs/21_more_people.md`).
- **Does it hold for heart-valve patients and irregular heartbeats?** Yes. On 90 patients of a dataset never used before, that model
  scores 0.82 (fine-tuning 0.80), and 0.81 on single irregular beats (0.78). It recognises every irregular rhythm, but raises a false alarm
  for 14% of the regular ones. QRS, PR and QT are read more reliably off the 10 s of real ECG that it needs anyway
  (`docs/23_valve_patients.md`).
- **Does a heart-sound microphone beside the vibration sensor help?** Yes, above all after exercise: 0.80 instead of 0.73 with a clip from
  rest, and 0.83 instead of 0.78 with a second clip after exercise, the best scores there so far. It rescues the few people for whom the
  vibration alone fails. At rest it adds little to a 10 s clip (0.91 instead of 0.90), and it does not replace the clip (0.73 without
  one) (`docs/24_heart_sound.md`).
- **Does a calibration still work the next day?** Nearly, for the one person who was recorded on eight days in a row, with the sensors taken off
  in between. The model that reads the clip scores 0.92 with a clip of the day before and 0.93 with one of the first day, instead of 0.94
  with one of the same day. The fine-tuned U-Net gets 0.90 in both cases instead of 0.94. The loss does not grow during the week
  (`docs/25_next_day.md`).
- **Does breathing matter?** A little. The vibration changes with every breath, so the calibration clip should cover a whole one: with clip beats from the
  other half of the breath only, r falls from 0.920 to 0.898. Knowing the breath would add only about 0.004 (`docs/26_breathing.md`).
- **Which part of the vibration drives each drawn beat?** Above all the first 80 ms after the R-peak. The first 200 ms alone give the model that reads the
  clip 0.94 instead of 0.96. The drawn P wave is mostly taken from the clip, not measured (`docs/27_what_drives.md`).
- **Does the drawing show something new, or copy the clip?** Both. After exercise the T wave comes 32 ms earlier, and the model that reads the clip draws exactly
  that, a little better than the heart rate alone allows (typical error 11 ms against 14), but only with a sensor it knows. A kind of heartbeat that the clip does not
  contain is noticed (AUC 0.78 to 0.85), but its shape is drawn wrongly (r 0.20, 7 patients) (`docs/28_new_or_copied.md`).
- **Do even more people help?** No. Trained on 243 people instead of 87, the model that reads the clip scores the same (after exercise 0.70 instead of 0.72). Without a clip
  243 people are still far too few (0.10 to 0.67) (`docs/29_even_more_people.md`).
- **Can the model tell when its drawing is wrong?** Mostly yes, also on a dataset left out: it tells bad stretches from good ones with an AUC of 0.91, and a band learned from
  other people holds 90% of the real ECG. But at the heartbeat's spike the same band holds only 54 to 67% (`docs/30_knows_when_wrong.md`).
- **Does the original result hold on the real rest recordings?** Yes. The original model scores 0.85 on them, against 0.83 on the
  after-music copies that CEBS gives out as rest (15 people). The average heartbeat still beats it for all of them, with 0.94 (`docs/01_original.md`).
- **Does a newer generator than the GAN help?** No. A flow-matching model, which draws 8 possible ECGs for the same vibration, scores 0.56
  without calibration against 0.62 for the U-Net and the best GAN, and ties the U-Net after 30 s of calibration (0.977 against 0.973).
  Its drawings are too sure of themselves and warn of bad beats less well than three U-Nets do (`docs/22_flow.md`).
- **Can Claude write the network by hand?** A separate Claude agent chose all 3,169 numbers of a small network by reasoning, with no
  training, from 5 people's recordings. On 11 other people it scores 0.56, against 0.58 for the same network trained
  normally on the same 5 people and 0.57 for the 1.9-million-number U-Net (`docs/19_weight_space.md`).
- **External test** on SensSmartTech (32 new people, a different sensor and lab): CEBS models score r ≈ 0.2
  without calibration and 0.86 after fine-tuning on 10 s from another recording; about 0.5 after exercise
  (`docs/11_external.md`).
- **Cheaper calibration:** 3 s of ECG gives 0.94; beat times alone give 0.84. Updating only the normalisation
  layers (2,944 of 1.9 million parameters) gives 0.958 with 10 s, against 0.965 for updating everything
  (`docs/12_cheap_calibration.md`).
- **Heartbeat check:** SCG periodicity passes 92% of real windows and about 0% of noise (`docs/10_gate.md`).
- **Leave one out:** trained on 15 people, the U-Net beats the baseline for 14 of 16 (`docs/13_loso.md`).
- **Heart rate:** a second 10 s calibration clip right after exercise lifts after-exercise r from 0.52 to
  0.65. A time-warped rest clip does not help (`docs/14_heart_rate.md`).
- **Heart-failure patients** (SCG-RHC, 39 patients): r 0.05 without calibration, 0.61 after 10 s and 0.66 after
  30 s. A fixed beat at perfect timing reaches only 0.73 on them, against 0.97 on CEBS. Training on the patients
  themselves, with one or three axes, does not replace calibration. Two recorders' clocks drift apart in this dataset
  and had to be re-aligned first (`docs/15_patients.md`).
- **Irregular rhythms:** a beat-shape check keeps 97% of irregular windows but lets some noise through,
  so the check needs two levels (`docs/16_gate_irregular.md`).
- **ECG-free aids:** timing guessed from SCG features, seed-disagreement confidence, and the model's inner
  distance from its training people are all weak (`docs/17_delay_and_confidence.md`).

Notes per phase in `docs/`: what the original did (01), GANs (04), calibration (05), holdout plan (06),
clinical scoring (07), a write-up draft (08), holdout results (09), and follow-ups (10-30).

## Evaluation rules

- **Split by person.** 4 people (3, 9, 16, 17) are a locked holdout, drawn from a fixed seed
  (`splits.json`), scored once at the end. The other 16 form 4 folds: test on 4, tune / early-stop on 2,
  train on 10.
- **Same-person setting** for comparison: train on the first 70% of each person's music record, test on
  the rest plus the after-music record (10 s gap). Both settings score the same test data.
- **Every model is compared with an average-heartbeat baseline:** the training people's average ECG beat
  pasted at beats detected in the SCG. It needs no learning beyond two averages.
- Scores: Pearson r, RMSE, PRD, plus R-peaks found by neurokit2 in the output, compared with the
  database's lead I beat annotations (sensitivity, PPV, timing error, R-R error).
- In the generated tables, `beat_r` of the average-heartbeat rows covers only people for whom it missed no beat, so
  it flatters that baseline. r is not affected.

## A data note

In CEBS 1.0.0 the rest record of subjects 2-20 is a byte-identical copy of the after-music record
(`b002.dat == p002.dat`, ...). Only subject 1 has a distinct rest record. The annotation files were not
copied: `b002.atr`-`b020.atr` still mark the beats of the genuine (now missing) rest recordings, so they
do not line up with the `bNNN.dat` signals. This code uses each signal once, with its matching
annotations (`scg2ecg/data.py: usable_records`).
PhysioNet prepared the correct rest files in 2015 but never released them. Only the original test was repeated on them (`docs/01_original.md`).

## Layout

```
scg2ecg/   data loading, splits, metrics, baselines, models, windowing
docs/      notes on each phase
scripts/   one script per step; each writes results/<step>/summary.md
results/   generated tables and figures
```
