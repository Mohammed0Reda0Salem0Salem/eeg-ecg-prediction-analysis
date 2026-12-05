# EEG and ECG Prediction Analysis

Time-window classification of EEG, ECG, and eye tracking during six cognitive-training tasks.

The recordings are the IEEE DataPort set [10.21227/2y1m-kr17](https://doi.org/10.21227/2y1m-kr17), used under [CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/). They are not in this repository. See [DATA.md](DATA.md). The analysis code is MIT licensed.

## Question

Can a short window of the recording tell the six tasks apart, and does that hold for a subject who was not in the training set?

The six labels are coordination, concentration, reaction, memory, synchronization, and rest.

## Method

Each example is a non-overlapping window of 128 time steps. Recordings stored at the higher sample density use a 256-sample stretch and keep every second sample, so the network input is the same length. Convolution runs along time. The same network is trained for eye tracking, EEG, ECG, each pair, and the three-way fusion. A logistic regression on the window mean and standard deviation is the baseline, and the training-set majority class is the chance reference.

Two protocols:

- **Within-block.** The early part of each task block trains the model, a later slice of that same part validates it, and the end of the block is the test. One window is left unused at the cut.
- **Leave-one-subject-out.** The test subject is absent from training and from early stopping. The validation windows are the tails of the other subjects' blocks.

Scaling statistics are fit on training windows only. Class weights are inverse-frequency on the training fold only. Eye-tracking arms are fit only for recordings where the eye stream covers all six tasks.

The evaluation protocol is documented in [docs/EVALUATION.md](docs/EVALUATION.md). Paste blocks for the manuscript are in [docs/MANUSCRIPT_UPDATES.md](docs/MANUSCRIPT_UPDATES.md). The reply note is [docs/REVIEWER_RESPONSE.md](docs/REVIEWER_RESPONSE.md). Every headline number in this repository is the mean of seeds 42, 43 and 44 on the 128-step window run. Per-seed tables are in `results/seeds/`.

## Results

Leave-one-subject-out balanced accuracy stays on the majority-class floor of 1/6. For EEG+ECG across 12 recordings the temporal network is accuracy 0.286 ± 0.134, balanced accuracy 0.173 ± 0.020, macro-F1 0.125 ± 0.030. The ± values are across recordings after averaging the three seeds. The seed SD of the accuracy mean is 0.055. The majority classifier is accuracy 0.558 ± 0.133 and balanced accuracy 0.167, because rest is the largest class. Wilcoxon on balanced accuracy, network minus majority, is mean difference +0.006, p = 0.43. Adding ECG to EEG does not move that result (balanced accuracy, mean difference +0.001, p = 0.85). The balanced-accuracy figure is `results/plots/loso_modality_balanced.png`.

Within one recording the later part of a block is separable when eye tracking covers the whole session, at the same level as the logistic baseline. On recording 002 the fused network reaches balanced accuracy 0.519 ± 0.098 across the three seeds, against a logistic baseline of 0.516. Recording 012, the only other file with eye tracking through all six tasks, stays at 0.187 ± 0.008. Both are in `results/plots/within_fused.png`. Seed 42 alone was 0.631 on recording 002; the reported number is the three-seed mean.

Raw accuracy is a poor headline here. A classifier that always predicts rest scores the rest rate, which is high, and a balanced accuracy of 0.167. Tables report accuracy, balanced accuracy, and macro-F1 together.

Full means, the Wilcoxon tests, the noise and missing-channel checks, and the class counts are in [results/REPORT.md](results/REPORT.md). Figures are written at 300 dpi with the C0–C5 labels. Integrated-gradients shares, averaged across the three seeds on the same 48 windows, are 71.7% / 27.2% / 1.1% (eye tracking / EEG / ECG) on recording 002 and 78.6% / 21.1% / 0.37% on recording 012 (`results/integrated_gradients.csv`, `results/plots/ig_modality_shares.png`). The training environment is `environment.yml` (`iee-ieg`: Python 3.10, TensorFlow 2.20).

## Run

```bash
conda env create -f environment.yml
conda activate iee-ieg
export EEG_ECG_DATA="/path/to/dataset_Filtered"
export TF_XLA_FLAGS="--tf_xla_auto_jit=0"
export XLA_FLAGS="--xla_gpu_autotune_level=0"
python -m pytest tests
python -u scripts/run_analysis.py --stage smoke
python -u scripts/run_analysis.py --seed 42 --out results/seeds/42
python -u scripts/run_analysis.py --seed 43 --out results/seeds/43
python -u scripts/run_analysis.py --seed 44 --out results/seeds/44
python -u scripts/integrated_gradients.py --seed 42 --out results/seeds/42
python -u scripts/integrated_gradients.py --seed 43 --out results/seeds/43
python -u scripts/integrated_gradients.py --seed 44 --out results/seeds/44
python scripts/aggregate_seeds.py
python -u scripts/run_analysis.py --stage report --out results
```

One full seed took about 51 minutes on an RTX 3060. The published `results/seeds/42` folder is that original run and was not retrained. Its logistic baseline used `random_state=0`. Seeds 43 and 44 pass their seed into L-BFGS, which does not change the fitted logistic model. The temporal network does change with the seed.

Outputs land in `results/`: `scores.csv`, `seed_spread.csv`, `recording_seeds.csv`, `REPORT.md`, class counts, and the plots. Per-seed scores stay in `results/seeds/`.

## Repository layout

```
src/        loading, windows, network, metrics, plots
scripts/    the training entry point
tests/      window and split checks
results/    tables and figures produced by the script
docs/       evaluation protocol and the reviewer note
```
