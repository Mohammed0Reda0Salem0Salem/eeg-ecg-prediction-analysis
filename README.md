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

The evaluation protocol is documented in [docs/EVALUATION.md](docs/EVALUATION.md). The note for the revision letter is [docs/REVIEWER_RESPONSE.md](docs/REVIEWER_RESPONSE.md).

## Results

Leave-one-subject-out balanced accuracy stays on the majority-class floor of 1/6. For EEG+ECG across 12 recordings the temporal network is accuracy 0.223 ± 0.137, balanced accuracy 0.170, macro-F1 0.112. The majority classifier is accuracy 0.558 ± 0.133 and balanced accuracy 0.167, because rest is the largest class. Adding ECG to EEG does not move that result. The balanced-accuracy figure is `results/plots/loso_modality_balanced.png`.

Within one recording the later part of a block is easier to tell apart when eye tracking covers the whole session. On recording 002 the fused network reaches balanced accuracy 0.631. Recording 012, the only other file with eye tracking through all six tasks, does not (balanced accuracy 0.188). Both are in `results/plots/within_fused.png`.

Raw accuracy is a poor headline here. A classifier that always predicts rest scores the rest rate, which is high, and a balanced accuracy of 0.167. Tables report accuracy, balanced accuracy, and macro-F1 together.

Full means, the Wilcoxon tests, the noise and missing-channel checks, and the class counts are in [results/REPORT.md](results/REPORT.md).

## Run

```bash
conda env create -f environment.yml
conda activate iee-ieg
export EEG_ECG_DATA="/path/to/dataset_Filtered"
python -m pytest tests
python -u scripts/run_analysis.py --stage smoke
python -u scripts/run_analysis.py
```

Outputs land in `results/`: `scores.csv`, `REPORT.md`, class counts, and the plots.

## Repository layout

```
src/        loading, windows, network, metrics, plots
scripts/    the training entry point
tests/      window and split checks
results/    tables and figures produced by the script
docs/       evaluation protocol and the reviewer note
```
