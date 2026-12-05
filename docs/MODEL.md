# How the temporal model is used

This is the model the revision trains. It replaces a classifier that saw one sample, or one 46-number summary of a sample, with a classifier that sees a short stretch of the recording.

## Integration

1. Build the canonical matrix described in `DATA.md`. Do not shuffle its rows.
2. Cut non-overlapping windows with `windows.make_windows`. Denser recordings are decimated inside the window so every example has shape `(128, channels)`.
3. Split with `blocked_split` for the within-block test, or hold out the whole subject for leave-one-subject-out. Fit the scaler on the training windows only.
4. Train `build_temporal_cnn` for that channel count. Early stopping watches the validation loss. The validation windows are not the test windows.
5. On the same windows, train the logistic baseline on the mean and standard deviation, and score the majority class of the training fold.
6. Repeat for eye tracking, EEG, ECG, each pair, and the fusion, using the same network family and the same split rules.

The entry point is `scripts/run_analysis.py`. It writes `results/scores.csv`, the plots, and `results/REPORT.md`.

## What a reviewer is likely to ask next

**Why is the accuracy lower than the first submission?**
A shuffled split of adjacent samples lets the test row sit next to a training row from the same moment. The window protocol forbids that. The two numbers answer different questions. The row-shuffle diagnostic is in `results/row_shuffle_diagnostic.json`. The number to cite for generalization is the leave-one-subject-out table.

**Why this window length?**
Task blocks in the released tables come in two lengths, one twice the other. The window is 128 samples on the shorter density and 256 samples, then every second sample, on the longer density. The network always receives 128 steps, and a task block yields about the same number of windows in either case. Windows do not overlap, so a test window does not share samples with a training window. One window is dropped at the cut.

**Is the within-block test subject-independent?**
No. It asks whether the later part of a block still looks like the earlier part. Leave-one-subject-out is the subject-independent test. Both are in the report on purpose.

**Why do eye-tracking and fusion have so few subjects?**
The eye-tracking stream ends before the EEG stream in most recordings. The table joins them by row index, so later tasks have no eye samples. Those recordings are listed in `results/skipped.csv` and are not given a fusion score. Inventing eye samples would not answer the ablation.

**Were the streams synchronized?**
The published table joins streams by row index. The XDF timestamps of the eye tracker and the EEG amplifier are not one clock. This code does not claim a hardware alignment, and it does not invent one.

**Where is the cross-session test?**
Each subject folder is one recording. A cross-session split cannot be built from the release. The noise test and the channel-dropout test are the robustness checks that the files do support. They are in `results/robustness.csv`.

**Why one network rather than the original menu of classifiers?**
The review asked for one architecture across modalities, plus a non-neural baseline under the same protocol. The temporal network is that architecture. The logistic regression is the baseline. A gain of fusion is read from the paired subject scores, not from comparing a random forest on one modality with a network on another.

**What if leave-one-subject-out stays near the majority class?**
That is a result, not a reason to put the shuffled-row accuracy back into the paper. The within-block table still says whether a task signature exists inside a session. The paper can claim that only to the extent the within-block balanced accuracy and macro-F1 support it, and it should state the leave-one-subject-out result beside it.
