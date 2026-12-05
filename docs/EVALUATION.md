# Evaluation protocol

## Unit

The unit is a window, not a single row.

A row in `combined_processed.csv` is one sample of a continuous recording. Neighboring rows belong to the same task and are almost the same signal. A random split of those rows puts a test row next to a training row that already carries the answer. On recording 002, a stratified 70/30 row split (`random_state=42`) leaves an adjacent training row beside most test rows, and that neighbor's label matches the test label. `results/row_shuffle_diagnostic.json` stores the measured fractions. This repository does not train or report that split.

Windows do not overlap. One window is dropped at the boundary between the training portion of a block and the test portion.

## Splits

Within-block tests whether the task signature is stable later in the same block. It is a within-session result. Leave-one-subject-out is the cross-subject result. Both are reported.

Validation is never taken from the test subject in the leave-one-subject-out protocol, and never from the held-out tail of a block in the within-block protocol. Early stopping watches validation loss only. There is no stop on training accuracy.

## Channels

Every recording is arranged as 26 eye-tracking channels, 19 EEG channels, then 1 ECG channel. Some XDF files store the physiological stream first and the eye-tracking stream second. The loader checks which layout a file uses. The published training scripts assumed the first layout for every file.

Eye tracking does not cover the full session in most recordings. The eye-tracker stream is shorter than the EEG stream, and the table joins them by row index. A window is used only when every channel in that modality is finite. Fusion that includes eye tracking is therefore limited to the recordings where those windows exist for all six tasks. The count is in `results/class_counts.csv` and `results/skipped.csv`.

## What is not claimed

Row index is not a shared clock. The eye-tracking and EEG streams in the XDF files do not share one timestamp range, and this code does not align them.

Each subject folder is one recording. A cross-session split cannot be built from this layout.

The same network and the same split rules are used for every modality. A difference between modalities is not a difference in architecture or in the test procedure.
