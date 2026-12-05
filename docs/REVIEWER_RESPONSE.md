# Reply notes for the time-window revision

This is the text to adapt into the response letter. The repository title uses “Prediction”. The numbers below are the run in `results/REPORT.md` (seeds 42, 43 and 44, RTX 3060, TensorFlow 2.20). Each recording was averaged across the three seeds. ± on a group of recordings is the standard deviation across recordings. ± on recording 002 or 012 alone is the standard deviation across seeds.

Code and figures: https://github.com/Mohammed0Reda0Salem0Salem/eeg-ecg-prediction-analysis

Dataset, not redistributed here: Borisov, Petrenko, Kuznetsov, and Gorbunov, IEEE DataPort, DOI 10.21227/2y1m-kr17, CC BY 3.0 US.

## What to put in the paper

The further test supports a within-session task signature on recording 002, and it does not support reading a shuffled-row accuracy as subject-independent performance. The three-seed mean does not show the temporal network ahead of the logistic baseline.

On recording 002, eye tracking lasts through all six tasks. A non-overlapping window from the later part of each block, after training on the earlier part, gives:

| Input | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Eye tracking | 0.382 ± 0.037 | 0.440 ± 0.060 | 0.405 ± 0.038 |
| Eye tracking + EEG | 0.443 ± 0.060 | 0.492 ± 0.075 | 0.470 ± 0.072 |
| Eye tracking + ECG | 0.352 ± 0.058 | 0.401 ± 0.073 | 0.366 ± 0.066 |
| Fusion | 0.474 ± 0.067 | 0.519 ± 0.098 | 0.501 ± 0.076 |
| Majority class | 0.344 | 0.167 | 0.085 |

The fusion network on that recording matches the logistic baseline on the same windows (balanced accuracy 0.519 ± 0.098 against 0.516). Seed 42 alone was 0.631; that single seed is not the reported result. Both the network and the logistic baseline sit above the majority floor of 0.167 on recording 002.

Recording 012 is the only other file in which the eye stream covers all six tasks. The same fusion test there is balanced accuracy 0.187 ± 0.008. The within-session fusion result is therefore a two-recording result, and the letter should show both rows rather than their mean alone.

Leave-one-subject-out does not clear the majority baseline. For EEG+ECG, 12 recordings:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Temporal CNN | 0.286 ± 0.134 | 0.173 ± 0.020 | 0.125 ± 0.030 |
| Logistic baseline | 0.191 ± 0.176 | 0.155 ± 0.034 | 0.098 ± 0.037 |
| Majority class | 0.558 ± 0.133 | 0.167 ± 0.000 | 0.118 ± 0.019 |

The seed SD of the temporal-network accuracy mean is 0.055, and of the balanced-accuracy mean is 0.007. Wilcoxon on balanced accuracy, temporal CNN minus majority, mean difference +0.006, p = 0.43. Adding ECG to EEG does not move leave-one-subject-out accuracy (EEG minus EEG+ECG, mean difference −0.024, p = 0.97) or balanced accuracy (mean difference +0.001, p = 0.85). The sentence to use is that cross-subject classification under this protocol stays at the majority class, and fusion does not change that.

Raw accuracy sits below the majority classifier because rest is the largest class in these tables (often more than half the windows). The majority classifier predicts rest, so its accuracy equals the rest rate and its balanced accuracy is 1/6. Accuracy comparisons that ignore that rate are not evidence of a worse representation. Balanced accuracy and macro-F1 are the comparisons reported next to it.

## How the model enters the manuscript

Replace the instance definition with a window. Each example is 128 time steps, channels by time, with no overlap. Recordings whose task blocks are stored at twice the sample count use a 256-sample stretch and keep every second sample, so the network always sees length 128 and a task block still contributes about 363 windows. One window is left unused at the cut between the training portion and the test portion. Convolution runs along time. The same network is trained for eye tracking, EEG, ECG, each pair, and the fusion. A logistic regression on the window mean and standard deviation is the baseline under the same splits.

Training uses Adam at 10⁻³, batch size 64, dropout 0.3, at most 30 epochs, and early stopping on validation loss with patience 8. Class weights are the inverse frequency of the training fold. The scaler is fit on training windows only. The validation windows are the tails of the training blocks. They are never the test subject, and they are never the held-out tail of a within-block test. Seeds are 42, 43 and 44.

## Comment by comment

**R1.2, R4.1, and M8 (subject split, leakage, class counts).**
The evaluation is now within-block and leave-one-subject-out, repeated at three seeds. Mean and standard deviation across recordings are computed after averaging the seeds. Class counts are in `results/class_counts.csv`. A shuffled 70/30 split of rows is not used. On recording 002 that split puts an adjacent training row next to 91.1% of test rows, and the adjacent label matches the test label in essentially every one of those cases (`results/row_shuffle_diagnostic.json`). Neighboring rows are the same moment of the same task. The window protocol is the one in the revised tables.

**R1.3, R4.3, and M10 (one architecture, every modality).**
One temporal network covers ET, EEG, ECG, ET+EEG, ET+ECG, EEG+ECG, and fusion. The logistic baseline uses the same windows and the same splits, so a difference between modalities is not a difference of classifier family. Eye-tracking arms include only recordings whose eye stream still covers all six tasks. That is 002 and 012. The other recordings are listed in `results/skipped.csv` and are not given a fusion score. Leave-one-subject-out balanced accuracy stays between 0.158 and 0.174. Integrated gradients, averaged across the three seeds, assign 71.7% / 27.2% / 1.1% to eye tracking, EEG and ECG on recording 002, and 78.6% / 21.1% / 0.37% on recording 012. The earlier shares of about 89%, 10% and less than 1% belong to the instance-level CNN and are not reused.

**R1.6 and R4.5 (uncertainty, noise, missing signals, cross-session).**
Uncertainty is the recording-level mean and standard deviation of the three-seed average, the seed SD in `results/seed_spread.csv`, and the Wilcoxon tests in `results/wilcoxon.csv`. Seven contrasts were computed for accuracy and the same seven for balanced accuracy. The Bonferroni reference inside each family is 0.05/7 = 0.0071. On balanced accuracy, within-block EEG+ECG versus the majority class is mean difference +0.053, p = 0.0068, which is below that reference; the absolute level is 0.220 versus 0.167. The leave-one-subject-out contrasts do not reach it. The accuracy contrasts that reach it show the network below the rest majority, which is the rest-rate effect above, not a claim of superiority.

Gaussian noise in training-set standard units, and zeroing a channel at test time, are in `results/robustness.csv` and `results/plots/noise_eeg_ecg.png`. On leave-one-subject-out EEG+ECG, clean accuracy 0.286 falls to 0.137, 0.106, 0.122 and 0.136 at sigma 0.25, 0.5, 1 and 2, while balanced accuracy stays between 0.157 and 0.174. Zeroing ECG leaves balanced accuracy at 0.174 against 0.173 with the channel present. Zeroing EEG leaves balanced accuracy at 0.165. The released folders contain one recording per subject, so a cross-session split cannot be built. The letter should say that, and should not claim robustness or a state-of-the-art ranking from this dataset.

**R4.2 (window, overlap, rate, artifacts, synchronization, hyperparameters).**
Window and overlap are above. No extra artifact rejection is applied beyond dropping a window that is not finite. The published table joins the eye-tracking stream and the physiological stream by row index. Those XDF streams do not share one timestamp range, and this analysis does not treat row index as a hardware clock. Hyperparameters are the list in the integration paragraph. Seeds 42, 43 and 44.

**Code, data, and the removed models.**
The repository contains the loader, the window builder, the splits, the network, the baseline, and the script that regenerates the tables and figures. The recordings stay on IEEE DataPort under CC BY 3.0 US. The MIT license covers the code only. CNN_EEG_FOLD1 and CNN_EEG_FOLD2 stay out, because their configuration was not documented. Linear regression is not a classifier. A kernel SVM on the old row table is not part of this protocol.

## What a follow-up review is likely to say, and the answer

**The window length looks arbitrary.**
The released task blocks come in two lengths, one twice the other. The 128-sample and 256-sample rules give both densities the same network length and about the same number of windows per task. Windows do not overlap, and one window is dropped at the split.

**Within-block is still the same session.**
Yes. That result says the later part of a block still resembles the earlier part. Leave-one-subject-out is the subject-independent table, and it is reported beside it.

**Only two recordings support fusion.**
The eye-tracking stream ends before the EEG stream in the other files. Scoring fusion on those files would require inventing eye samples. The skip list is in the repository.

**Twelve recordings, not sixteen.**
These are the folders that contain `combined_processed.csv`. The DataPort abstract describes 16 recordings from 10 volunteers. The letter should keep those two counts distinct.

**Rest dominates accuracy.**
Balanced accuracy and macro-F1 are reported for that reason. The majority row is in every table.

**The streams were not synchronized.**
The analysis says so. It does not add an alignment the files do not support.

**There is no external test set and no second session.**
Both limits stay in the letter. Noise and missing-channel tests are what the files can support.

**The network is no better than the logistic baseline on EEG.**
On within-block EEG+ECG the logistic balanced accuracy is 0.243 and the network is 0.220 (p = 0.34). On recording 002 the three-seed fusion mean (0.519 ± 0.098) also matches the logistic baseline (0.516). The paper can say that directly.

**Why do these numbers differ from the first submission?**
The first submission scored adjacent samples that share a label. This revision scores held-out time and held-out subjects, and it repeats the training at three seeds. Recording 002 still shows within-session structure under the stricter split, at the same level as the logistic baseline. The cross-subject table is the one that answers the generalization comments, and it stays at the majority class.
