# Manuscript paste blocks

Drop these into ARRAY-D-26-05411. They match the 128-step temporal-window run in `results/REPORT.md`. Each recording was averaged across seeds 42, 43 and 44 before the mean was taken. In the tables below, ± is the standard deviation across recordings. Where a single recording is quoted, ± is the standard deviation across the three seeds. Class labels are C0 coordination, C1 concentration, C2 reaction, C3 memory, C4 synchronization, C5 rest.

The instance-level 70/30 numbers, if they remain in the paper, have to be labeled as within-subject upper bounds. On recording 002 that split places an adjacent training row beside 91.1% of test rows, and the neighbor carries the same label.

## Abstract

Add after the within-subject statement:

A further analysis classified non-overlapping 128-step windows with one temporal network, repeated on seeds 42, 43 and 44. Within a recording, fusion on recording 002 reached a balanced accuracy of 0.519 ± 0.098 across those seeds, matching a logistic baseline at 0.516. Leave-one-subject-out classification of EEG and ECG across 12 recordings stayed at the majority-class floor (balanced accuracy 0.173 versus 0.167, \(p = 0.43\)). No claim of cross-subject generalization, robustness, or state-of-the-art performance is made.

## Section 3.3 — windows and synchronization

The eye-tracking stream and the physiological stream in the XDF files do not share one clock. The published table joins them by row index. That join is not treated as hardware synchronization.

Each example in the further analysis is a non-overlapping window of 128 time steps. Task blocks are stored at two sample densities, one twice the other. The denser recordings take a 256-sample stretch and keep every second sample, so every window has length 128 and each of the five task labels contributes 363 windows. Rest contributes 949 windows in recording 002 and 5,950 in recording 010. One window is left unused at the cut between the training portion of a block and the test portion. A window is kept only when every selected channel is finite. No spectral, gaze, or heart-rate feature is computed.

Channel order is 26 eye-tracking channels, 19 EEG channels, and 1 ECG channel. Files whose XDF streams are stored in the opposite order are rearranged to that order before windowing.

## Section 3.4 — the two protocols

Scaling uses the mean and standard deviation of the training windows only. Validation is the tail of the training blocks. The test windows are not used to stop training.

Within-block: the early part of each task block trains the model, a later slice of that same part validates it, and the end of the block is the test.

Leave-one-subject-out: the test recording is absent from training and from early stopping. Validation windows are the tails of the other recordings' blocks.

The network is the same for every input: convolution along time (32, 64, then 128 filters), global average pooling, a 64-unit dense layer, dropout 0.3, and a 6-way softmax. Training uses Adam at \(10^{-3}\), batch size 64, at most 30 epochs, and early stopping on validation loss with patience 8. Class weights are the inverse frequency of the training fold. The full grid was run at seeds 42, 43 and 44, and each recording was averaged across those seeds before the tables were computed. The logistic baseline uses the mean and standard deviation of each window under the same splits. The majority baseline predicts the most common training label, which is rest (C5). Its balanced accuracy is \(1/6 = 0.167\).

Eye-tracking inputs are fit only for recordings 002 and 012. In the other ten recordings the eye stream does not cover all six tasks.

## Section 4.1 — what the instance-level numbers are

If the instance-level table remains, introduce it with this sentence:

These figures come from a stratified split of adjacent rows. On recording 002, 91.1% of the test rows have a neighboring training row, and that neighbor has the same label. The numbers estimate within-recording separability of neighboring samples. They are not a subject-independent result.

## Section 4.2 — within-block windows

Temporal network, later portion of each block, mean of seeds 42, 43 and 44. ± is the standard deviation across recordings. Balanced accuracy is the primary metric because rest dominates the window counts.

| Input | Recordings | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| EEG | 12 | 0.216 ± 0.079 | 0.223 ± 0.053 | 0.142 ± 0.030 |
| ECG | 12 | 0.265 ± 0.220 | 0.169 ± 0.011 | 0.077 ± 0.036 |
| EEG+ECG | 12 | 0.230 ± 0.109 | 0.220 ± 0.049 | 0.144 ± 0.041 |
| ET | 2 | 0.308 ± 0.105 | 0.321 ± 0.167 | 0.294 ± 0.157 |
| ET+EEG | 2 | 0.350 ± 0.131 | 0.348 ± 0.204 | 0.334 ± 0.193 |
| ET+ECG | 2 | 0.297 ± 0.078 | 0.292 ± 0.153 | 0.265 ± 0.143 |
| Fusion | 2 | 0.361 ± 0.160 | 0.353 ± 0.235 | 0.339 ± 0.228 |
| Majority, EEG+ECG | 12 | 0.558 ± 0.133 | 0.167 ± 0.000 | 0.118 ± 0.019 |

Recording 002, fusion, ± across the three seeds: accuracy 0.474 ± 0.067, balanced accuracy 0.519 ± 0.098, macro-F1 0.501 ± 0.076. The logistic baseline on the same windows is balanced accuracy 0.516. Recording 012, fusion: balanced accuracy 0.187 ± 0.008. The two-recording mean should not be quoted without both rows. Seed 42 alone was higher on recording 002 (balanced accuracy 0.631); the three-seed mean is the number used here.

Wilcoxon on within-block EEG+ECG balanced accuracy, network minus majority: mean difference +0.053, \(p = 0.0068\). That is below a Bonferroni threshold of \(0.05/7 = 0.0071\). The level remains close to the floor (0.220 versus 0.167). Network minus logistic on the same metric: mean difference −0.023, \(p = 0.34\).

## Section 4.3 — leave-one-subject-out

| Input | Recordings | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| EEG | 12 | 0.262 ± 0.149 | 0.174 ± 0.028 | 0.124 ± 0.042 |
| ECG | 12 | 0.332 ± 0.203 | 0.158 ± 0.024 | 0.105 ± 0.031 |
| EEG+ECG | 12 | 0.286 ± 0.134 | 0.173 ± 0.020 | 0.125 ± 0.030 |
| ET | 2 | 0.220 ± 0.140 | 0.162 ± 0.006 | 0.063 ± 0.038 |
| ET+EEG | 2 | 0.180 ± 0.076 | 0.167 ± 0.006 | 0.079 ± 0.046 |
| ET+ECG | 2 | 0.225 ± 0.145 | 0.167 ± 0.000 | 0.067 ± 0.043 |
| Fusion | 2 | 0.180 ± 0.078 | 0.170 ± 0.000 | 0.071 ± 0.039 |
| Majority, EEG+ECG | 12 | 0.558 ± 0.133 | 0.167 ± 0.000 | 0.118 ± 0.019 |

The seed SD of the EEG+ECG accuracy mean is 0.055, and of the balanced-accuracy mean is 0.007.

Wilcoxon, EEG+ECG, temporal network minus majority, balanced accuracy: mean difference +0.006, \(p = 0.43\). EEG minus EEG+ECG, balanced accuracy: mean difference +0.001, \(p = 0.85\); accuracy: mean difference −0.024, \(p = 0.97\).

## Section 4.4 — modalities, noise, and attribution

One network and one pair of protocols were used for every input, so a difference between inputs is not a difference of model family. The logistic baseline matches or exceeds the network on within-block EEG+ECG (balanced accuracy 0.243 ± 0.083 versus 0.220 ± 0.049, \(p = 0.34\)).

On leave-one-subject-out EEG+ECG, adding Gaussian noise in training-set units changes accuracy from 0.286 to 0.137, 0.106, 0.122, and 0.136 at standard deviations 0.25, 0.5, 1, and 2. Balanced accuracy stays between 0.157 and 0.174. Setting the ECG channel to the training mean leaves balanced accuracy at 0.174. Setting the EEG channels to the training mean leaves balanced accuracy at 0.165. These checks do not show robustness.

Integrated gradients on the within-block fusion model, 48 test windows per recording and the same windows at each seed, assign 71.7% of the absolute attribution to eye tracking, 27.2% to EEG, and 1.1% to ECG on recording 002, and 78.6%, 21.1%, and 0.37% on recording 012. Those are the means of the three seed-level shares. ECG does not carry an independent cross-subject effect under this protocol.

## Limitations

Twelve recordings have a processed table. Eye tracking covers all six tasks in two of them. Each folder is one recording, so session-to-session generalization cannot be tested. The reported spread is the standard deviation across recordings of the three-seed mean. The row-index join is not a shared clock. Rest is the majority class, so accuracy alone follows the rest rate.

## Conclusion

Neighboring samples from the same task are separable within a recording. On the later windows of recording 002, fusion reaches a balanced accuracy of 0.519 ± 0.098 across seeds 42, 43 and 44, which matches the logistic baseline on the same windows (0.516). Recording 012 stays at 0.187 ± 0.008. A recording held out of training is not classified above the majority class (EEG+ECG balanced accuracy 0.173 versus 0.167, \(p = 0.43\)). Fusion with ECG does not change that cross-subject result.

## Data and code availability

The recordings are V. Borisov, T. Petrenko, A. Kuznetsov, and A. Gorbunov, “Neurophysiology Data (EEG, ECG, ET) of Cognitive Training in Immersive Environment,” IEEE DataPort, 2024, doi: 10.21227/2y1m-kr17, available under Creative Commons Attribution 3.0 United States (CC BY 3.0 US). They are not redistributed. The analysis code is MIT licensed at https://github.com/Mohammed0Reda0Salem0Salem/eeg-ecg-prediction-analysis.

## LaTeX, leave-one-subject-out EEG+ECG

```latex
\begin{tabular}{lccc}
\hline
Model & Accuracy & Balanced accuracy & Macro-F1 \\
\hline
Temporal CNN & $0.286 \pm 0.134$ & $0.173 \pm 0.020$ & $0.125 \pm 0.030$ \\
Logistic baseline & $0.191 \pm 0.176$ & $0.155 \pm 0.034$ & $0.098 \pm 0.037$ \\
Majority class & $0.558 \pm 0.133$ & $0.167 \pm 0.000$ & $0.118 \pm 0.019$ \\
\hline
\end{tabular}
```
