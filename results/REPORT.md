# Time-window results

Unit of analysis: one non-overlapping 128-step window from inside a task block.
Validation is the tail of the training blocks. The test block region is never used to stop training.
Channel scaling is fit on the training windows only.
The same temporal network is used for every modality. The logistic model sees only the mean and standard deviation of each window.
When results/seed_spread.csv is present, each recording was first averaged across seeds 42, 43 and 44.

## within_block

### EEG

- temporal_cnn: n=12  accuracy 0.216 ± 0.079  balanced 0.223 ± 0.053  macro-F1 0.142 ± 0.030
- logistic: n=12  accuracy 0.208 ± 0.105  balanced 0.240 ± 0.081  macro-F1 0.178 ± 0.053
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.265 ± 0.220  balanced 0.169 ± 0.011  macro-F1 0.077 ± 0.036
- logistic: n=12  accuracy 0.150 ± 0.109  balanced 0.177 ± 0.040  macro-F1 0.093 ± 0.057
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.230 ± 0.109  balanced 0.220 ± 0.049  macro-F1 0.144 ± 0.041
- logistic: n=12  accuracy 0.207 ± 0.105  balanced 0.243 ± 0.083  macro-F1 0.179 ± 0.050
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.308 ± 0.105  balanced 0.321 ± 0.167  macro-F1 0.294 ± 0.157
- logistic: n=2  accuracy 0.288 ± 0.110  balanced 0.301 ± 0.178  macro-F1 0.274 ± 0.169
- majority: n=2  accuracy 0.370 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.006

### ET+EEG

- temporal_cnn: n=2  accuracy 0.350 ± 0.131  balanced 0.348 ± 0.204  macro-F1 0.334 ± 0.193
- logistic: n=2  accuracy 0.352 ± 0.111  balanced 0.365 ± 0.198  macro-F1 0.344 ± 0.178
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.297 ± 0.078  balanced 0.292 ± 0.153  macro-F1 0.265 ± 0.143
- logistic: n=2  accuracy 0.301 ± 0.095  balanced 0.314 ± 0.170  macro-F1 0.286 ± 0.168
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.361 ± 0.160  balanced 0.353 ± 0.235  macro-F1 0.339 ± 0.228
- logistic: n=2  accuracy 0.367 ± 0.106  balanced 0.381 ± 0.192  macro-F1 0.359 ± 0.174
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## loso

### EEG

- temporal_cnn: n=12  accuracy 0.262 ± 0.149  balanced 0.174 ± 0.028  macro-F1 0.124 ± 0.042
- logistic: n=12  accuracy 0.192 ± 0.176  balanced 0.158 ± 0.036  macro-F1 0.100 ± 0.040
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.332 ± 0.203  balanced 0.158 ± 0.024  macro-F1 0.105 ± 0.031
- logistic: n=12  accuracy 0.145 ± 0.101  balanced 0.177 ± 0.023  macro-F1 0.077 ± 0.049
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.286 ± 0.134  balanced 0.173 ± 0.020  macro-F1 0.125 ± 0.030
- logistic: n=12  accuracy 0.191 ± 0.176  balanced 0.155 ± 0.034  macro-F1 0.098 ± 0.037
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.220 ± 0.140  balanced 0.162 ± 0.006  macro-F1 0.063 ± 0.038
- logistic: n=2  accuracy 0.232 ± 0.157  balanced 0.167 ± 0.000  macro-F1 0.061 ± 0.035
- majority: n=2  accuracy 0.369 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.007

### ET+EEG

- temporal_cnn: n=2  accuracy 0.180 ± 0.076  balanced 0.167 ± 0.006  macro-F1 0.079 ± 0.046
- logistic: n=2  accuracy 0.242 ± 0.144  balanced 0.181 ± 0.010  macro-F1 0.089 ± 0.022
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.225 ± 0.145  balanced 0.167 ± 0.000  macro-F1 0.067 ± 0.043
- logistic: n=2  accuracy 0.233 ± 0.155  balanced 0.166 ± 0.000  macro-F1 0.061 ± 0.034
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.180 ± 0.078  balanced 0.170 ± 0.000  macro-F1 0.071 ± 0.039
- logistic: n=2  accuracy 0.239 ± 0.142  balanced 0.178 ± 0.012  macro-F1 0.084 ± 0.018
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## Paired tests

Wilcoxon signed-rank across subjects. Accuracy is pulled toward the rest class, so the same contrasts are also reported on balanced accuracy. A row is written when at least six subjects are paired.

| metric | protocol | modality | contrast | n | mean_diff | statistic | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | 0.02297 | 36 | 0.8501 |
| accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | -0.328 | 0 | 0.0004883 |
| accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.09576 | 9 | 0.03223 |
| accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | -0.2718 | 0 | 0.0009766 |
| accuracy | loso | EEG | temporal_cnn − majority | 12 | -0.2958 | 0 | 0.0009766 |
| accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.2261 | 0 | 0.0009766 |
| accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | -0.02403 | 38 | 0.9697 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | -0.02297 | 26 | 0.3394 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | 0.05329 | 6 | 0.006836 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.01814 | 14 | 0.1934 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | 0.006368 | 19 | 0.4316 |
| balanced_accuracy | loso | EEG | temporal_cnn − majority | 12 | 0.00751 | 23 | 0.6953 |
| balanced_accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.009151 | 19 | 0.4316 |
| balanced_accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | 0.001142 | 25 | 0.8457 |

Seven contrasts are listed for each metric. A family-wise threshold of 0.05/7 = 0.0071 is the Bonferroni reference inside that metric. The ± values are the standard deviation across recordings.

## Robustness

Gaussian noise is added to the scaled test windows. A zeroed channel is replaced by the training mean.
A second session per subject is not in the released folders, so a cross-session split is not available.
When a three-seed file is present, recording_sd is the spread across recordings and seed_sd is the spread of the three seed-level means.

| protocol | modality | condition | n_recordings | n_seeds | acc_mean | acc_recording_sd | acc_seed_sd | bal_mean | bal_recording_sd | bal_seed_sd | f1_mean | f1_recording_sd | f1_seed_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loso | EEG+ECG | clean | 12 | 3 | 0.2864 | 0.1336 | 0.05494 | 0.173 | 0.01986 | 0.007268 | 0.1247 | 0.02978 | 0.0118 |
| loso | EEG+ECG | gaussian_0.25 | 12 | 3 | 0.1372 | 0.05977 | 0.008521 | 0.1616 | 0.009235 | 0.0009381 | 0.07556 | 0.02666 | 0.004057 |
| loso | EEG+ECG | gaussian_0.5 | 12 | 3 | 0.1055 | 0.04446 | 0.01493 | 0.157 | 0.01319 | 0.004068 | 0.05977 | 0.02196 | 0.00425 |
| loso | EEG+ECG | gaussian_1.0 | 12 | 3 | 0.1225 | 0.05405 | 0.02716 | 0.1599 | 0.01022 | 0.007504 | 0.0673 | 0.02023 | 0.005397 |
| loso | EEG+ECG | gaussian_2.0 | 12 | 3 | 0.1364 | 0.06416 | 0.04713 | 0.1637 | 0.009897 | 0.0004812 | 0.06238 | 0.01877 | 0.006863 |
| loso | EEG+ECG | zero_ECG | 12 | 3 | 0.2866 | 0.1375 | 0.05529 | 0.1736 | 0.02243 | 0.007747 | 0.1241 | 0.03123 | 0.01172 |
| loso | EEG+ECG | zero_EEG | 12 | 3 | 0.375 | 0.07689 | 0.07373 | 0.1653 | 0.00612 | 0.002557 | 0.09609 | 0.01817 | 0.01275 |
| loso | fused | clean | 2 | 3 | 0.1804 | 0.07757 | 0.0411 | 0.17 | 0.0003204 | 0.005907 | 0.07073 | 0.03855 | 0.01333 |
| loso | fused | gaussian_0.25 | 2 | 3 | 0.1793 | 0.07611 | 0.04021 | 0.1703 | 0.000105 | 0.00424 | 0.06932 | 0.03672 | 0.01445 |
| loso | fused | gaussian_0.5 | 2 | 3 | 0.1761 | 0.07143 | 0.03998 | 0.1697 | 0.000902 | 0.003698 | 0.06778 | 0.03418 | 0.01508 |
| loso | fused | gaussian_1.0 | 2 | 3 | 0.1645 | 0.05497 | 0.03872 | 0.1684 | 0.00281 | 0.00298 | 0.06357 | 0.02823 | 0.01461 |
| loso | fused | gaussian_2.0 | 2 | 3 | 0.1431 | 0.02305 | 0.02326 | 0.1678 | 0.005971 | 0.002216 | 0.05393 | 0.01053 | 0.01173 |
| loso | fused | zero_ET | 2 | 3 | 0.1566 | 0.002414 | 0.01828 | 0.2034 | 0.00438 | 0.02184 | 0.1022 | 0.0227 | 0.02169 |
| loso | fused | zero_EEG | 2 | 3 | 0.1932 | 0.09944 | 0.04251 | 0.1667 | 5.246e-06 | 0.003609 | 0.06536 | 0.0408 | 0.007071 |
| loso | fused | zero_ECG | 2 | 3 | 0.18 | 0.07697 | 0.0413 | 0.1695 | 0.001011 | 0.00631 | 0.07034 | 0.038 | 0.0135 |

## Seeds 42, 43 and 44

Each recording was averaged across seeds 42, 43 and 44 before the recording-level mean and standard deviation above were computed.
seed_sd is the standard deviation of the three seed-level means. recording_sd is the standard deviation across recordings.
The logistic solver is L-BFGS, so its scores do not move with the seed. The temporal network does.
Per-seed tables remain in results/seeds/. Recording 002 and 012 seed means are in results/recording_seeds.csv.

| protocol | modality | model | n_recordings | n_seeds | acc_mean | acc_recording_sd | acc_seed_sd | bal_mean | bal_recording_sd | bal_seed_sd | f1_mean | f1_recording_sd | f1_seed_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| within_block | EEG | temporal_cnn | 12 | 3 | 0.2161 | 0.07875 | 0.02095 | 0.2232 | 0.05257 | 0.004816 | 0.1419 | 0.03001 | 0.005865 |
| loso | EEG | temporal_cnn | 12 | 3 | 0.2624 | 0.1488 | 0.02799 | 0.1742 | 0.0282 | 0.005773 | 0.124 | 0.04213 | 0.006577 |
| within_block | ECG | temporal_cnn | 12 | 3 | 0.2647 | 0.2204 | 0.00408 | 0.169 | 0.0107 | 0.00241 | 0.07658 | 0.03646 | 0.00205 |
| loso | ECG | temporal_cnn | 12 | 3 | 0.3321 | 0.2026 | 0.01154 | 0.1575 | 0.02381 | 0.007727 | 0.1052 | 0.03086 | 0.001219 |
| within_block | EEG+ECG | temporal_cnn | 12 | 3 | 0.2304 | 0.1086 | 0.03594 | 0.22 | 0.04902 | 0.003681 | 0.1443 | 0.04135 | 0.009132 |
| loso | EEG+ECG | temporal_cnn | 12 | 3 | 0.2864 | 0.1336 | 0.05494 | 0.173 | 0.01986 | 0.007268 | 0.1247 | 0.02978 | 0.0118 |
| within_block | ET | temporal_cnn | 2 | 3 | 0.3081 | 0.1049 | 0.02524 | 0.3213 | 0.1674 | 0.04273 | 0.294 | 0.1567 | 0.03201 |
| loso | ET | temporal_cnn | 2 | 3 | 0.22 | 0.1401 | 0.005643 | 0.1624 | 0.005981 | 0.003551 | 0.06294 | 0.03814 | 0.002611 |
| within_block | ET+EEG | temporal_cnn | 2 | 3 | 0.3499 | 0.1314 | 0.03342 | 0.3481 | 0.204 | 0.0377 | 0.3338 | 0.1932 | 0.03177 |
| loso | ET+EEG | temporal_cnn | 2 | 3 | 0.1802 | 0.07574 | 0.03483 | 0.1673 | 0.006317 | 0.00461 | 0.07875 | 0.04598 | 0.004128 |
| within_block | ET+ECG | temporal_cnn | 2 | 3 | 0.2971 | 0.0779 | 0.03411 | 0.2925 | 0.1532 | 0.04896 | 0.2648 | 0.1427 | 0.04342 |
| loso | ET+ECG | temporal_cnn | 2 | 3 | 0.2254 | 0.1446 | 0.007436 | 0.1669 | 1.208e-05 | 0.00349 | 0.06748 | 0.04296 | 0.006543 |
| within_block | fused | temporal_cnn | 2 | 3 | 0.3609 | 0.1601 | 0.02777 | 0.3529 | 0.2347 | 0.05028 | 0.3392 | 0.2283 | 0.04137 |
| loso | fused | temporal_cnn | 2 | 3 | 0.1804 | 0.07757 | 0.0411 | 0.17 | 0.0003204 | 0.005907 | 0.07073 | 0.03855 | 0.01333 |

### Recordings 002 and 012

| subject | protocol | modality | model | acc_mean | acc_seed_sd | bal_mean | bal_seed_sd | f1_mean | f1_seed_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 002 | within_block | EEG+ECG | temporal_cnn | 0.2844 | 0.008537 | 0.2472 | 0.03318 | 0.2056 | 0.03017 |
| 002 | within_block | EEG+ECG | logistic | 0.2323 | 3.399e-17 | 0.227 | 0 | 0.2071 | 0 |
| 012 | within_block | EEG+ECG | temporal_cnn | 0.159 | 0.01015 | 0.2139 | 0.01485 | 0.1221 | 0.007596 |
| 012 | within_block | EEG+ECG | logistic | 0.2221 | 0 | 0.2762 | 0 | 0.2162 | 0 |
| 002 | loso | EEG+ECG | temporal_cnn | 0.1955 | 0.02213 | 0.1593 | 0.0164 | 0.1425 | 0.01762 |
| 002 | loso | EEG+ECG | logistic | 0.1234 | 0 | 0.09845 | 0 | 0.1039 | 0 |
| 012 | loso | EEG+ECG | temporal_cnn | 0.2506 | 0.03546 | 0.1942 | 0.01229 | 0.1727 | 0.01368 |
| 012 | loso | EEG+ECG | logistic | 0.174 | 0 | 0.2063 | 0 | 0.163 | 0 |
| 002 | within_block | fused | temporal_cnn | 0.4741 | 0.0667 | 0.5189 | 0.09834 | 0.5006 | 0.07637 |
| 002 | within_block | fused | logistic | 0.4424 | 0.0006948 | 0.5161 | 0.0003365 | 0.4816 | 0.0009567 |
| 012 | within_block | fused | temporal_cnn | 0.2477 | 0.01247 | 0.1869 | 0.007962 | 0.1777 | 0.01783 |
| 012 | within_block | fused | logistic | 0.292 | 0 | 0.245 | 0 | 0.2356 | 0 |
| 002 | loso | fused | temporal_cnn | 0.2353 | 0.08372 | 0.1698 | 0.01309 | 0.09799 | 0.02993 |
| 002 | loso | fused | logistic | 0.3397 | 0 | 0.1692 | 0 | 0.09715 | 1.7e-17 |
| 012 | loso | fused | temporal_cnn | 0.1256 | 0.001693 | 0.1702 | 0.002141 | 0.04347 | 0.004111 |
| 012 | loso | fused | logistic | 0.1391 | 0 | 0.1868 | 0 | 0.07131 | 0 |

## Integrated gradients

Within-block fusion, 48 test windows per recording, same windows for every seed.
Each share is the mean of the three seed-level shares. Those seed-level shares are the window-weighted sum of absolute integrated gradients.
sd_* is the standard deviation across the three seeds.

| subject | n_seeds | n_windows_per_seed | share_ET | sd_ET | share_EEG | sd_EEG | share_ECG | sd_ECG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 002 | 3 | 48 | 0.7169 | 0.03775 | 0.2717 | 0.03729 | 0.01141 | 0.0004604 |
| 012 | 3 | 48 | 0.7855 | 0.004019 | 0.2107 | 0.004039 | 0.003727 | 0.0005565 |
