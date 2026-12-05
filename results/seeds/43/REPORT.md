# Time-window results

Unit of analysis: one non-overlapping 128-step window from inside a task block.
Validation is the tail of the training blocks. The test block region is never used to stop training.
Channel scaling is fit on the training windows only.
The same temporal network is used for every modality. The logistic model sees only the mean and standard deviation of each window.

## within_block

### EEG

- temporal_cnn: n=12  accuracy 0.214 ± 0.082  balanced 0.226 ± 0.060  macro-F1 0.145 ± 0.032
- logistic: n=12  accuracy 0.208 ± 0.105  balanced 0.240 ± 0.081  macro-F1 0.178 ± 0.053
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.269 ± 0.241  balanced 0.166 ± 0.015  macro-F1 0.075 ± 0.046
- logistic: n=12  accuracy 0.150 ± 0.109  balanced 0.177 ± 0.040  macro-F1 0.093 ± 0.057
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.260 ± 0.158  balanced 0.224 ± 0.066  macro-F1 0.150 ± 0.060
- logistic: n=12  accuracy 0.207 ± 0.105  balanced 0.243 ± 0.083  macro-F1 0.179 ± 0.050
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.297 ± 0.116  balanced 0.303 ± 0.192  macro-F1 0.271 ± 0.170
- logistic: n=2  accuracy 0.288 ± 0.110  balanced 0.301 ± 0.178  macro-F1 0.274 ± 0.169
- majority: n=2  accuracy 0.370 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.006

### ET+EEG

- temporal_cnn: n=2  accuracy 0.312 ± 0.094  balanced 0.309 ± 0.142  macro-F1 0.300 ± 0.126
- logistic: n=2  accuracy 0.352 ± 0.111  balanced 0.365 ± 0.198  macro-F1 0.344 ± 0.178
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.283 ± 0.101  balanced 0.283 ± 0.159  macro-F1 0.251 ± 0.144
- logistic: n=2  accuracy 0.301 ± 0.095  balanced 0.314 ± 0.170  macro-F1 0.286 ± 0.168
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.342 ± 0.132  balanced 0.314 ± 0.191  macro-F1 0.300 ± 0.198
- logistic: n=2  accuracy 0.367 ± 0.106  balanced 0.380 ± 0.191  macro-F1 0.358 ± 0.173
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## loso

### EEG

- temporal_cnn: n=12  accuracy 0.270 ± 0.197  balanced 0.168 ± 0.034  macro-F1 0.121 ± 0.047
- logistic: n=12  accuracy 0.192 ± 0.176  balanced 0.158 ± 0.036  macro-F1 0.100 ± 0.040
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.343 ± 0.228  balanced 0.163 ± 0.030  macro-F1 0.106 ± 0.035
- logistic: n=12  accuracy 0.145 ± 0.101  balanced 0.177 ± 0.023  macro-F1 0.077 ± 0.049
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.315 ± 0.180  balanced 0.168 ± 0.026  macro-F1 0.128 ± 0.035
- logistic: n=12  accuracy 0.190 ± 0.175  balanced 0.155 ± 0.034  macro-F1 0.098 ± 0.037
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.225 ± 0.148  balanced 0.166 ± 0.002  macro-F1 0.065 ± 0.041
- logistic: n=2  accuracy 0.232 ± 0.157  balanced 0.167 ± 0.000  macro-F1 0.061 ± 0.035
- majority: n=2  accuracy 0.369 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.007

### ET+EEG

- temporal_cnn: n=2  accuracy 0.151 ± 0.036  balanced 0.162 ± 0.013  macro-F1 0.083 ± 0.055
- logistic: n=2  accuracy 0.242 ± 0.144  balanced 0.181 ± 0.010  macro-F1 0.089 ± 0.022
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.228 ± 0.148  balanced 0.164 ± 0.004  macro-F1 0.060 ± 0.033
- logistic: n=2  accuracy 0.233 ± 0.155  balanced 0.166 ± 0.000  macro-F1 0.061 ± 0.034
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.133 ± 0.008  balanced 0.164 ± 0.012  macro-F1 0.055 ± 0.011
- logistic: n=2  accuracy 0.239 ± 0.142  balanced 0.178 ± 0.012  macro-F1 0.084 ± 0.018
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## Paired tests

Wilcoxon signed-rank across subjects. Accuracy is pulled toward the rest class, so the same contrasts are also reported on balanced accuracy. A row is written when at least six subjects are paired.

| metric | protocol | modality | contrast | n | mean_diff | statistic | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | 0.05208 | 23 | 0.2334 |
| accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | -0.2989 | 0 | 0.0004883 |
| accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.1244 | 2 | 0.005859 |
| accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | -0.2433 | 0 | 0.001953 |
| accuracy | loso | EEG | temporal_cnn − majority | 12 | -0.2886 | 0 | 0.0009766 |
| accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.2152 | 0 | 0.001953 |
| accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | -0.04529 | 27 | 0.6377 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | -0.01901 | 29 | 0.4697 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | 0.05725 | 10 | 0.021 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.0127 | 16 | 0.2754 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | 0.0008672 | 26 | 0.9219 |
| balanced_accuracy | loso | EEG | temporal_cnn − majority | 12 | 0.00142 | 17 | 0.3223 |
| balanced_accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.00375 | 14 | 0.1934 |
| balanced_accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | 0.0005527 | 26 | 0.9219 |

Seven contrasts are listed for each metric. A family-wise threshold of 0.05/7 = 0.0071 is the Bonferroni reference inside that metric. The ± values are the standard deviation across recordings.

## Robustness

Gaussian noise is added to the scaled test windows. A zeroed channel is replaced by the training mean.
A second session per subject is not in the released folders, so a cross-session split is not available.

| modality | condition | n | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |
| EEG+ECG | clean | 12 | 0.3148 | 0.1675 | 0.1276 |
| EEG+ECG | gaussian_0.25 | 12 | 0.1273 | 0.1616 | 0.07358 |
| EEG+ECG | gaussian_0.5 | 12 | 0.1165 | 0.1527 | 0.06389 |
| EEG+ECG | gaussian_1.0 | 12 | 0.1538 | 0.1632 | 0.07286 |
| EEG+ECG | gaussian_2.0 | 12 | 0.1895 | 0.1633 | 0.06997 |
| EEG+ECG | zero_ECG | 12 | 0.316 | 0.1674 | 0.1262 |
| EEG+ECG | zero_EEG | 12 | 0.4021 | 0.1633 | 0.1032 |
| fused | clean | 2 | 0.1331 | 0.1638 | 0.05545 |
| fused | gaussian_0.25 | 2 | 0.1333 | 0.1658 | 0.05266 |
| fused | gaussian_0.5 | 2 | 0.1315 | 0.1655 | 0.05042 |
| fused | gaussian_1.0 | 2 | 0.1306 | 0.166 | 0.0484 |
| fused | gaussian_2.0 | 2 | 0.1285 | 0.167 | 0.04948 |
| fused | zero_ET | 2 | 0.1778 | 0.2286 | 0.1256 |
| fused | zero_EEG | 2 | 0.1441 | 0.1688 | 0.05845 |
| fused | zero_ECG | 2 | 0.1324 | 0.1633 | 0.05495 |
