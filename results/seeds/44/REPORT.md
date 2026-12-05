# Time-window results

Unit of analysis: one non-overlapping 128-step window from inside a task block.
Validation is the tail of the training blocks. The test block region is never used to stop training.
Channel scaling is fit on the training windows only.
The same temporal network is used for every modality. The logistic model sees only the mean and standard deviation of each window.

## within_block

### EEG

- temporal_cnn: n=12  accuracy 0.238 ± 0.109  balanced 0.226 ± 0.061  macro-F1 0.145 ± 0.040
- logistic: n=12  accuracy 0.208 ± 0.105  balanced 0.240 ± 0.081  macro-F1 0.178 ± 0.053
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.265 ± 0.223  balanced 0.170 ± 0.019  macro-F1 0.079 ± 0.034
- logistic: n=12  accuracy 0.150 ± 0.109  balanced 0.177 ± 0.040  macro-F1 0.093 ± 0.057
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.242 ± 0.118  balanced 0.219 ± 0.061  macro-F1 0.149 ± 0.045
- logistic: n=12  accuracy 0.207 ± 0.105  balanced 0.243 ± 0.083  macro-F1 0.179 ± 0.050
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.290 ± 0.080  balanced 0.291 ± 0.127  macro-F1 0.280 ± 0.134
- logistic: n=2  accuracy 0.288 ± 0.110  balanced 0.301 ± 0.178  macro-F1 0.274 ± 0.169
- majority: n=2  accuracy 0.370 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.006

### ET+EEG

- temporal_cnn: n=2  accuracy 0.361 ± 0.128  balanced 0.351 ± 0.225  macro-F1 0.337 ± 0.220
- logistic: n=2  accuracy 0.352 ± 0.111  balanced 0.365 ± 0.198  macro-F1 0.344 ± 0.178
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.272 ± 0.029  balanced 0.249 ± 0.116  macro-F1 0.230 ± 0.110
- logistic: n=2  accuracy 0.301 ± 0.095  balanced 0.314 ± 0.170  macro-F1 0.286 ± 0.168
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.347 ± 0.125  balanced 0.336 ± 0.200  macro-F1 0.335 ± 0.198
- logistic: n=2  accuracy 0.367 ± 0.107  balanced 0.381 ± 0.192  macro-F1 0.359 ± 0.174
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## loso

### EEG

- temporal_cnn: n=12  accuracy 0.286 ± 0.170  balanced 0.175 ± 0.029  macro-F1 0.132 ± 0.042
- logistic: n=12  accuracy 0.192 ± 0.176  balanced 0.158 ± 0.035  macro-F1 0.100 ± 0.040
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ECG

- temporal_cnn: n=12  accuracy 0.320 ± 0.249  balanced 0.149 ± 0.038  macro-F1 0.104 ± 0.045
- logistic: n=12  accuracy 0.145 ± 0.101  balanced 0.177 ± 0.023  macro-F1 0.077 ± 0.049
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.321 ± 0.169  balanced 0.181 ± 0.024  macro-F1 0.135 ± 0.025
- logistic: n=12  accuracy 0.191 ± 0.176  balanced 0.155 ± 0.035  macro-F1 0.098 ± 0.037
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167 ± 0.000  macro-F1 0.118 ± 0.019

### ET

- temporal_cnn: n=2  accuracy 0.221 ± 0.141  balanced 0.163 ± 0.005  macro-F1 0.064 ± 0.039
- logistic: n=2  accuracy 0.232 ± 0.157  balanced 0.167 ± 0.000  macro-F1 0.061 ± 0.035
- majority: n=2  accuracy 0.369 ± 0.037  balanced 0.167 ± 0.000  macro-F1 0.090 ± 0.007

### ET+EEG

- temporal_cnn: n=2  accuracy 0.170 ± 0.060  balanced 0.170 ± 0.006  macro-F1 0.075 ± 0.036
- logistic: n=2  accuracy 0.242 ± 0.144  balanced 0.181 ± 0.010  macro-F1 0.089 ± 0.022
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### ET+ECG

- temporal_cnn: n=2  accuracy 0.232 ± 0.152  balanced 0.171 ± 0.005  macro-F1 0.072 ± 0.048
- logistic: n=2  accuracy 0.233 ± 0.155  balanced 0.166 ± 0.000  macro-F1 0.061 ± 0.034
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

### fused

- temporal_cnn: n=2  accuracy 0.201 ± 0.107  balanced 0.176 ± 0.007  macro-F1 0.080 ± 0.051
- logistic: n=2  accuracy 0.239 ± 0.142  balanced 0.178 ± 0.012  macro-F1 0.084 ± 0.018
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167 ± 0.000  macro-F1 0.089 ± 0.005

## Paired tests

Wilcoxon signed-rank across subjects. Accuracy is pulled toward the rest class, so the same contrasts are also reported on balanced accuracy. A row is written when at least six subjects are paired.

| metric | protocol | modality | contrast | n | mean_diff | statistic | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | 0.03405 | 24 | 0.2661 |
| accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | -0.3169 | 0 | 0.0004883 |
| accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.1305 | 0 | 0.001953 |
| accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | -0.2369 | 0 | 0.001953 |
| accuracy | loso | EEG | temporal_cnn − majority | 12 | -0.2721 | 0 | 0.0009766 |
| accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.2382 | 0 | 0.0009766 |
| accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | -0.03522 | 20 | 0.2783 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | -0.02362 | 27 | 0.3804 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | 0.05264 | 8 | 0.01221 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.02635 | 10 | 0.08398 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | 0.01461 | 9 | 0.06445 |
| balanced_accuracy | loso | EEG | temporal_cnn − majority | 12 | 0.008209 | 17 | 0.3223 |
| balanced_accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.018 | 16 | 0.2754 |
| balanced_accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | -0.006399 | 24 | 0.7695 |

Seven contrasts are listed for each metric. A family-wise threshold of 0.05/7 = 0.0071 is the Bonferroni reference inside that metric. The ± values are the standard deviation across recordings.

## Robustness

Gaussian noise is added to the scaled test windows. A zeroed channel is replaced by the training mean.
A second session per subject is not in the released folders, so a cross-session split is not available.
When a three-seed file is present, recording_sd is the spread across recordings and seed_sd is the spread of the three seed-level means.

| modality | condition | n | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |
| EEG+ECG | clean | 12 | 0.3213 | 0.1813 | 0.1348 |
| EEG+ECG | gaussian_0.25 | 12 | 0.142 | 0.1607 | 0.07287 |
| EEG+ECG | gaussian_0.5 | 12 | 0.1116 | 0.1607 | 0.06002 |
| EEG+ECG | gaussian_1.0 | 12 | 0.1093 | 0.1513 | 0.06209 |
| EEG+ECG | gaussian_2.0 | 12 | 0.1204 | 0.1635 | 0.0606 |
| EEG+ECG | zero_ECG | 12 | 0.3209 | 0.1823 | 0.1346 |
| EEG+ECG | zero_EEG | 12 | 0.4314 | 0.1644 | 0.1037 |
| fused | clean | 2 | 0.2012 | 0.1756 | 0.07994 |
| fused | gaussian_0.25 | 2 | 0.1968 | 0.1742 | 0.0783 |
| fused | gaussian_0.5 | 2 | 0.1882 | 0.1722 | 0.07545 |
| fused | gaussian_1.0 | 2 | 0.1561 | 0.1673 | 0.06477 |
| fused | gaussian_2.0 | 2 | 0.1309 | 0.1703 | 0.04508 |
| fused | zero_ET | 2 | 0.146 | 0.1904 | 0.08275 |
| fused | zero_EEG | 2 | 0.2174 | 0.1687 | 0.07258 |
| fused | zero_ECG | 2 | 0.2019 | 0.1759 | 0.08021 |
