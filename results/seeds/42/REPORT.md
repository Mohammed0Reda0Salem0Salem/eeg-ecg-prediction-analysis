# Time-window results

Unit of analysis: one non-overlapping 128-step window from inside a task block.
Validation is the tail of the training blocks. The test block region is never used to stop training.
Channel scaling is fit on the training windows only.
The same temporal network is used for every modality. The logistic model sees only the mean and standard deviation of each window.

## within_block

### EEG

- temporal_cnn: n=12  accuracy 0.197 ± 0.113  balanced 0.218  macro-F1 0.135
- logistic: n=12  accuracy 0.208 ± 0.105  balanced 0.240  macro-F1 0.178
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### ECG

- temporal_cnn: n=12  accuracy 0.261 ± 0.237  balanced 0.171  macro-F1 0.075
- logistic: n=12  accuracy 0.150 ± 0.109  balanced 0.177  macro-F1 0.093
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.190 ± 0.119  balanced 0.217  macro-F1 0.134
- logistic: n=12  accuracy 0.207 ± 0.105  balanced 0.243  macro-F1 0.179
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### ET

- temporal_cnn: n=2  accuracy 0.337 ± 0.119  balanced 0.370  macro-F1 0.331
- logistic: n=2  accuracy 0.288 ± 0.110  balanced 0.301  macro-F1 0.274
- majority: n=2  accuracy 0.370 ± 0.037  balanced 0.167  macro-F1 0.090

### ET+EEG

- temporal_cnn: n=2  accuracy 0.376 ± 0.172  balanced 0.384  macro-F1 0.364
- logistic: n=2  accuracy 0.352 ± 0.111  balanced 0.365  macro-F1 0.344
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167  macro-F1 0.089

### ET+ECG

- temporal_cnn: n=2  accuracy 0.336 ± 0.104  balanced 0.345  macro-F1 0.313
- logistic: n=2  accuracy 0.301 ± 0.095  balanced 0.314  macro-F1 0.286
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167  macro-F1 0.089

### fused

- temporal_cnn: n=2  accuracy 0.393 ± 0.224  balanced 0.410  macro-F1 0.382
- logistic: n=2  accuracy 0.367 ± 0.107  balanced 0.381  macro-F1 0.359
- majority: n=2  accuracy 0.365 ± 0.029  balanced 0.167  macro-F1 0.089

## loso

### EEG

- temporal_cnn: n=12  accuracy 0.231 ± 0.145  balanced 0.180  macro-F1 0.120
- logistic: n=12  accuracy 0.192 ± 0.176  balanced 0.158  macro-F1 0.100
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### ECG

- temporal_cnn: n=12  accuracy 0.333 ± 0.246  balanced 0.161  macro-F1 0.105
- logistic: n=12  accuracy 0.145 ± 0.101  balanced 0.177  macro-F1 0.077
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### EEG+ECG

- temporal_cnn: n=12  accuracy 0.223 ± 0.137  balanced 0.170  macro-F1 0.112
- logistic: n=12  accuracy 0.191 ± 0.176  balanced 0.155  macro-F1 0.098
- majority: n=12  accuracy 0.558 ± 0.133  balanced 0.167  macro-F1 0.118

### ET

- temporal_cnn: n=2  accuracy 0.214 ± 0.132  balanced 0.159  macro-F1 0.060
- logistic: n=2  accuracy 0.232 ± 0.157  balanced 0.167  macro-F1 0.061
- majority: n=2  accuracy 0.369 ± 0.037  balanced 0.167  macro-F1 0.090

### ET+EEG

- temporal_cnn: n=2  accuracy 0.219 ± 0.131  balanced 0.170  macro-F1 0.078
- logistic: n=2  accuracy 0.242 ± 0.144  balanced 0.181  macro-F1 0.089
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167  macro-F1 0.089

### ET+ECG

- temporal_cnn: n=2  accuracy 0.217 ± 0.133  balanced 0.166  macro-F1 0.070
- logistic: n=2  accuracy 0.233 ± 0.155  balanced 0.166  macro-F1 0.061
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167  macro-F1 0.089

### fused

- temporal_cnn: n=2  accuracy 0.207 ± 0.118  balanced 0.171  macro-F1 0.077
- logistic: n=2  accuracy 0.239 ± 0.142  balanced 0.178  macro-F1 0.084
- majority: n=2  accuracy 0.364 ± 0.030  balanced 0.167  macro-F1 0.089

## Paired tests

Wilcoxon signed-rank across subjects. Accuracy is pulled toward the rest class, so the same contrasts are also reported on balanced accuracy. A row is written when at least six subjects are paired.

| metric | protocol | modality | contrast | n | mean_diff | statistic | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | -0.01721 | 32 | 0.6221 |
| accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | -0.3681 | 0 | 0.0004883 |
| accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.03232 | 20 | 0.2783 |
| accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | -0.3351 | 0 | 0.0009766 |
| accuracy | loso | EEG | temporal_cnn − majority | 12 | -0.3267 | 0 | 0.0009766 |
| accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.225 | 0 | 0.0009766 |
| accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | 0.008418 | 38 | 0.9697 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − logistic | 12 | -0.02629 | 25 | 0.3013 |
| balanced_accuracy | within_block | EEG+ECG | temporal_cnn − majority | 12 | 0.04998 | 8 | 0.01221 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − logistic | 12 | 0.01538 | 21 | 0.5566 |
| balanced_accuracy | loso | EEG+ECG | temporal_cnn − majority | 12 | 0.003631 | 26 | 0.9219 |
| balanced_accuracy | loso | EEG | temporal_cnn − majority | 12 | 0.0129 | 22 | 0.625 |
| balanced_accuracy | loso | ECG | temporal_cnn − majority | 12 | -0.005701 | 14 | 0.1934 |
| balanced_accuracy | loso | EEG vs EEG+ECG | EEG temporal_cnn − EEG+ECG temporal_cnn | 12 | 0.009271 | 18 | 0.375 |

Seven contrasts are listed for each metric. A family-wise threshold of 0.05/7 = 0.0071 is the Bonferroni reference inside that metric.

## Robustness

Gaussian noise is added to the scaled test windows. A zeroed channel is replaced by the training mean.
A second session per subject is not in the released folders, so a cross-session split is not available.

| modality | condition | n | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |
| EEG+ECG | clean | 12 | 0.2231 | 0.1703 | 0.1118 |
| EEG+ECG | gaussian_0.25 | 12 | 0.1422 | 0.1626 | 0.08022 |
| EEG+ECG | gaussian_0.5 | 12 | 0.08852 | 0.1576 | 0.0554 |
| EEG+ECG | gaussian_1.0 | 12 | 0.1046 | 0.1652 | 0.06694 |
| EEG+ECG | gaussian_2.0 | 12 | 0.09937 | 0.1642 | 0.05659 |
| EEG+ECG | zero_ECG | 12 | 0.2228 | 0.1711 | 0.1115 |
| EEG+ECG | zero_EEG | 12 | 0.2916 | 0.1682 | 0.08138 |
| fused | clean | 2 | 0.207 | 0.1706 | 0.07681 |
| fused | gaussian_0.25 | 2 | 0.2078 | 0.1708 | 0.07701 |
| fused | gaussian_0.5 | 2 | 0.2087 | 0.1714 | 0.07748 |
| fused | gaussian_1.0 | 2 | 0.2067 | 0.1717 | 0.07755 |
| fused | gaussian_2.0 | 2 | 0.17 | 0.1661 | 0.06723 |
| fused | zero_ET | 2 | 0.1461 | 0.1912 | 0.09826 |
| fused | zero_EEG | 2 | 0.2181 | 0.1625 | 0.06504 |
| fused | zero_ECG | 2 | 0.2058 | 0.1693 | 0.07584 |
