| Metric | MLP | LSTM | Transformer |
|---|---|---|---|
| Test accuracy | 0.7778 +- 0.0048 | 0.9639 +- 0.0049 | 0.9719 +- 0.0096 |
| Macro precision | 0.7929 +- 0.0027 | 0.9641 +- 0.0046 | 0.9720 +- 0.0096 |
| Macro recall | 0.7778 +- 0.0048 | 0.9639 +- 0.0049 | 0.9719 +- 0.0096 |
| Macro-F1 | 0.7764 +- 0.0044 | 0.9639 +- 0.0048 | 0.9718 +- 0.0098 |
| Trainable parameters | 74115 +- 0 | 51395 +- 0 | 67587 +- 0 |
| Training time (s) | 4.13 +- 0.42 | 39.29 +- 1.46 | 29.78 +- 0.28 |
| Seconds / epoch | 0.30 +- 0.03 | 0.39 +- 0.01 | 0.74 +- 0.01 |
| Best validation epoch | 14 +- 0 | 71 +- 8 | 37 +- 2 |

Early-stopping outcome per run:
- MLP seed 17: reached max epochs (14) after 14 epochs (best epoch 14)
- MLP seed 29: reached max epochs (14) after 14 epochs (best epoch 14)
- MLP seed 41: reached max epochs (14) after 14 epochs (best epoch 14)
- LSTM seed 17: reached max epochs (100) after 100 epochs (best epoch 62)
- LSTM seed 29: reached max epochs (100) after 100 epochs (best epoch 74)
- LSTM seed 41: reached max epochs (100) after 100 epochs (best epoch 78)
- Transformer seed 17: reached max epochs (40) after 40 epochs (best epoch 39)
- Transformer seed 29: reached max epochs (40) after 40 epochs (best epoch 38)
- Transformer seed 41: reached max epochs (40) after 40 epochs (best epoch 35)

Class-wise test metrics (mean +- std over seeds):
| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| MLP | HEALTHY | 0.9010 +- 0.0087 | 0.6565 +- 0.0058 | 0.7595 +- 0.0039 |
| MLP | MECHANICAL_FAULT | 0.7462 +- 0.0092 | 0.8000 +- 0.0073 | 0.7721 +- 0.0028 |
| MLP | ELECTRICAL_FAULT | 0.7315 +- 0.0157 | 0.8769 +- 0.0163 | 0.7975 +- 0.0127 |
| LSTM | HEALTHY | 0.9474 +- 0.0178 | 0.9454 +- 0.0042 | 0.9463 +- 0.0070 |
| LSTM | MECHANICAL_FAULT | 0.9598 +- 0.0011 | 0.9722 +- 0.0096 | 0.9659 +- 0.0042 |
| LSTM | ELECTRICAL_FAULT | 0.9850 +- 0.0041 | 0.9741 +- 0.0089 | 0.9795 +- 0.0036 |
| Transformer | HEALTHY | 0.9688 +- 0.0030 | 0.9500 +- 0.0274 | 0.9592 +- 0.0149 |
| Transformer | MECHANICAL_FAULT | 0.9671 +- 0.0150 | 0.9787 +- 0.0085 | 0.9729 +- 0.0118 |
| Transformer | ELECTRICAL_FAULT | 0.9800 +- 0.0131 | 0.9870 +- 0.0070 | 0.9834 +- 0.0040 |