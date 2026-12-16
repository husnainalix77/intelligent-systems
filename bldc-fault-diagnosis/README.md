# BLDC Motor Fault Diagnosis: MLP vs LSTM vs Transformer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/husnainalix77/intelligent-systems/blob/main/bldc-fault-diagnosis/BLDC_Fault_Diagnosis_MLP_LSTM_Transformer.ipynb)

A controlled comparison of three deep-learning architectures for classifying multichannel sensor sequences of a brushless DC (BLDC) motor into **healthy**, **mechanical fault** and **electrical fault**. The study uses a synthetic benchmark, three random seeds per model, and reports accuracy, class-wise metrics, training time and Transformer attention maps.

> **Execution environment.** The notebook was developed and run on **Google Colab** with a **Tesla T4 GPU**. All results in this repository come from that run.

## Contents
1. [Problem](#problem)
2. [Dataset](#dataset)
3. [Models](#models)
4. [Training and evaluation protocol](#training-and-evaluation-protocol)
5. [Results](#results)
6. [Attention analysis](#attention-analysis)
7. [Interpretation and limitations](#interpretation-and-limitations)
8. [Repository contents](#repository-contents)
9. [How to run](#how-to-run)

## Problem
Each observation is a window of **128 time steps (100 Hz)** with **4 channels**: front vibration envelope, rear vibration envelope, current deviation and speed deviation. The class is determined by the *temporal relationship* between events in different channels, not by any single sample. A model must therefore relate events that are tens of time steps apart.

## Dataset
The data are produced by a deterministic generator (seed `20261213`) inside the notebook. **The dataset is synthetic.** It is a controlled teaching benchmark and not a validated physical model of a motor.

- **Labelling rule.** A fault is present when a source event precedes the speed event by **28 to 55 time steps**.
  - *Mechanical fault:* a vibration event (front or rear) precedes the speed event by that lag.
  - *Electrical fault:* a current event precedes the speed event by that lag.
  - *Healthy:* no source event falls in that lag window.
- Additional distractor events, per-session noise, bias and drift are added, so the class cannot be read from a single snapshot.
- **Size.** 900 sessions (300 per class) × 8 windows = **7,200 sequences**.
- **Splits are made by session**, so no recording session appears in more than one split.

| Split | Sessions | Sequences | Per class |
|---|---|---|---|
| Train | 630 | 5,040 | 1,680 |
| Validation | 135 | 1,080 | 360 |
| Test | 135 | 1,080 | 360 |

![Synthetic sensor examples](results/figures/figure1_sensor_examples.png)

*Figure 1. Two example sequences per class, all four channels.*

## Models
| Model | Architecture | Trainable parameters |
|---|---|---|
| **Flattened MLP** | Flatten (128 × 4 = 512) → 128 → 64 → 3, ReLU, dropout 0.25 / 0.15. Sees fixed input positions only. | 74,115 |
| **LSTM** | 2 layers, hidden size 64, dropout 0.10. The final hidden state is classified. | 51,395 |
| **Transformer encoder** | Linear embedding to 64 dimensions, sinusoidal positional encoding, 2 pre-norm encoder blocks (4 heads, feed-forward size 128, GELU, dropout 0.10), full bidirectional attention, mean pooling, linear classifier. | 67,587 |

## Training and evaluation protocol
| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Learning-rate schedule | OneCycle with 15 % warm-up |
| Peak learning rate | Transformer 3e-3, LSTM 5e-3, MLP 1e-3 |
| Batch size | 64 |
| Epochs | Transformer 40, LSTM 100, **MLP 14** |
| Gradient clipping | 1.0 |
| Augmentation (training only) | Front/rear vibration channel swap, and independent sign flip of the current and speed channels. Both are label-preserving. |
| Checkpoint | Lowest validation loss is restored before testing |
| Normalisation | Per-channel mean and standard deviation from the **training split only** |
| Seeds | 17, 29, 41 (mean and sample standard deviation reported) |

Metrics: accuracy, macro precision, macro recall, macro-F1, class-wise precision / recall / F1, parameter count and wall-clock training time.

## Results
Test set, mean ± standard deviation over 3 seeds. Hardware: Google Colab, Tesla T4.

| Metric | MLP | LSTM | Transformer |
|---|---|---|---|
| Test accuracy | 0.778 ± 0.005 | 0.964 ± 0.005 | **0.972 ± 0.010** |
| Macro precision | 0.793 ± 0.003 | 0.964 ± 0.005 | **0.972 ± 0.010** |
| Macro recall | 0.778 ± 0.005 | 0.964 ± 0.005 | **0.972 ± 0.010** |
| Macro-F1 | 0.776 ± 0.004 | 0.964 ± 0.005 | **0.972 ± 0.010** |
| Trainable parameters | 74,115 | 51,395 | 67,587 |
| Training time (s) | 4.1 ± 0.4 | 39.3 ± 1.5 | 29.8 ± 0.3 |
| Seconds per epoch | 0.30 | 0.39 | 0.74 |
| Epochs trained | 14 | 100 | 40 |

![Model comparison](results/figures/figure4_model_comparison.png)

*Figure 2. Model comparison (mean ± standard deviation over seeds).*

![Learning curves](results/figures/figure2_learning_curves.png)

*Figure 3. Learning curves. Solid lines: training loss. Dashed lines: validation loss.*

![Confusion matrices](results/figures/figure3_confusion_matrices.png)

*Figure 4. Test confusion matrices (seed 17).*

Class-wise F1 (mean over seeds):

| Class | MLP | LSTM | Transformer |
|---|---|---|---|
| Healthy | 0.760 | 0.946 | 0.959 |
| Mechanical fault | 0.772 | 0.966 | 0.973 |
| Electrical fault | 0.798 | 0.980 | 0.983 |

The complete tables, including per-seed and per-class values, are in [`results/tables/`](results/tables/).

## Attention analysis
For one correctly and one incorrectly classified test sequence, the trained Transformer (seed 17) is reloaded and its attention weights are extracted. Each weight tensor has shape `[heads, query step, key step]`, and every row sums to 1.

| Correct example | Incorrect example |
|---|---|
| ![Layer 1, correct](results/figures/transformer_seed17_attention_correct_layer_1.png) | ![Layer 1, incorrect](results/figures/transformer_seed17_attention_incorrect_layer_1.png) |

Layer 2 maps are in [`results/figures/`](results/figures/). Attention weights show where information is exchanged, not proof of what caused a classification.

## Interpretation and limitations
- **Recurrent and attention models clearly outperform the flattened MLP** on this task (about 96 to 97 % against 78 %). This is consistent with the task design, in which the label depends on a lag between events whose absolute positions vary.
- **The MLP result is a short-budget baseline, not its ceiling.** It was trained for 14 epochs, against 40 for the Transformer and 100 for the LSTM, and its training loss was still high (about 0.55) at the end, so it is underfitting. The gap to the other models therefore mixes the effect of the architecture with the effect of the smaller training budget. A longer-trained MLP was not evaluated.
- **The Transformer and LSTM are close.** The Transformer's mean accuracy is 0.8 percentage points higher, which is within about one standard deviation over three seeds, so this experiment does not establish a difference between them.
- **Training times are not equal-budget.** The LSTM ran for 100 epochs and the Transformer for 40. Per epoch, the Transformer is slower (0.74 s against 0.39 s).
- **Tuned on validation data.** The schedule, augmentation and epoch counts were chosen using the validation split of this dataset, and the test split comes from the same generator.
- **Synthetic data.** The accuracies should not be taken as expected performance on real motors, which add noise sources, drift and operating conditions that the generator does not model.
- **Three seeds** give only a rough estimate of run-to-run variation.
- The no-positional-encoding ablation is implemented in the code (`RUN_EXPERIMENT_A`) but was **not run** for these results.

## Repository contents
```
bldc-fault-diagnosis/
├── BLDC_Fault_Diagnosis_MLP_LSTM_Transformer.ipynb   # full experiment (run on Google Colab, T4 GPU)
├── requirements.txt
├── README.md
└── results/
    ├── figures/    # sensor examples, learning curves, confusion matrices, comparison, attention maps
    └── tables/     # results_table.md, benchmark_results.csv, benchmark_summary.json,
                    # per_class_results.csv, dataset_verification.json
```
The notebook writes the dataset generator and the training script to disk (`%%writefile`), so they can also be used as stand-alone scripts. Trained model checkpoints are not stored in the repository; re-running the notebook recreates them.

## How to run
**Google Colab (recommended).**
1. Click the *Open in Colab* badge at the top.
2. Select *Runtime → Change runtime type → T4 GPU*.
3. Select *Runtime → Run all*. All three models and three seeds train in roughly four minutes of total training time on a T4.

**Locally.**
```bash
pip install -r requirements.txt
jupyter notebook BLDC_Fault_Diagnosis_MLP_LSTM_Transformer.ipynb
```
A GPU is recommended, but the notebook also runs on a CPU, only more slowly. Results are written to `bldc_model_results/` and can be exported as `results.zip` by the last cell.

**Reported run environment** (printed by the notebook): Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, PyTorch 2.14.1 (CUDA 13.0), Matplotlib 3.10.0, Tesla T4.
