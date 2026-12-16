# Quadcopter Maneuver Recognition with an LSTM

Classifying a two-second history of quadcopter measurements into one of five maneuver patterns, and testing whether a model that sees the **whole sequence** (LSTM, or an MLP on the flattened sequence) beats one that sees only the **current observation**. The notebook also documents, step by step and on validation data only, how the accuracy was raised from the lab specification to nearly 100 %.

## Contents
1. [Problem](#problem)
2. [Data](#data)
3. [Models](#models)
4. [Training and evaluation protocol](#training-and-evaluation-protocol)
5. [Results](#results)
6. [Figures](#figures)
7. [Limitations](#limitations)
8. [Repository contents](#repository-contents)
9. [How to run](#how-to-run)

## Problem
Each example is a window of **20 time steps (2 s at 10 Hz)** with **12 signals**: position (`x, y, z`), velocity (`vx, vy, vz`), attitude (`roll, pitch, yaw`) and body rates (`p, q, r`). The target is one of five maneuvers: `STRAIGHT`, `TURN_ENTRY`, `STEADY_TURN`, `TURN_EXIT` and `S_TURN`. A single time step cannot separate, for example, the entry into a turn from its exit; the answer lies in how the signals change over time.

## Data
The supplied dataset is **synthetic** (simplified planar, coordinated-turn kinematics). It is included in [`data/`](data/) with the instructor's permission; see [`data/README.md`](data/README.md) for the full column description.

- **40 flights**, each 112.5 s long, cut into **1,800 non-overlapping windows** (45 per flight, 9 per class).
- **Flight-level split, used exactly as supplied:** 28 training, 6 validation and 6 test flights. No window of a test flight is ever seen in training, and individual windows are never split at random.
- All eight metadata columns are excluded from the model inputs. Inputs are standardised with the **training data only**.

| Split | Flights | Windows | Per class |
|---|---|---|---|
| Train | 28 | 1,260 | 252 |
| Validation | 6 | 270 | 54 |
| Test | 6 | 270 | 54 |

![Sequence examples](images/01_sequence_examples.png)

*Roll and yaw rate for one example window of each class.*

## Models
| Model | Input | Architecture | Parameters |
|---|---|---|---|
| **MLP, current observation** (baseline) | Newest time step only, 12 values | 12 → 32 → 5 | 581 |
| **LSTM** (lab specification) | Full sequence, 20 × 12 | 1 layer, 32 hidden units, linear head | 6,053 |
| **Flattened MLP** (extension) | Full sequence flattened, 240 values | 240 → 64 → 32 → 5 | 17,669 |
| **LSTM, improved** | 20 × 4: `roll`, `r` and their step-to-step changes | 1 layer, 32 hidden units | 5,029 |
| **Flattened MLP, improved** | 20 × 2 flattened: `roll`, `r` | 40 → 64 → 32 → 5 | 4,869 |

All models output raw logits and are trained with cross-entropy loss. The LSTM classifies its output at the final time step, starting from a zero hidden state for every sequence.

## Training and evaluation protocol
| Setting | Lab specification | Improved recipe |
|---|---|---|
| Optimizer | Adam, batch size 64 | Adam, batch size 64 |
| Learning rate | 1e-3 | 3e-3 |
| Epoch limit | 30 | 60 |
| Early stopping | Patience 4 on validation loss, best checkpoint restored | Same |
| Inputs | All 12 signals | `roll` and `r` (LSTM also receives their step-to-step changes) |
| Hardware | CPU, one thread | CPU, one thread |

- Fixed random seeds; every model is rebuilt from its own seed.
- Error bars are the **standard deviation over 5 seeds** (42 to 46).
- Every design decision (learning rate, epoch cap, input signals) was made on **validation** data. The test set is used once per trained model for the final report.
- The notebook ends with a checklist of 22 automatic assertions on shapes, split integrity, scaler fitting, stopping rules and device, and all of them pass.

## Results
Test set: 270 windows from 6 unseen flights, mean ± standard deviation over 5 seeds.

| Model | Lab specification | Improved |
|---|---|---|
| MLP, current observation only | 40.1 % ± 0.3 | (not changed) |
| LSTM | 91.0 % ± 3.0 | **99.6 % ± 0.3** |
| Flattened MLP | 98.3 % ± 0.2 | **100.0 %** (every seed) |

Macro-F1 follows accuracy closely (for example 0.910 for the lab-spec LSTM and 0.996 for the improved LSTM). A single run of the lab-spec LSTM (seed 42) reached 94.4 %, which is above its 5-seed mean, so one run overstates how well it performs on average.

**Per-class test recall (mean ± std over 5 seeds):**

| Class | MLP, current obs. | LSTM, lab spec | LSTM, improved | Flat MLP, lab spec | Flat MLP, improved |
|---|---|---|---|---|---|
| STRAIGHT | 100.0 % | 99.3 % ± 1.7 | 100.0 % | 100.0 % | 100.0 % |
| TURN_ENTRY | 30.4 % ± 5.9 | 96.7 % ± 1.5 | 100.0 % | 97.4 % ± 1.7 | 100.0 % |
| STEADY_TURN | 24.8 % ± 5.5 | 78.5 % ± 12.3 | 98.9 % ± 1.7 | 98.1 % ± 1.3 | 100.0 % |
| TURN_EXIT | 26.7 % ± 6.6 | 81.5 % ± 10.3 | 98.9 % ± 1.0 | 95.9 % ± 1.5 | 100.0 % |
| S_TURN | 18.5 % ± 2.3 | 99.3 % ± 1.7 | 100.0 % | 100.0 % | 100.0 % |

**What improved the accuracy** (validation accuracy, mean ± std over 5 seeds, one change added at a time):

| Step | LSTM | Flattened MLP |
|---|---|---|
| 0. Lab specification (all 12 signals, lr 1e-3, up to 30 epochs) | 91.4 % ± 3.8 | 97.3 % ± 0.6 |
| 1. + lr 3e-3, up to 60 epochs | 96.1 % ± 0.4 | 97.5 % ± 0.3 |
| 2. + keep only `roll` and `r` | 93.3 % ± 6.0 | 100.0 % ± 0.0 |
| 3. + step-to-step changes of `roll` and `r` | 99.8 % ± 0.2 | 99.7 % ± 0.2 |

**Observations**
- **Sequence information is what matters.** The current-observation MLP reaches 40 %. It classifies `STRAIGHT` correctly but reaches only 18 % to 30 % recall on the four turn-related classes, whereas the two sequence models are far better.
- **The flattened MLP matches or beats the LSTM on this task.** It is more accurate than the lab-spec LSTM (98.3 % against 91.0 %) and is more stable from seed to seed (std 0.2 against 3.0 points). The experiment therefore shows that *seeing the sequence* helps, and it does not show an advantage of recurrence over a plain MLP.
- **The lab-spec LSTM is unstable and capped.** In the reported seed-42 run its best epoch was the last allowed epoch (30), so it was still improving when training stopped. A higher learning rate and a longer limit raised its validation accuracy from 91.4 % to 96.1 %.
- **Most of the lab-spec LSTM's errors are `STEADY_TURN` and `TURN_EXIT`** (78.5 % and 81.5 % recall), which differ from each other mainly in how fast roll and yaw rate change.
- **Why the signal choice helped.** Position, heading and world-frame velocity differ from flight to flight (for example, the standardised mean of `y` is about −0.6 and of `yaw` about −0.8 on the validation and test flights), so they let a model memorise training flights without describing the maneuver. The LSTM with only `roll` and `r` was unstable (± 6.0) until it was given the step-to-step change, which exposes the slope that separates entry, steady turn and exit.
- **Model size and time.** Every model trains in seconds on a CPU (0.6 s for the baseline MLP, 1.7 s for the LSTM and 0.6 s for the flattened MLP in the 5-seed lab-spec runs). The LSTM memory-size sweep (validation, single seed) shows accuracy rising with the number of hidden units, from 34 % at 4 units to 94 % at 32 and 97 % at 128, with 128 units taking about three times as long to train as 32 units.

## Figures
| | |
|---|---|
| ![LSTM training history](images/02_lstm_training_history.png) | ![LSTM confusion matrix](images/03_lstm_confusion_matrix.png) |
| *LSTM training and validation history.* | *LSTM confusion matrix on the test flights (seed 42).* |
| ![MLP vs LSTM](images/04_mlp_vs_lstm_accuracy.png) | ![Training time](images/05_training_time.png) |
| *Test accuracy and macro-F1, mean ± std over 5 seeds.* | *Where the training time goes.* |

![Size sweeps](images/06_size_sweeps.png)

*Validation results of the LSTM memory-size sweep and the flattened-MLP layout sweep (single seed).*

![Improvement ablation](images/07_improvement_ablation.png)

*Validation accuracy as each change of the improved recipe is added.*

![Lab specification versus improved](images/08_lab_spec_vs_improved.png)

*Test accuracy of the lab-spec and improved models, with error bars over 5 seeds.*

| | |
|---|---|
| ![Improved LSTM confusion matrix](images/09_confusion_improved_lstm.png) | ![Improved flattened MLP confusion matrix](images/10_confusion_improved_flat_mlp.png) |
| *Improved LSTM (seed 42).* | *Improved flattened MLP (seed 42).* |

![Per-class accuracy](images/11_per_class_accuracy.png)

*Per-class test accuracy of every model.*

![Test flight timeline](images/12_test_flight_timeline.png)

*True and predicted maneuver for every window of the six test flights (lab-spec LSTM, seed 42). Crosses mark errors.*

## Limitations
- **Synthetic data.** The windows come from simplified kinematics, so these results do not show that the same models would work on a real quadcopter.
- **Small test set.** There are 6 test flights and 270 windows, so one wrong window is 0.37 percentage points. "99.6 %" means roughly one wrong window, and differences of a point or two between models are not meaningful.
- **The improved recipe goes beyond the lab specification.** Choosing `roll` and `r` uses knowledge of what defines the classes, which is feature design and not part of the 12-input task. For this reason the lab-spec numbers are always reported next to the improved ones.
- **Validation is saturated.** The improved flattened MLP already reaches 100 % on the validation flights, so validation data cannot rank the later variants.
- **One label per window.** The models do not estimate the quadcopter's state and are not a controller or a flight-dynamics model.
- **Version dependence.** Different library versions or batching orders can change scores by a few points.

## Repository contents
```
quadcopter-lstm-maneuver-recognition/
├── quadcopter_lstm_maneuver_recognition.ipynb   # full experiment with saved outputs
├── requirements.txt
├── README.md
├── data/
│   ├── README.md                                # description of both files
│   ├── quadcopter_option1_sequences.csv         # 1,800 windows (used by the notebook)
│   └── quadcopter_option1_raw_flights.csv       # 40 full flights (source, not read by the notebook)
└── images/                                      # figures taken from the notebook output
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook quadcopter_lstm_maneuver_recognition.ipynb
```
Run all cells from the repository folder. The notebook looks for `quadcopter_option1_sequences.csv` in `data/`, so no path needs to be edited. It runs on a CPU only.

Section 1b of the notebook is a single settings cell: it controls the LSTM memory size and layers, the flattened-MLP layers, the sweeps, the number of seeds and the improved recipe.

**Reported run environment** (from the notebook): Python 3.13, PyTorch 2.15.0 (CPU), seed 42.
