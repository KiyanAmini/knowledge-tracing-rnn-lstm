# Knowledge Tracing with RNN and LSTM (ASSISTments2017)

Predicting whether a student will answer the next question correctly from their previous interactions, using PyTorch recurrent networks. The notebook covers the full pipeline: EDA, preprocessing, student-level splitting, sliding-window sequence building, a vanilla RNN, an LSTM variant, and a window-size sweep for both.

Originally built for the *Introduction to Data Science* course (Assignment 4, Task 3).

## Problem

**Knowledge Tracing (KT)** models how a student's knowledge evolves over time. Given a student's interaction history, the model predicts `P(correct_t = 1)` for the current question using only information available *before* the answer is seen.

## Dataset

A processed subset of **ASSISTments2017** (`assistments2017.csv`, not included in this repo).

| Property | Value |
|---|---|
| Interactions | 85,132 |
| Students | 1,705 (20 to 50 interactions each, most have 50) |
| Skills | 91 |
| Problem types | 15 |
| Overall correctness rate | ~0.42 |
| Missing values | none |

Columns: `studentId`, `skill`, `problemType`, `startTime`, `timeTaken`, `correct`, `hintCount`, `attemptCount`, `frPast5WrongCount`, `responseIsFillIn`, `responseIsChosen`, `consecutiveErrorsInRow`.

## Pipeline

### 1. Exploratory data analysis
- Correctness rate by skill (top 20) and by problem type
- Student ability (mean correctness) vs. time taken, hint count, and attempt count
- Correlation heatmap of struggle-related features and the target
- Learning curve across interaction deciles. Mean correctness rises slightly from **0.411** (first 10 interactions) to **0.439** (last 10), which argues against very short windows and motivates a window-size sweep.

### 2. Preprocessing
- **Categorical features:** `skill` and `problemType` are index-encoded with `0` reserved for padding, then fed to `nn.Embedding` layers.
- **Numerical features:** `timeTaken`, `hintCount`, `frPast5WrongCount`, and `consecutiveErrorsInRow` all showed strong right skew (|skew| ≥ 1), so each gets `log1p` followed by z-score standardization.
- **Redundancy:** `attemptCount` is dropped (0.72 correlation with `hintCount`).
- **Leakage control:** the scaler is fit on the training split only.

### 3. Student-level split (70 / 15 / 15, seed 42)
Whole students go to exactly one split, so the model never sees part of a test student's history during training.

| Split | Students | Rows | Correctness rate |
|---|---|---|---|
| Train | 1,193 | 59,588 | 0.4227 |
| Validation | 256 | 12,744 | 0.4062 |
| Test | 256 | 12,800 | 0.4132 |

### 4. Sequence construction
- Chronological order is preserved within each student.
- Non-overlapping windows (stride = window size) over each student's history.
- Windows with fewer than 2 real timesteps are dropped.
- Right-padding with `pack_padded_sequence` / `pad_packed_sequence`, so the recurrent layer never computes over padding.
- Training batches are shuffled at the window level.

### 5. Model
Per-timestep input `x_t` is the concatenation of:
- skill embedding (16-d)
- problem-type embedding (8-d)
- 4 scaled numerical features
- the **previous** response `correct_{t-1}` (the current answer is never an input)

Then: `nn.RNN` (tanh) or `nn.LSTM` → dropout → linear layer → sigmoid. The RNN and LSTM share everything except the recurrent cell, so the comparison isolates the effect of the cell type.

### 6. Training
- Loss: `BCEWithLogitsLoss` with a padding mask, so padded timesteps contribute no gradient
- Optimizer: Adam, learning rate 1e-3, batch size 64, up to 50 epochs
- Early stopping on validation AUC (patience 5) with best-checkpoint restore
- Tracked per epoch: train loss, validation loss, validation accuracy, validation AUC (all metrics computed on non-padded positions only)

Hyperparameters held fixed across the sweep: hidden size 64, 1 recurrent layer, dropout 0.2.

## Results

Window-size sweep, best validation score per run:

| Window | RNN val AUC | RNN val acc | LSTM val AUC | LSTM val acc |
|---|---|---|---|---|
| 10 | **0.8753** | 0.7863 | 0.8775 | 0.7833 |
| 20 | 0.8735 | 0.7799 | 0.8803 | 0.7853 |
| 30 | 0.8716 | 0.7839 | 0.8807 | 0.7861 |
| 40 | 0.8749 | 0.7887 | **0.8811** | 0.7881 |
| 50 | 0.8674 | 0.7797 | 0.8767 | 0.7844 |

- Best vanilla RNN: window 10, validation AUC **0.8753**
- Best LSTM: window 40, validation AUC **0.8811**
- The LSTM is ahead at every window size, and its best window is longer than the RNN's. That is consistent with gating helping on longer histories, though the margin is small (about 0.006 AUC at the best settings) and each configuration was run with a single seed, so treat the gap as suggestive rather than conclusive.

## Current status

The notebook currently covers everything through the window-size sweeps for both models. Test-split loaders are built, but **final test-set evaluation (accuracy, precision, recall, AUC), the confusion matrix, and prediction analysis are not yet included**. Reported numbers above are validation metrics.

## Getting started

```bash
git clone https://github.com/<your-username>/knowledge-tracing-rnn-lstm.git
cd knowledge-tracing-rnn-lstm
pip install pandas numpy matplotlib seaborn scikit-learn torch jupyter
```

1. Place `assistments2017.csv` in the repository root (the notebook reads it from `DATA_PATH = "assistments2017.csv"`).
2. Open `knowledge_tracing_rnn_lstm.ipynb` and run all cells.

A CUDA GPU is used automatically if available (the results above were produced on an NVIDIA RTX 4060 Laptop GPU); otherwise the notebook falls back to CPU, where the 10-run sweep will be noticeably slower. Splits are seeded (`SEED = 42`).

## Tech stack

Python, PyTorch, pandas, NumPy, scikit-learn, Matplotlib, Seaborn

## Roadmap

- [ ] Evaluate the best RNN and LSTM on the held-out test set (accuracy, precision, recall, AUC)
- [ ] Confusion matrix and error analysis
- [ ] Multi-seed runs to quantify the RNN vs. LSTM gap
- [ ] Sweep hidden size, number of layers, embedding size, and dropout
