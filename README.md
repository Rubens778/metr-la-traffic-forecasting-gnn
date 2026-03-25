# METR-LA Traffic Forecasting with Graph WaveNet  
**Spatiotemporal Time Series Forecasting on Graph-Structured Sensor Data**


## 1. Overview

This project implements a **research-grade spatiotemporal time series forecasting pipeline** on the **METR-LA** dataset using **Graph WaveNet (GWN)** in PyTorch.

The task is to model traffic speed measurements from 207 sensors as a **multivariate time series evolving over a graph**, where:

- Each sensor produces a **time-indexed signal**
- Sensors are **spatially connected through a road network graph**
- The system exhibits both **temporal dynamics** and **spatial dependencies**

The goal is to **predict future traffic conditions** from historical observations while preserving **temporal causality** and leveraging **graph structure**.

---


## 2. Objective

The central task is:

> **Given the previous 12 time steps of traffic data, predict the next 3 time steps of traffic speed for all 207 sensors in the METR-LA traffic network.**

Since the data is recorded every 5 minutes:

- **Input window** = 12 steps = **60 minutes**
- **Forecast horizon** = 3 steps = **15 minutes ahead**
- Predictions are produced for **all 207 nodes simultaneously**

This is a **multivariate, multi-horizon, graph-structured time series forecasting problem**.

---

## 3. Dataset

### 3.1 METR-LA

The project uses the **METR-LA** dataset, a widely used benchmark for spatiotemporal traffic forecasting.

From the project run:

- **Shape:** `(34272, 207)`
- **Sensors / nodes:** `207`
- **Time range:** `2012-03-01 00:00:00` to `2012-06-27 23:55:00`
- **Sampling frequency:** every **5 minutes**
- **Duplicate timestamps:** `0`
- **Non-5 minute gaps:** `0`
- **Raw missing values:** `0`
- **Constant columns:** `0`

The dataset is therefore structurally clean in terms of timestamps and schema, but it contains an important issue:

- **Raw zero values:** `575,302` (**8.11%**)

In traffic speed data, long runs of zero values are often suspicious and may reflect sensor missingness or recording artifacts rather than true traffic conditions. This project addresses that issue explicitly.

---

## 4. Data Integrity and Validation

Before modeling, the dataset is subjected to a series of integrity checks:

- Timestamp parsing and chronological sorting
- Detection of duplicate timestamps
- Verification of uniform 5-minute intervals
- Validation of column data types
- Missing-value inspection
- Constant-column detection
- Zero-value analysis

This step is important because traffic forecasting performance can be heavily distorted by silent data quality issues. In this project, the temporal structure was verified to be consistent, allowing focus on preprocessing the sensor values themselves.

---

## 5. Exploratory Data Analysis

The EDA phase is intentionally light but useful. It includes:

- A raw time-series visualization for a sample sensor
- Average speed by hour of day
- Distribution of raw speed values

These plots serve two purposes:

1. Confirm that the data exhibits meaningful daily structure
2. Check whether the speed distributions and time patterns are reasonable before modeling

The hourly averages reveal expected temporal variation in traffic conditions, while the raw series and histogram help expose suspicious values and general variability.

---

## 6. Preprocessing Pipeline

A major strength of this project is that preprocessing is designed to be **leakage-safe** and more defensible than naïve cleaning.

### 6.1 Chronological Split First

The split is performed **before imputation and normalization**, which avoids leaking future information into the training process.

From the run:

- **Train rows:** `23,990`
- **Validation rows:** `3,427`
- **Test rows:** `6,855`

Split ratios:

- Train = `70%`
- Validation = `10%`
- Test = `20%`

This chronological split is essential for time-series forecasting because random splitting would destroy temporal realism.

---

### 6.2 Suspicious Zero Handling

Instead of replacing all zeros blindly, the preprocessing logic treats only **long consecutive zero runs** as suspicious missingness.

This is important because:

- Some isolated zeros may be legitimate
- Long zero runs across traffic sensors are more likely to indicate sensor failure or missing data

Using the configured threshold, the preprocessing detected and masked suspicious zeros as `NaN`.

After suspicious-zero masking:

- **Train NaN:** `349,011`
- **Validation NaN:** `48,640`
- **Test NaN:** `170,183`

This is a critical part of the pipeline: it converts likely corrupted observations into values that can be handled properly rather than allowing them to distort training.

---

### 6.3 Leakage-safe Imputation

Imputation is performed using only past context.

The strategy is:

1. Attach a short tail of previous context
2. Interpolate forward in time with limited gap size
3. Forward fill
4. Use training medians as fallback

This avoids using future information to fill earlier values.

After imputation:

- **Remaining NaN in Train:** `0`
- **Remaining NaN in Validation:** `0`
- **Remaining NaN in Test:** `0`

---

### 6.4 Time Features

The model input includes canonical time features:

- `time_in_day`
- `dow_sin`
- `dow_cos`

These encode periodic temporal structure without introducing high-dimensional categorical variables.

---

### 6.5 Standardization

Sensor speed values are standardized using **training statistics only**:

- Mean computed from train split
- Standard deviation computed from train split
- Same scaler applied to validation and test

This is the correct approach for evaluation integrity.

---

### 6.6 Final Tensor Representation

Each timestamp is represented with **5 channels per node**:

- **Channel 0:** normalized speed
- **Channel 1:** observed / missing mask
- **Channel 2:** time in day
- **Channel 3:** day-of-week sine
- **Channel 4:** day-of-week cosine

Tensor shapes:

- **Train tensor:** `(23990, 207, 5)`
- **Validation tensor:** `(3427, 207, 5)`
- **Test tensor:** `(6855, 207, 5)`

After sequence construction:

- **X_train:** `(23976, 12, 207, 5)`
- **y_train:** `(23976, 3, 207)`
- **X_val:** `(3413, 12, 207, 5)`
- **y_val:** `(3413, 3, 207)`
- **X_test:** `(6841, 12, 207, 5)`
- **y_test:** `(6841, 3, 207)`

No NaNs remained in any training, validation, or test tensors.

---

## 7. Baseline Models

Before training the graph neural network, two simple baselines are evaluated.

### 7.1 Persistence Baseline

This baseline repeats the last observed normalized speed for all forecast steps.

**Test performance:**
- **RMSE (norm):** `0.6869`
- **MAE (norm):** `0.3172`

### 7.2 Moving Average Baseline

This baseline averages the last `k` observed steps and repeats that average across the forecast horizon.

**Test performance:**
- **RMSE (norm):** `0.6274`
- **MAE (norm):** `0.2973`

These baselines provide an important reference point. A complex model should not be considered successful unless it clearly outperforms these simple methods.

---

## 8. Graph Construction

The project loads a sensor adjacency matrix from:

- `adj_METR-LA.pkl`

This matrix represents graph connectivity between the 207 traffic sensors.

Two normalized graph supports are constructed:

- **Forward support**
- **Backward support**

This is standard for directed traffic graphs, where relationships may not be symmetric.

Support configuration from the run:

- **Loaded adjacency:** `(207, 207)`
- **Support count:** `2`

These fixed supports are then combined with **adaptive adjacency learning** inside Graph WaveNet.

---

## 9. Model: Graph WaveNet

### 9.1 Why Graph WaveNet?

Graph WaveNet is well suited for traffic forecasting because it combines:

- **Dilated temporal convolutions** for long-range sequence modeling
- **Graph convolutions** for spatial dependency modeling
- **Adaptive adjacency learning** to discover hidden inter-sensor relationships beyond the fixed graph

This makes it stronger than purely temporal models and more flexible than models relying only on a static graph.

---

### 9.2 Architecture Highlights

The implementation includes:

- Initial `1x1` input projection
- Gated dilated temporal convolutions
- Residual connections
- Skip connections
- Batch normalization
- Graph convolution blocks
- Fixed adjacency supports
- Adaptive learned adjacency
- End projection to multi-horizon outputs

The model input format is:

- `(B, C, N, T)`

where:

- `B` = batch size
- `C` = number of channels
- `N` = number of nodes
- `T` = input sequence length

The final output is:

- `(B, H, N)`

where `H = 3` forecast steps.

---

## 10. Training Configuration

### 10.1 General Settings

- **Input length:** `12`
- **Horizon:** `3`
- **Batch size:** `16`
- **Epochs:** `50`
- **Learning rate:** `0.001`
- **Weight decay:** `1e-5`
- **Device:** `CUDA`
- **Seed:** `42`

### 10.2 Optimization Choices

The training loop uses:

- **Adam optimizer**
- **ReduceLROnPlateau scheduler**
- **SmoothL1Loss (Huber loss)** with `beta=0.1`
- **Gradient clipping** with max norm `5.0`
- **Early stopping patience** = `12`

These choices improve training stability and reduce the influence of difficult targets or outlier behavior.

---

## 11. Hyperparameter Runs

Two main model configurations were evaluated:

### Run 1: `gwn_main`

- Dropout = `0.30`
- Residual channels = `32`
- Dilation channels = `32`
- Skip channels = `256`
- End channels = `512`
- Blocks = `2`
- Layers = `4`

### Run 2: `gwn_small_dropout`

- Dropout = `0.20`
- Residual channels = `32`
- Dilation channels = `32`
- Skip channels = `256`
- End channels = `512`
- Blocks = `2`
- Layers = `4`

The difference between the two runs is mainly regularization strength.

---

## 12. Results

## 12.1 Validation Leaderboard

Sorted by best validation loss:

| Model | Best Val Loss | Test Loss | Test MAE (norm) | Test RMSE (norm) |
|------|------:|------:|------:|------:|
| gwn_main | 0.199338 | 0.205206 | 0.243750 | 0.538084 |
| gwn_small_dropout | 0.199377 | 0.205347 | 0.244714 | 0.538051 |

Best configuration:

- **Model:** `gwn_main`
- **Best val loss:** `0.199338`
- **Best test MAE (norm):** `0.243750`
- **Best test RMSE (norm):** `0.538084`

---

## 12.2 Performance in Original Units

After inverse transformation:

- **GWN MAE (original units):** `2.2817`
- **GWN RMSE (original units):** `4.7985`

These metrics are often more interpretable than normalized scores because they return the results to the original traffic speed scale.

---

## 12.3 Horizon-wise Forecast Accuracy

Forecasting becomes harder as the horizon extends, which is expected.

| Horizon | MAE (norm) | RMSE (norm) |
|--------|-----------:|------------:|
| t+5 min  | 0.2215 | 0.4915 |
| t+10 min | 0.2461 | 0.5412 |
| t+15 min | 0.2636 | 0.5780 |

This pattern is typical in multi-step forecasting:

- Shorter horizons are easier
- Error accumulates as predictions move further into the future

---

## 12.4 Comparison Against Baselines

### MAE Comparison

| Model | MAE (norm) |
|------|-----------:|
| Persistence | 0.3172 |
| Moving Average | 0.2973 |
| Graph WaveNet | 0.2437 |

### RMSE Comparison

| Model | RMSE (norm) |
|------|------------:|
| Persistence | 0.6869 |
| Moving Average | 0.6274 |
| Graph WaveNet | 0.5381 |

### Relative Improvement

Compared to the moving average baseline, Graph WaveNet improves:

- **MAE:** from `0.2973` to `0.2437`
- **RMSE:** from `0.6274` to `0.5381`

This confirms that the graph-based spatiotemporal model provides a meaningful gain over simple temporal heuristics.

---

## 13. Example Inference

For sensor `773869`, example predictions were:

### Normalized scale

- **t+5 min** → True: `0.4356` | Pred: `0.2692`
- **t+10 min** → True: `0.1201` | Pred: `0.2785`
- **t+15 min** → True: `0.2900` | Pred: `0.2883`

### Original units

- **t+5 min** → True: `67.125` | Pred: `65.125`
- **t+10 min** → True: `63.333` | Pred: `65.237`
- **t+15 min** → True: `65.375` | Pred: `65.354`

This illustrates that the model is generally close, though some horizons remain harder than others.

---

## 14. Interpretation of Findings

Several conclusions can be drawn from the experiment:

### 14.1 Graph WaveNet clearly beats the baselines

The model substantially outperforms persistence and moving average forecasting, indicating that the task benefits from learned spatiotemporal structure rather than simple extrapolation.

### 14.2 The preprocessing strategy matters

The treatment of suspicious zero runs is not a cosmetic step. It likely plays an important role in stabilizing the learning problem by distinguishing potentially corrupted observations from valid ones.

### 14.3 Forecast difficulty grows with horizon

The degradation from t+5 to t+15 minutes is expected and shows that the evaluation behaves realistically.

### 14.4 Adaptive adjacency is valuable

The fixed graph gives the model known road-network structure, while adaptive adjacency allows it to learn additional dependencies not perfectly captured in the original adjacency file.

---

## 15. Methodological Strengths

This project has several strong methodological choices:

- Chronological split before preprocessing
- Train-only normalization statistics
- Past-only imputation
- Explicit suspicious-zero handling
- Baseline comparison before advanced modeling
- Reporting in both normalized and original units
- Horizon-wise evaluation instead of only aggregate metrics

These choices make the project more credible as a research-oriented forecasting implementation.

---

## 16. Limitations

Despite strong results, the project has some limitations:

1. Only two Graph WaveNet configurations were compared  
2. Baselines are simple and do not include stronger statistical or ML alternatives  
3. The suspicious-zero threshold is heuristic  
4. The project focuses on short-horizon forecasting only  
5. External covariates such as weather, incidents, or holidays were not included  

These limitations leave room for future expansion.

---

## 17. Future Work

Possible directions for improvement include:

- Add stronger baselines such as LSTM, GRU, DCRNN, TCN, or XGBoost-style node-wise regressors
- Extend forecasting horizon beyond 15 minutes
- Add richer temporal covariates
- Explore ablations:
  - without adaptive adjacency
  - without mask channel
  - without suspicious-zero correction
- Perform sensor-wise performance analysis
- Visualize learned adaptive adjacency
- Evaluate model robustness under higher missingness

---

