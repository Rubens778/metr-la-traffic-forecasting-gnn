import json
import os
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader



FILE_PATH = "/kaggle/input/datasets/rubensqosja/trafiku/METR-LA.h5"
ADJ_PATH  = "/kaggle/input/datasets/rubensqosja/trafiku/adj_METR-LA.pkl"

EXPECTED_DELTA_MINUTES = 5

INPUT_LEN = 12
HORIZON = 3

BASELINE_K = 3

TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# If a zero-run is longer than this, treat it as suspicious missingness.
ZERO_RUN_THRESHOLD = 2



def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)



df = pd.read_hdf(FILE_PATH)

print("Shape:", df.shape)
print("Columns (sensors):", len(df.columns))
print(df.head())

df.index = pd.to_datetime(df.index)
df = df.sort_index()
df.index.freq = None

print("\nTime range:")
print(df.index.min(), "to", df.index.max())

dup_count = df.index.duplicated().sum()
print("\nDuplicate timestamps:", int(dup_count))
if dup_count > 0:
    df = df[~df.index.duplicated(keep="first")]

deltas = df.index.to_series().diff().dropna()
expected_delta = pd.Timedelta(minutes=EXPECTED_DELTA_MINUTES)
bad_steps_mask = (deltas != expected_delta)
bad_steps = int(bad_steps_mask.sum())

print("\nTop timestep deltas:")
print(deltas.value_counts().head(5))
print("Non-5min timesteps count:", bad_steps)

non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
print("\nNon-numeric sensor columns:", len(non_numeric))
if non_numeric:
    print(non_numeric[:10])

print("\nTotal missing values (raw):", int(df.isna().sum().sum()))
print("Missing values per column (raw, first 5):")
print(df.isna().sum().head())

const_cols = (df.nunique(dropna=True) <= 1)
const_cols_list = df.columns[const_cols].tolist()
print("\nConstant columns:", len(const_cols_list))
if const_cols_list:
    print("Example constant cols:", const_cols_list[:10])

# Zero analysis
zero_count = int((df == 0).sum().sum())
zero_pct = 100 * zero_count / df.size
print(f"\nRaw zero values: {zero_count} ({zero_pct:.2f}%)")


# PHASE 2 — EDA (light but useful)
sensor_id = df.columns[0]

plt.figure(figsize=(12, 5))
plt.plot(df.index[:500], df[sensor_id].iloc[:500])
plt.title(f"Raw Traffic Speed (Sensor {sensor_id})")
plt.xlabel("Time")
plt.ylabel("Speed")
plt.show()

hour_series = df.index.hour
hour_means = df.groupby(hour_series)[sensor_id].mean()
plt.figure(figsize=(8, 4))
plt.plot(hour_means.index, hour_means.values)
plt.title("Average Speed by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("Speed")
plt.show()

plt.figure(figsize=(8, 4))
plt.hist(df[sensor_id].values, bins=40)
plt.title(f"Distribution of Raw Speed (Sensor {sensor_id})")
plt.xlabel("Speed")
plt.ylabel("Count")
plt.show()


# PHASE 3 — Preprocessing (clean + leakage-safe)
sensor_cols = df.columns.tolist()
NUM_NODES = len(sensor_cols)

sensor_df = df[sensor_cols].copy().astype(np.float32)

# 3.1 Chronological split FIRST

n = len(sensor_df)
train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

sensor_train = sensor_df.iloc[:train_end].copy()
sensor_val   = sensor_df.iloc[train_end:val_end].copy()
sensor_test  = sensor_df.iloc[val_end:].copy()

print("\nTrain rows:", len(sensor_train), "Val rows:", len(sensor_val), "Test rows:", len(sensor_test))


# 3.2 Utilities for safer zero handling and past-only imputation
def mark_long_zero_runs_as_nan(split_df: pd.DataFrame, min_run: int = 3):

    cleaned = split_df.copy()
    observed_mask = pd.DataFrame(
        np.ones_like(cleaned.values, dtype=np.float32),
        index=cleaned.index,
        columns=cleaned.columns
    )

    for col in cleaned.columns:
        s = cleaned[col].copy()

        is_zero = s.eq(0)
        group_id = is_zero.ne(is_zero.shift()).cumsum()
        run_len = is_zero.groupby(group_id).transform("sum")

        suspicious = is_zero & (run_len >= min_run)

        s.loc[suspicious] = np.nan
        cleaned[col] = s
        observed_mask.loc[suspicious, col] = 0.0

    return cleaned, observed_mask


def impute_with_past_context(train_df: pd.DataFrame,
                             current_df: pd.DataFrame,
                             max_gap: int = 6):

    if len(train_df) == 0:
        combined = current_df.copy()
    else:
        context = train_df.iloc[-max_gap:].copy()
        combined = pd.concat([context, current_df], axis=0)

    # Forward-looking interpolation is avoided.
    combined = combined.interpolate(
        method="time",
        limit=max_gap,
        limit_direction="forward"
    )

    combined = combined.ffill()

    # Fallback only for values still missing at the start of the split
    train_median = train_df.median() if len(train_df) > 0 else combined.median()
    combined = combined.fillna(train_median)

    return combined.iloc[-len(current_df):].copy()


# 3.3 Handle suspicious zeros inside each split only
sensor_train_raw, mask_train = mark_long_zero_runs_as_nan(sensor_train, min_run=ZERO_RUN_THRESHOLD)
sensor_val_raw,   mask_val   = mark_long_zero_runs_as_nan(sensor_val,   min_run=ZERO_RUN_THRESHOLD)
sensor_test_raw,  mask_test  = mark_long_zero_runs_as_nan(sensor_test,  min_run=ZERO_RUN_THRESHOLD)

print("\nAfter suspicious-zero masking:")
print("Train NaN:", int(sensor_train_raw.isna().sum().sum()))
print("Val NaN:",   int(sensor_val_raw.isna().sum().sum()))
print("Test NaN:",  int(sensor_test_raw.isna().sum().sum()))


# 3.4 Leakage-safe imputation
sensor_train_filled = impute_with_past_context(
    train_df=pd.DataFrame(columns=sensor_train_raw.columns, index=pd.Index([], dtype=sensor_train_raw.index.dtype)),
    current_df=sensor_train_raw,
    max_gap=6
)

sensor_val_filled = impute_with_past_context(
    train_df=sensor_train_filled,
    current_df=sensor_val_raw,
    max_gap=6
)

sensor_test_filled = impute_with_past_context(
    train_df=pd.concat([sensor_train_filled, sensor_val_filled], axis=0),
    current_df=sensor_test_raw,
    max_gap=6
)

print("\nRemaining NaN after fill:")
print("Train:", int(sensor_train_filled.isna().sum().sum()))
print("Val:",   int(sensor_val_filled.isna().sum().sum()))
print("Test:",  int(sensor_test_filled.isna().sum().sum()))


# 3.5 Time features (canonical and small)
def build_time_features(index: pd.DatetimeIndex):
    time_df = pd.DataFrame(index=index)

    time_in_day = (
        (index.values - index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
    ).astype(np.float32)

    dow = index.dayofweek.values

    time_df["time_in_day"] = time_in_day
    time_df["dow_sin"] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    time_df["dow_cos"] = np.cos(2 * np.pi * dow / 7).astype(np.float32)

    return time_df

time_train = build_time_features(sensor_train_filled.index)
time_val   = build_time_features(sensor_val_filled.index)
time_test  = build_time_features(sensor_test_filled.index)


# 3.6 Standardize raw speed using TRAIN stats only
sensor_mean = sensor_train_filled.mean()
sensor_std = sensor_train_filled.std().replace(0, 1.0)

sensor_train_norm = (sensor_train_filled - sensor_mean) / sensor_std
sensor_val_norm   = (sensor_val_filled   - sensor_mean) / sensor_std
sensor_test_norm  = (sensor_test_filled  - sensor_mean) / sensor_std



def build_split_tensor(speed_df: pd.DataFrame,
                       mask_df: pd.DataFrame,
                       time_df: pd.DataFrame):
    T, N = speed_df.shape

    speed_arr = speed_df.values[..., None].astype(np.float32)             # (T, N, 1)
    mask_arr  = mask_df.values[..., None].astype(np.float32)              # (T, N, 1)

    tid = np.repeat(time_df["time_in_day"].values[:, None], N, axis=1)[..., None].astype(np.float32)
    dow_sin = np.repeat(time_df["dow_sin"].values[:, None], N, axis=1)[..., None].astype(np.float32)
    dow_cos = np.repeat(time_df["dow_cos"].values[:, None], N, axis=1)[..., None].astype(np.float32)

    out = np.concatenate([speed_arr, mask_arr, tid, dow_sin, dow_cos], axis=-1)
    return out

train_tensor = build_split_tensor(sensor_train_norm, mask_train, time_train)
val_tensor   = build_split_tensor(sensor_val_norm,   mask_val,   time_val)
test_tensor  = build_split_tensor(sensor_test_norm,  mask_test,  time_test)

print("\nTrain tensor:", train_tensor.shape)
print("Val tensor:", val_tensor.shape)
print("Test tensor:", test_tensor.shape)


# 3.8 Build targets from normalized speed only
# y shape: (samples, H, N)
# X shape: (samples, INPUT_LEN, N, C)
def create_sequences(split_tensor: np.ndarray,
                     split_speed_norm_df: pd.DataFrame,
                     input_len: int,
                     horizon: int):
    X_list, y_list = [], []

    speed_target = split_speed_norm_df.values.astype(np.float32)  # (T, N)
    T = split_tensor.shape[0]

    max_start = T - input_len - horizon + 1
    for i in range(max_start):
        x_i = split_tensor[i:i + input_len]                       # (input_len, N, C)
        y_i = speed_target[i + input_len:i + input_len + horizon] # (horizon, N)

        X_list.append(x_i)
        y_list.append(y_i)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y

X_train, y_train = create_sequences(train_tensor, sensor_train_norm, INPUT_LEN, HORIZON)
X_val, y_val     = create_sequences(val_tensor,   sensor_val_norm,   INPUT_LEN, HORIZON)
X_test, y_test   = create_sequences(test_tensor,  sensor_test_norm,  INPUT_LEN, HORIZON)

print("\nX_train shape:", X_train.shape, "y_train shape:", y_train.shape)
print("X_val shape:", X_val.shape, "y_val shape:", y_val.shape)
print("X_test shape:", X_test.shape, "y_test shape:", y_test.shape)

print("Any NaN in X_train:", int(np.isnan(X_train).sum()))
print("Any NaN in y_train:", int(np.isnan(y_train).sum()))
print("Any NaN in X_val:", int(np.isnan(X_val).sum()))
print("Any NaN in y_val:", int(np.isnan(y_val).sum()))
print("Any NaN in X_test:", int(np.isnan(X_test).sum()))
print("Any NaN in y_test:", int(np.isnan(y_test).sum()))

# Save scaler info for inverse transform later
SCALER_STATS = {
    "mean": sensor_mean.values.astype(np.float32),
    "std": sensor_std.values.astype(np.float32),
    "sensor_cols": sensor_cols
}

# PHASE 4 — Baselines (normalized space)
# Works with X shape: (samples, input_len, num_nodes, channels)
# and y shape: (samples, horizon, num_nodes)
# Channel layout:
#   0 = normalized speed
#   1 = observed/missing mask
#   2 = time_in_day
#   3 = dow_sin
#   4 = dow_cos


# Baseline 1: Persistence
last_speed_step = X_test[:, -1, :, 0]   # shape: (S, N)
baseline_persist = np.repeat(
    last_speed_step[:, None, :],
    repeats=HORIZON,
    axis=1
)  # shape: (S, H, N)

persist_mse = np.mean((y_test - baseline_persist) ** 2)
persist_rmse = float(np.sqrt(persist_mse))
persist_mae = float(np.mean(np.abs(y_test - baseline_persist)))

print("\nBaseline (Persistence) RMSE(norm):", persist_rmse)
print("Baseline (Persistence) MAE(norm):", persist_mae)


# Baseline 2: Moving average over last k observed normalized speed steps
k = min(BASELINE_K, INPUT_LEN)
last_k_speed = X_test[:, -k:, :, 0]   # shape: (S, k, N)
ma_speed = np.mean(last_k_speed, axis=1)  # shape: (S, N)

baseline_ma = np.repeat(
    ma_speed[:, None, :],
    repeats=HORIZON,
    axis=1
)  # shape: (S, H, N)

ma_mse = np.mean((y_test - baseline_ma) ** 2)
ma_rmse = float(np.sqrt(ma_mse))
ma_mae = float(np.mean(np.abs(y_test - baseline_ma)))

print("\nBaseline (MovingAvg) RMSE(norm):", ma_rmse)
print("Baseline (MovingAvg) MAE(norm):", ma_mae)


# PHASE 5 — Graph WaveNet
# Compatible with the NEW preprocessing:
#   X_train shape: (samples, INPUT_LEN, NUM_NODES, CHANNELS)
#   y_train shape: (samples, HORIZON, NUM_NODES)
#
# Channel layout expected from Phase 3:
#   0 = normalized speed
#   1 = observed/missing mask
#   2 = time_in_day
#   3 = dow_sin
#   4 = dow_cos

import pickle
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# 5.1 Basic sanity checks
print("\nPhase 5 input sanity checks")
print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_val  :", y_val.shape)
print("y_test :", y_test.shape)

assert X_train.ndim == 4, "X_train must be (samples, T, N, C)"
assert y_train.ndim == 3, "y_train must be (samples, H, N)"
assert X_train.shape[1] == INPUT_LEN
assert y_train.shape[1] == HORIZON
assert X_train.shape[2] == NUM_NODES
assert y_train.shape[2] == NUM_NODES

IN_CHANNELS = X_train.shape[-1]
print("IN_CHANNELS:", IN_CHANNELS)


# 5.2 Load adjacency matrix robustly
def load_adj_mx(path, num_nodes):
    with open(path, "rb") as f:
        obj = pickle.load(f, encoding="latin1")

    def as_dense(x):
        if hasattr(x, "toarray"):
            x = x.toarray()
        return np.asarray(x)

    def find_matrix(x):
        try:
            arr = as_dense(x)
            if getattr(arr, "ndim", None) == 2 and arr.shape == (num_nodes, num_nodes):
                return arr
        except Exception:
            pass

        if isinstance(x, dict):
            for key in ["adj_mx", "adj", "A", "matrix"]:
                if key in x:
                    out = find_matrix(x[key])
                    if out is not None:
                        return out
            for v in x.values():
                out = find_matrix(v)
                if out is not None:
                    return out

        if isinstance(x, (list, tuple)):
            for item in x:
                out = find_matrix(item)
                if out is not None:
                    return out

        return None

    adj = find_matrix(obj)
    if adj is None:
        raise ValueError("Could not find adjacency matrix in the pickle file.")

    adj = np.asarray(adj, dtype=np.float32)
    if adj.shape != (num_nodes, num_nodes):
        raise ValueError(f"Adjacency shape {adj.shape} != ({num_nodes}, {num_nodes})")

    return adj


adj = load_adj_mx(ADJ_PATH, NUM_NODES)
print("\nLoaded adjacency:", adj.shape, adj.dtype)


# 5.3 Build normalized supports
# Graph WaveNet commonly uses graph supports + adaptive adjacency.
# Using forward and backward supports is standard for directed traffic graphs.
def asym_norm_adj(A):
    A = A.copy().astype(np.float32)
    A[A < 0] = 0.0
    d = A.sum(axis=1)
    d_inv = np.zeros_like(d, dtype=np.float32)
    nonzero = d > 0
    d_inv[nonzero] = 1.0 / d[nonzero]
    D_inv = np.diag(d_inv)
    return (D_inv @ A).astype(np.float32)

support_fwd = asym_norm_adj(adj)
support_bwd = asym_norm_adj(adj.T)

supports_torch = [
    torch.from_numpy(support_fwd).float().to(DEVICE),
    torch.from_numpy(support_bwd).float().to(DEVICE),
]

print("Support count:", len(supports_torch))
print("Support shape:", tuple(supports_torch[0].shape))


# 5.4 Dataset / DataLoader
# Model expects x: (B, C, N, T)
class TrafficDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]                      # (T, N, C)
        y = self.y[idx]                      # (H, N)
        x = np.transpose(x, (2, 1, 0))      # (C, N, T)
        return torch.from_numpy(x), torch.from_numpy(y)

train_loader = DataLoader(
    TrafficDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False
)

val_loader = DataLoader(
    TrafficDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)

test_loader = DataLoader(
    TrafficDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False
)


# 5.5 Graph WaveNet core blocks
# Closer to the original Graph WaveNet design:
# - start 1x1 projection
# - gated dilated temporal convolutions
# - graph convolution with fixed + adaptive supports
# - skip connections
# - end projection to forecast horizon
class NConv(nn.Module):
    def forward(self, x, A):
        # x: (B, C, N, T), A: (N, N)
        return torch.einsum("nm,bcmt->bcnt", A, x).contiguous()


class GCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super().__init__()
        self.nconv = NConv()
        self.order = order
        self.dropout = dropout
        total_in = (order * support_len + 1) * c_in
        self.mlp = nn.Conv2d(total_in, c_out, kernel_size=(1, 1))

    def forward(self, x, supports):
        out = [x]
        for A in supports:
            x1 = self.nconv(x, A)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = self.nconv(x1, A)
                out.append(x1)

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class GraphWaveNet(nn.Module):
    def __init__(
        self,
        num_nodes,
        in_dim,
        horizon,
        supports,
        dropout=0.3,
        residual_channels=32,
        dilation_channels=32,
        skip_channels=256,
        end_channels=512,
        kernel_size=2,
        blocks=2,
        layers=4,
        gcn_bool=True,
        addaptadj=True,
        aptinit=None,
        order=2,
        embed_dim=10,
    ):
        super().__init__()

        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.horizon = horizon
        self.num_nodes = num_nodes
        self.kernel_size = kernel_size

        self.supports = supports
        self.supports_len = len(supports)

        if gcn_bool and addaptadj:
            if aptinit is None:
                self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim), requires_grad=True)
                self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes), requires_grad=True)
            else:
                m, p, n = torch.svd(aptinit)
                initemb1 = torch.mm(m[:, :embed_dim], torch.diag(p[:embed_dim] ** 0.5))
                initemb2 = torch.mm(torch.diag(p[:embed_dim] ** 0.5), n[:, :embed_dim].t())
                self.nodevec1 = nn.Parameter(initemb1, requires_grad=True)
                self.nodevec2 = nn.Parameter(initemb2, requires_grad=True)
            self.supports_len += 1

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        receptive_field = 1

        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for _ in range(layers):
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, new_dilation),
                    )
                )

                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=(1, new_dilation),
                    )
                )

                self.residual_convs.append(
                    nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1))
                )

                self.skip_convs.append(
                    nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1))
                )

                self.bn.append(nn.BatchNorm2d(residual_channels))

                if self.gcn_bool:
                    self.gconv.append(
                        GCN(
                            c_in=dilation_channels,
                            c_out=residual_channels,
                            dropout=dropout,
                            support_len=self.supports_len,
                            order=order,
                        )
                    )

                receptive_field += additional_scope
                additional_scope *= 2
                new_dilation *= 2

        self.receptive_field = receptive_field

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, horizon, kernel_size=(1, 1))

    def forward(self, input):
        # input: (B, C, N, T)
        in_len = input.size(3)

        if in_len < self.receptive_field:
            x = F.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input

        x = self.start_conv(x)
        skip = 0

        new_supports = self.supports
        if self.gcn_bool and self.addaptadj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = self.supports + [adp]

        for i in range(self.blocks * self.layers):
            residual = x

            # gated temporal convolution
            filter_out = torch.tanh(self.filter_convs[i](residual))
            gate_out = torch.sigmoid(self.gate_convs[i](residual))
            x = filter_out * gate_out

            # skip connection
            s = self.skip_convs[i](x)
            if isinstance(skip, int):
                skip = s
            else:
                if skip.size(3) > s.size(3):
                    skip = skip[:, :, :, -s.size(3):]
                elif s.size(3) > skip.size(3):
                    s = s[:, :, :, -skip.size(3):]
                skip = s + skip

            # graph conv or residual conv
            if self.gcn_bool:
                x = self.gconv[i](x, new_supports)
            else:
                x = self.residual_convs[i](x)

            # residual connection
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)               # (B, H, N, T_out)
        x = x[:, :, :, -1]                   # (B, H, N)
        return x


# 5.6 Training utilities
def to_numpy(t):
    return t.detach().cpu().numpy()

def compute_metrics(y_true, y_pred):
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return mae, rmse

def inverse_transform_preds(pred_norm, true_norm, sensor_std_np, sensor_mean_np):
    pred_orig = pred_norm * sensor_std_np[None, None, :] + sensor_mean_np[None, None, :]
    true_orig = true_norm * sensor_std_np[None, None, :] + sensor_mean_np[None, None, :]
    return pred_orig, true_orig

def evaluate_loader(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    total_count = 0
    preds = []
    trues = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            total_loss += float(loss.item()) * xb.size(0)
            total_count += xb.size(0)

            preds.append(to_numpy(pred))
            trues.append(to_numpy(yb))

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    avg_loss = total_loss / max(total_count, 1)
    mae, rmse = compute_metrics(trues, preds)

    return avg_loss, mae, rmse, preds, trues


# 5.7 Hyperparameters
TUNING_RUNS = [
    {
        "name": "gwn_main",
        "dropout": 0.30,
        "residual_channels": 32,
        "dilation_channels": 32,
        "skip_channels": 256,
        "end_channels": 512,
        "blocks": 2,
        "layers": 4,
        "lr": 0.001,
        "wd": 1e-5,
    },
    {
        "name": "gwn_small_dropout",
        "dropout": 0.20,
        "residual_channels": 32,
        "dilation_channels": 32,
        "skip_channels": 256,
        "end_channels": 512,
        "blocks": 2,
        "layers": 4,
        "lr": 0.001,
        "wd": 1e-5,
    },
]

PATIENCE = 12
GRAD_CLIP = 5.0


# 5.8 Train one config
def train_one_config(cfg):
    model = GraphWaveNet(
        num_nodes=NUM_NODES,
        in_dim=IN_CHANNELS,
        horizon=HORIZON,
        supports=supports_torch,
        dropout=cfg["dropout"],
        residual_channels=cfg["residual_channels"],
        dilation_channels=cfg["dilation_channels"],
        skip_channels=cfg["skip_channels"],
        end_channels=cfg["end_channels"],
        kernel_size=2,
        blocks=cfg["blocks"],
        layers=cfg["layers"],
        gcn_bool=True,
        addaptadj=True,
        aptinit=None,
        order=2,
        embed_dim=10,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["wd"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-5
    )

    # Huber is more stable than raw L1/L2 when some targets remain difficult
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    train_curve = []
    val_curve = []

    print("RUN:", cfg["name"])
    print(cfg)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for step, (xb, yb) in enumerate(train_loader):
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            train_loss_sum += float(loss.item()) * xb.size(0)
            train_count += xb.size(0)

            if epoch == 1 and step == 0:
                print("First batch x:", tuple(xb.shape), "y:", tuple(yb.shape), "pred:", tuple(pred.shape))

        train_loss = train_loss_sum / max(train_count, 1)

        val_loss, val_mae, val_rmse, _, _ = evaluate_loader(
            model, val_loader, DEVICE, loss_fn
        )

        scheduler.step(val_loss)

        train_curve.append(train_loss)
        val_curve.append(val_loss)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.5f} | "
            f"val_loss={val_loss:.5f} | "
            f"val_mae={val_mae:.5f} | "
            f"val_rmse={val_rmse:.5f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}. Best val_loss={best_val_loss:.5f}")
                break

    model.load_state_dict(best_state)

    test_loss, test_mae, test_rmse, pred_test, y_test_np = evaluate_loader(
        model, test_loader, DEVICE, loss_fn
    )

    return {
        "cfg": cfg,
        "model": model,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "pred_test": pred_test,
        "y_test_np": y_test_np,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }


# 5.9 Run tuning
results = []
best_run = None

print("\nDEVICE:", DEVICE, "| CUDA available:", torch.cuda.is_available())

for cfg in TUNING_RUNS:
    run = train_one_config(cfg)
    results.append(run)

    if best_run is None or run["best_val_loss"] < best_run["best_val_loss"]:
        best_run = run

print("LEADERBOARD (sorted by best_val_loss)")
for r in sorted(results, key=lambda x: x["best_val_loss"]):
    print({
        "name": r["cfg"]["name"],
        "best_val_loss": float(r["best_val_loss"]),
        "test_loss": float(r["test_loss"]),
        "test_mae_norm": float(r["test_mae"]),
        "test_rmse_norm": float(r["test_rmse"]),
    })

model = best_run["model"]
pred_test = best_run["pred_test"]
y_test_np = best_run["y_test_np"]
gwn_mae = best_run["test_mae"]
gwn_rmse = best_run["test_rmse"]
train_curve = best_run["train_curve"]
val_curve = best_run["val_curve"]

print("\nBEST CONFIG:", best_run["cfg"])
print("BEST val_loss:", float(best_run["best_val_loss"]))
print("BEST test MAE(norm):", float(gwn_mae))
print("BEST test RMSE(norm):", float(gwn_rmse))


# 5.10 Original-unit metrics
sensor_mean_np = sensor_mean.values.astype(np.float32)
sensor_std_np = sensor_std.values.astype(np.float32)

pred_test_orig, y_test_orig = inverse_transform_preds(
    pred_test, y_test_np, sensor_std_np, sensor_mean_np
)

gwn_mae_orig = float(np.mean(np.abs(y_test_orig - pred_test_orig)))
gwn_rmse_orig = float(np.sqrt(np.mean((y_test_orig - pred_test_orig) ** 2)))

print("\nOriginal units:")
print("GWN MAE(original):", gwn_mae_orig)
print("GWN RMSE(original):", gwn_rmse_orig)


# 5.11 Horizon-wise metrics
for h in range(HORIZON):
    mae_h = float(np.mean(np.abs(y_test_np[:, h, :] - pred_test[:, h, :])))
    rmse_h = float(np.sqrt(np.mean((y_test_np[:, h, :] - pred_test[:, h, :]) ** 2)))
    print(f"Horizon {h+1}/{HORIZON} -> MAE(norm): {mae_h:.4f}, RMSE(norm): {rmse_h:.4f}")


# 5.12 Training curves
plt.figure(figsize=(8, 5))
plt.plot(train_curve, label="Train Loss")
plt.plot(val_curve, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Graph WaveNet Training Curves")
plt.legend()
plt.show()


# 5.13 Small inference demo on one sample / one sensor
sample_idx = 0
sensor_idx = 0

print("INFERENCE DEMO")
print("Sensor:", sensor_cols[sensor_idx])

for h in range(HORIZON):
    print(
        f"t+{5*(h+1)} min -> "
        f"True(norm): {y_test_np[sample_idx, h, sensor_idx]:.4f} | "
        f"Pred(norm): {pred_test[sample_idx, h, sensor_idx]:.4f}"
    )

print("\nOriginal units:")
for h in range(HORIZON):
    print(
        f"t+{5*(h+1)} min -> "
        f"True: {y_test_orig[sample_idx, h, sensor_idx]:.3f} | "
        f"Pred: {pred_test_orig[sample_idx, h, sensor_idx]:.3f}"
    )
