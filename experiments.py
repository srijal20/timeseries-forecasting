"""
Upgraded experiments for the Jena Climate forecasting project (version 2).

What this adds to forecast.py:
  * A regular 10-minute time grid. The raw file has 5 time gaps (the longest is
    about 3 days, in October 2016). Gaps up to 30 minutes are filled by linear
    interpolation; any window that touches a longer gap is dropped.
  * Stronger baselines: seasonal naive (same time yesterday), ridge regression
    on the whole input window, and gradient boosting (XGBoost, one model per
    forecast step).
  * Random-search tuning of the LSTM and the Transformer on the validation set,
    with early stopping. Trial 0 of each search is the original configuration.
  * A second task in the setup of published benchmarks (Chollet, Deep Learning
    with Python): hourly data, 120 h (5 days) of input, temperature 24 h after
    the end of the input window, 50/25/25 chronological split.

All models of a task are scored on exactly the same test windows.

Run (a GPU is strongly recommended; see notebooks/colab_experiments.ipynb):
    python experiments.py --task all --out results_v2
Quick check on CPU with a small slice of the data:
    python experiments.py --task all --out /tmp/check --quick
If a run stops, run the same command again: finished trials and baselines are
read back from the output folder and skipped.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import forecast as fc

TARGET = "T (degC)"
LOG_FILE = None


def log(msg=""):
    print(msg, flush=True)
    if LOG_FILE is not None:
        LOG_FILE.write(msg + "\n")
        LOG_FILE.flush()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# 1. Data: regular 10-minute grid, same 19 features as forecast.py
# ----------------------------------------------------------------------------
def load_grid(csv_path, max_rows=None):
    """Return (features DataFrame on a regular 10-min grid, bad-row mask, gap report)."""
    df = pd.read_csv(csv_path)
    if max_rows:
        df = df.iloc[:max_rows]
    df = df.drop_duplicates(subset="Date Time")
    times = pd.to_datetime(df.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    df.index = pd.DatetimeIndex(times)

    # Wind: clip the -9999 fault code, then turn speed + direction into vectors
    # (done before interpolation, because an angle cannot be interpolated
    # across 0/360 degrees).
    wv = df.pop("wv (m/s)").clip(lower=0)
    max_wv = df.pop("max. wv (m/s)").clip(lower=0)
    wd_rad = df.pop("wd (deg)") * np.pi / 180
    df["Wx"] = wv * np.cos(wd_rad)
    df["Wy"] = wv * np.sin(wd_rad)
    df["max Wx"] = max_wv * np.cos(wd_rad)
    df["max Wy"] = max_wv * np.sin(wd_rad)

    grid = pd.date_range(df.index[0], df.index[-1], freq="10min")
    df = df.reindex(grid)
    missing = df[TARGET].isna().to_numpy()
    starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    ends = np.flatnonzero(missing & ~np.r_[missing[1:], False])
    bad = np.zeros(len(df), dtype=bool)
    gaps = []
    for s, e in zip(starts, ends):
        length = e - s + 1
        gaps.append({"start": str(grid[s]), "missing_steps": int(length)})
        if length > 3:  # longer than 30 minutes: rows are not usable
            bad[s:e + 1] = True
    df = df.interpolate(method="linear", limit_area="inside")

    # Time of day / year as sin and cos, computed from the exact grid times
    secs = ((grid - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy().astype(np.float64)
    day = 24 * 60 * 60
    year = 365.2425 * day
    df["Day sin"] = np.sin(secs * (2 * np.pi / day))
    df["Day cos"] = np.cos(secs * (2 * np.pi / day))
    df["Year sin"] = np.sin(secs * (2 * np.pi / year))
    df["Year cos"] = np.cos(secs * (2 * np.pi / year))
    return df, bad, gaps


class Task:
    """One forecasting problem: normalized arrays plus train/val/test origins.

    An origin t is the last input row. A model sees rows t-L+1 .. t and
    predicts the target at rows t + offsets.
    """

    def __init__(self, name, df, bad, offsets, fracs, l_eval, step_minutes):
        self.name = name
        self.times = df.index
        self.features = list(df.columns)
        self.tcol = self.features.index(TARGET)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.max_off = int(self.offsets.max())
        self.l_eval = l_eval
        self.step_minutes = step_minutes
        n = len(df)
        self.n = n
        self.train_end = int(n * fracs[0])
        self.val_end = int(n * (fracs[0] + fracs[1]))

        values = df.to_numpy(dtype=np.float64)
        mean = values[: self.train_end].mean(axis=0)
        std = values[: self.train_end].std(axis=0, ddof=1)
        self.mean_T, self.std_T = float(mean[self.tcol]), float(std[self.tcol])
        self.X = ((values - mean) / std).astype(np.float32)
        self.y = self.X[:, self.tcol].copy()
        self.T_degC = values[:, self.tcol].astype(np.float32)
        self.bad_cum = np.r_[0, np.cumsum(bad)]

        self.val_origins = self._origins(self.train_end, self.val_end, l_eval)
        self.test_origins = self._origins(self.val_end, n, l_eval)

    def _origins(self, lo, hi, L):
        """Origins whose targets all fall in rows [lo, hi) and whose rows avoid gaps."""
        t = np.arange(max(lo - 1, L - 1), hi - self.max_off, dtype=np.int64)
        ok = (self.bad_cum[t + self.max_off + 1] - self.bad_cum[t - L + 1]) == 0
        return t[ok]

    def train_origins(self, L):
        return self._origins(0, self.train_end, L)

    def to_degC(self, z):
        return z * self.std_T + self.mean_T


def build_main_task(df, bad, l_eval):
    return Task("main", df, bad, offsets=np.arange(1, 25), fracs=(0.7, 0.2),
                l_eval=l_eval, step_minutes=10)


def build_day_task(df, bad):
    on_hour = (df.index.minute == 0)
    hourly = df[on_hour]
    bad_h = bad[on_hour]
    return Task("day", hourly, bad_h, offsets=[24], fracs=(0.5, 0.25),
                l_eval=120, step_minutes=60)


# ----------------------------------------------------------------------------
# 2. Neural models
# ----------------------------------------------------------------------------
class LSTMNet(nn.Module):
    def __init__(self, n_features, hidden, layers, dropout, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(self.drop(h[-1]))


class TransformerNet(nn.Module):
    def __init__(self, n_features, d_model, heads, layers, ff_mult, dropout, n_out, max_len=1024):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=d_model * ff_mult,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x):
        z = self.inp(x) + self.pe[: x.size(1)]
        z = self.encoder(z)
        return self.head(z[:, -1])


def build_model(kind, cfg, n_features, n_out):
    if kind == "lstm":
        return LSTMNet(n_features, cfg["hidden"], cfg["layers"], cfg["dropout"], n_out)
    return TransformerNet(n_features, cfg["d_model"], cfg["heads"], cfg["layers"],
                          cfg["ff_mult"], cfg["dropout"], n_out)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


class DeviceData:
    """Whole normalized series on the device; windows are gathered by index."""

    def __init__(self, task, device):
        self.device = device
        self.X = torch.from_numpy(task.X).to(device)
        self.y = torch.from_numpy(task.y).to(device)
        self.offsets = torch.from_numpy(task.offsets).to(device)
        self._lags = {}

    def lags(self, L):
        if L not in self._lags:
            self._lags[L] = torch.arange(-L + 1, 1, device=self.device)
        return self._lags[L]

    def batch(self, o, L):
        x = self.X[o[:, None] + self.lags(L)]
        y = self.y[o[:, None] + self.offsets]
        return x, y


def predict_nn(model, data, origins, L, use_amp, bs=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(origins), bs):
            x, _ = data.batch(origins[i:i + bs], L)
            with torch.autocast(device_type=data.device.type, dtype=torch.float16, enabled=use_amp):
                p = model(x)
            outs.append(p.float())
    return torch.cat(outs)


def fit_nn(kind, cfg, task, data, args, seed=42):
    """Train with early stopping on validation MSE. Returns model and history."""
    set_seed(seed)
    device = data.device
    use_amp = device.type == "cuda"
    L = cfg["lookback"]
    model = build_model(kind, cfg, len(task.features), len(task.offsets)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_o = torch.from_numpy(task.train_origins(L)).to(device)
    val_o = torch.from_numpy(task.val_origins).to(device)
    y_val = data.y[val_o[:, None] + data.offsets]

    best, best_ep, best_state, wait, hist = float("inf"), 0, None, 0, []
    for ep in range(1, args.max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = train_o[torch.randperm(len(train_o), device=device)]
        total = torch.zeros((), device=device)
        for i in range(0, len(perm), args.batch_size):
            o = perm[i:i + args.batch_size]
            x, y = data.batch(o, L)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(x)
            loss = F.mse_loss(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.detach() * len(o)
        train_mse = (total / len(perm)).item()
        val_mse = F.mse_loss(predict_nn(model, data, val_o, L, use_amp), y_val).item()
        if not math.isfinite(val_mse):
            hist.append({"epoch": ep, "train_mse": train_mse, "val_mse": val_mse, "seconds": time.time() - t0})
            break
        hist.append({"epoch": ep, "train_mse": train_mse, "val_mse": val_mse,
                     "seconds": round(time.time() - t0, 1)})
        if val_mse < best - 1e-7:
            best, best_ep, wait = val_mse, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, best_ep, hist


# ----------------------------------------------------------------------------
# 3. Random search
# ----------------------------------------------------------------------------
LSTM_SPACE = {"lookback": [72, 144, 288], "hidden": [32, 64, 128], "layers": [1, 2, 3],
              "dropout": [0.0, 0.1, 0.3], "lr": [1e-3, 5e-4, 2e-4]}
TF_SPACE = {"lookback": [72, 144, 288], "d_model": [32, 64, 128], "heads": [2, 4, 8],
            "layers": [1, 2, 3], "ff_mult": [2, 4], "dropout": [0.0, 0.1, 0.2],
            "lr": [1e-3, 5e-4, 2e-4]}
LSTM_START = {"lookback": 144, "hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3}
TF_START = {"lookback": 144, "d_model": 64, "heads": 4, "layers": 2, "ff_mult": 2,
            "dropout": 0.1, "lr": 1e-3}


def sample_configs(space, start, n, seed):
    """Trial 0 is the original configuration; the rest are distinct random draws."""
    rng = random.Random(seed)
    configs, seen = [dict(start)], {json.dumps(start, sort_keys=True)}
    tries = 0
    while len(configs) < n and tries < 10000:
        tries += 1
        cfg = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def tune(kind, task, data, args, space, start, n_trials, budget_min, out):
    trials_path = os.path.join(out, f"{task.name}_{kind}_trials.csv")
    best_path = os.path.join(out, f"{task.name}_{kind}_best.pt")
    hist_path = os.path.join(out, f"{task.name}_{kind}_best_history.csv")
    done = pd.read_csv(trials_path) if os.path.exists(trials_path) else pd.DataFrame()
    configs = sample_configs(space, start, n_trials, seed=0 if kind == "lstm" else 1)
    spent = float(done["minutes"].sum()) if len(done) else 0.0
    log(f"\n=== Tuning {kind.upper()} on task '{task.name}': {len(configs)} trials, "
        f"budget {budget_min} min ({len(done)} already done) ===")

    for i, cfg in enumerate(configs):
        if len(done) and i in set(done["trial"]):
            continue
        if spent >= budget_min:
            log(f"[{kind}] time budget reached after {spent:.1f} min; stopping the search.")
            break
        t0 = time.time()
        model, best_val, best_ep, hist = fit_nn(kind, cfg, task, data, args)
        minutes = (time.time() - t0) / 60
        spent += minutes
        rmse = math.sqrt(best_val) * task.std_T if math.isfinite(best_val) else float("nan")
        row = {"trial": i, **cfg, "params": n_params(model), "best_epoch": best_ep,
               "epochs_run": len(hist), "val_mse": best_val, "val_rmse_degC": rmse,
               "minutes": round(minutes, 2)}
        log(f"[{kind}] trial {i:2d} {json.dumps(cfg)} -> val RMSE {rmse:.4f} degC "
            f"(best epoch {best_ep}/{len(hist)}, {minutes:.1f} min)")
        prev_best = done["val_mse"].min() if len(done) else float("inf")
        if best_val < prev_best:
            torch.save({"cfg": cfg, "state": model.state_dict()}, best_path)
            pd.DataFrame(hist).to_csv(hist_path, index=False)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(trials_path, index=False)
        del model
        if data.device.type == "cuda":
            torch.cuda.empty_cache()

    ckpt = torch.load(best_path, map_location=data.device)
    cfg = ckpt["cfg"]
    model = build_model(kind, cfg, len(task.features), len(task.offsets)).to(data.device)
    model.load_state_dict(ckpt["state"])
    return model, cfg, done


# ----------------------------------------------------------------------------
# 4. Baselines
# ----------------------------------------------------------------------------
def persistence(task, origins):
    return np.repeat(task.y[origins][:, None], len(task.offsets), axis=1)


def seasonal_naive(task, origins, season):
    """Value at the same time one day before the target."""
    return task.y[origins[:, None] + task.offsets[None, :] - season]


def ridge_tune(task, data, l_grid, out):
    path = os.path.join(out, f"{task.name}_ridge.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        log(f"[ridge] loaded from {path}")
        return z["val"], z["test"], json.loads(str(z["info"]))
    dev = data.device
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    val_o = torch.from_numpy(task.val_origins).to(dev)
    test_o = torch.from_numpy(task.test_origins).to(dev)
    y_val = data.y[val_o[:, None] + data.offsets].double()
    rows, best = [], None
    for L in l_grid:
        t0 = time.time()
        tr = torch.from_numpy(task.train_origins(L)).to(dev)
        d = L * len(task.features) + 1
        XtX = torch.zeros(d, d, dtype=torch.float64, device=dev)
        XtY = torch.zeros(d, len(task.offsets), dtype=torch.float64, device=dev)

        def design(o):
            x, y = data.batch(o, L)
            a = torch.cat([x.reshape(len(o), -1), torch.ones(len(o), 1, device=dev)], 1)
            return a.double(), y.double()

        for i in range(0, len(tr), 4096):
            a, y = design(tr[i:i + 4096])
            XtX += a.T @ a
            XtY += a.T @ y
        scale = XtX.diagonal().mean()
        eye = torch.eye(d, dtype=torch.float64, device=dev)

        def predict(W, o):
            return torch.cat([design(o[i:i + 4096])[0] @ W for i in range(0, len(o), 4096)])

        for alpha in alphas:
            W = torch.linalg.solve(XtX + alpha * scale * eye, XtY)
            mse = ((predict(W, val_o) - y_val) ** 2).mean().item()
            rows.append({"lookback": L, "alpha": alpha, "val_mse": mse,
                         "val_rmse_degC": math.sqrt(mse) * task.std_T})
            if best is None or mse < best[0]:
                best = (mse, L, alpha, predict(W, val_o).float().cpu().numpy(),
                        predict(W, test_o).float().cpu().numpy())
        log(f"[ridge] lookback {L}: best val RMSE so far "
            f"{math.sqrt(best[0]) * task.std_T:.4f} degC ({time.time() - t0:.0f} s)")
    pd.DataFrame(rows).to_csv(os.path.join(out, f"{task.name}_ridge_tuning.csv"), index=False)
    info = {"lookback": best[1], "alpha": best[2], "val_rmse_degC": math.sqrt(best[0]) * task.std_T}
    np.savez(path, val=best[3], test=best[4], info=json.dumps(info))
    log(f"[ridge] chosen {info}")
    return best[3], best[4], info


def gbm_features(task, origins, lags, windows):
    """Current values of all features, past temperatures, recent changes and rolling stats."""
    Xn, T = task.X, task.y
    cs = np.r_[0.0, np.cumsum(T, dtype=np.float64)]
    cs2 = np.r_[0.0, np.cumsum(T.astype(np.float64) ** 2)]
    cols = [Xn[origins]]
    cols.append(np.stack([T[origins - l] for l in lags], 1))
    p = Xn[:, task.features.index("p (mbar)")]
    rh = Xn[:, task.features.index("rh (%)")]
    for s in (1, 6, 36):
        cols.append(np.stack([T[origins] - T[origins - s], p[origins] - p[origins - s],
                              rh[origins] - rh[origins - s]], 1))
    for w in windows:
        m = (cs[origins + 1] - cs[origins + 1 - w]) / w
        v = (cs2[origins + 1] - cs2[origins + 1 - w]) / w - m ** 2
        cols.append(np.stack([m, np.sqrt(np.maximum(v, 0))], 1))
    return np.concatenate(cols, 1).astype(np.float32)


def gbm_tune(task, args, out):
    path = os.path.join(out, f"{task.name}_xgb.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        log(f"[xgb] loaded from {path}")
        return z["val"], z["test"], json.loads(str(z["info"]))
    try:
        import xgboost as xgb
    except ImportError:
        log("[xgb] xgboost is not installed; skipping the gradient boosting baseline.")
        return None, None, None
    use_cuda = torch.cuda.is_available()
    if task.name == "main":   # 10-minute steps
        lags = [1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 132, 138, 143, 144]
        windows = (6, 36, 144)
        tune_steps = [6, 24]
    else:                     # hourly steps
        lags = [1, 2, 3, 6, 12, 18, 23, 24, 48, 72, 96, 119]
        windows = (6, 24, 72)
        tune_steps = [24]
    start = max(max(lags), max(windows))
    tr = task.train_origins(task.l_eval)
    tr = tr[tr >= start]
    va, te = task.val_origins, task.test_origins
    assert va.min() >= start and te.min() >= start
    Ftr, Fva, Fte = (gbm_features(task, o, lags, windows) for o in (tr, va, te))
    n_est = 60 if args.quick else 4000

    def fit_step(k, depth):
        off = task.offsets[k]
        ytr = task.y[tr + off] - task.y[tr]
        yva = task.y[va + off] - task.y[va]
        m = xgb.XGBRegressor(n_estimators=n_est, learning_rate=0.05, max_depth=depth,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                             tree_method="hist", device="cuda" if use_cuda else "cpu",
                             early_stopping_rounds=100, eval_metric="rmse")
        m.fit(Ftr, ytr, eval_set=[(Fva, yva)], verbose=False)
        return m

    rows = []
    for depth in (4, 6, 8):
        t0 = time.time()
        errs = []
        for step in tune_steps:
            k = list(task.offsets).index(step) if task.name == "day" else step - 1
            m = fit_step(k, depth)
            pv = m.predict(Fva) + task.y[va]
            errs.append(float(np.mean((pv - task.y[va + task.offsets[k]]) ** 2)))
        rows.append({"max_depth": depth, "val_mse_mean_tuned_steps": float(np.mean(errs)),
                     "val_rmse_degC": math.sqrt(np.mean(errs)) * task.std_T})
        log(f"[xgb] depth {depth}: val RMSE on steps {tune_steps} = "
            f"{rows[-1]['val_rmse_degC']:.4f} degC ({time.time() - t0:.0f} s)")
    pd.DataFrame(rows).to_csv(os.path.join(out, f"{task.name}_xgb_tuning.csv"), index=False)
    depth = min(rows, key=lambda r: r["val_mse_mean_tuned_steps"])["max_depth"]

    val_pred = np.zeros((len(va), len(task.offsets)), np.float32)
    test_pred = np.zeros((len(te), len(task.offsets)), np.float32)
    trees = []
    t0 = time.time()
    for k in range(len(task.offsets)):
        m = fit_step(k, depth)
        val_pred[:, k] = m.predict(Fva) + task.y[va]
        test_pred[:, k] = m.predict(Fte) + task.y[te]
        trees.append(int(m.best_iteration) + 1)
    info = {"max_depth": depth, "lags": lags, "n_features": int(Ftr.shape[1]),
            "trees_per_step": trees, "minutes_all_steps": round((time.time() - t0) / 60, 1)}
    np.savez(path, val=val_pred, test=test_pred, info=json.dumps(info))
    log(f"[xgb] chosen depth {depth}; trained {len(task.offsets)} step models "
        f"in {info['minutes_all_steps']} min")
    return val_pred, test_pred, info


# ----------------------------------------------------------------------------
# 5. Metrics and plots
# ----------------------------------------------------------------------------
def metrics(pred_degC, true_degC):
    err = pred_degC - true_degC
    rmse_step = np.sqrt((err ** 2).mean(axis=0))
    mae_step = np.abs(err).mean(axis=0)
    return {"rmse_overall": float(rmse_step.mean()), "mae_overall": float(mae_step.mean()),
            "rmse_pooled": float(np.sqrt((err ** 2).mean())),
            "rmse_step": rmse_step, "mae_step": mae_step}


def plot_horizon(per_step, step_minutes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"Persistence": ("#8c8c8c", "--"), "Seasonal naive": ("#b0b0b0", ":"),
              "Ridge": ("#9467bd", "-"), "XGBoost": ("#2ca02c", "-"),
              "LSTM (tuned)": ("#1f77b4", "-"), "Transformer (tuned)": ("#d62728", "-")}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    steps = per_step.index.to_numpy()
    for name in per_step.columns:
        c, ls = styles.get(name, ("#000000", "-"))
        ax.plot(steps * step_minutes / 60, per_step[name], color=c, ls=ls, lw=2, label=name)
    ax.set_xlabel("Forecast horizon (hours ahead)")
    ax.set_ylabel("Test RMSE (deg C)")
    ax.set_title("Test error against forecast horizon")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_histories(hists, std_T, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(hists), figsize=(5 * len(hists), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, h) in zip(axes, hists.items()):
        ax.plot(h["epoch"], np.sqrt(h["train_mse"]) * std_T, "o-", color="#1f77b4", label="Training")
        ax.plot(h["epoch"], np.sqrt(h["val_mse"]) * std_T, "s--", color="#ff7f0e", label="Validation")
        b = int(h.loc[h["val_mse"].idxmin(), "epoch"])
        ax.axvline(b, color="grey", ls=":")
        ax.set_title(f"{name} (best epoch {b})")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RMSE (deg C)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. The two tasks
# ----------------------------------------------------------------------------
def run_task(task, args, out, device, summary):
    log(f"\n######## Task '{task.name}' ########")
    log(f"rows {task.n}, train/val/test split at rows {task.train_end} / {task.val_end}; "
        f"{len(task.val_origins)} validation and {len(task.test_origins)} test windows")
    data = DeviceData(task, device)
    use_amp = device.type == "cuda"
    va, te = task.val_origins, task.test_origins
    true_te = task.T_degC[te[:, None] + task.offsets[None, :]]
    preds = {"Persistence": task.to_degC(persistence(task, te))}
    season = 24 * 60 // task.step_minutes
    if task.name == "main":
        preds["Seasonal naive"] = task.to_degC(seasonal_naive(task, te, season))
    # (in the day task the 24 h ahead persistence forecast is already the seasonal naive one)

    if task.name == "main":
        l_grid = [36, 72] if args.quick else [72, 144, 288]
    else:
        l_grid = [task.l_eval]
    _, ridge_test, ridge_info = ridge_tune(task, data, l_grid, out)
    preds["Ridge"] = task.to_degC(ridge_test)
    _, xgb_test, xgb_info = gbm_tune(task, args, out)
    if xgb_test is not None:
        preds["XGBoost"] = task.to_degC(xgb_test)

    if task.name == "main":
        lspace, tspace = dict(LSTM_SPACE), dict(TF_SPACE)
        lstart, tstart = dict(LSTM_START), dict(TF_START)
        if args.quick:
            lspace["lookback"] = tspace["lookback"] = [36, 72]
            lstart["lookback"] = tstart["lookback"] = 72
        n_trials, budget = args.trials_main, args.budget_main
    else:
        lspace = {k: v for k, v in LSTM_SPACE.items() if k != "lookback"}
        tspace = {k: v for k, v in TF_SPACE.items() if k != "lookback"}
        lspace["lookback"] = tspace["lookback"] = [120]
        lstart, tstart = dict(LSTM_START, lookback=120), dict(TF_START, lookback=120)
        n_trials, budget = args.trials_day, args.budget_day

    best_cfgs, hists = {}, {}
    for kind, space, start, label in (("lstm", lspace, lstart, "LSTM (tuned)"),
                                      ("transformer", tspace, tstart, "Transformer (tuned)")):
        model, cfg, trials = tune(kind, task, data, args, space, start, n_trials, budget, out)
        best_cfgs[kind] = {**cfg, "params": n_params(model),
                           "val_rmse_degC": float(trials["val_rmse_degC"].min()),
                           "trials_run": int(len(trials))}
        p = predict_nn(model, data, torch.from_numpy(te).to(device), cfg["lookback"], use_amp)
        preds[label] = task.to_degC(p.cpu().numpy())
        hists[label.split(" ")[0]] = pd.read_csv(os.path.join(out, f"{task.name}_{kind}_best_history.csv"))
        # original configuration (trial 0), for a tuned-vs-original comparison
        orig = trials[trials["trial"] == 0]
        if len(orig):
            best_cfgs[kind]["original_config_val_rmse_degC"] = float(orig["val_rmse_degC"].iloc[0])

    # ---- metrics on the shared test windows ----
    res = {name: metrics(p, true_te) for name, p in preds.items()}
    base = res["Persistence"]["rmse_overall"]
    table = pd.DataFrame([{"model": n, "rmse_degC": r["rmse_overall"], "mae_degC": r["mae_overall"],
                           "rmse_pooled_degC": r["rmse_pooled"],
                           "rmse_reduction_vs_persistence_pct": 100 * (1 - r["rmse_overall"] / base)}
                          for n, r in res.items()])
    table.to_csv(os.path.join(out, f"{task.name}_test_metrics.csv"), index=False)
    log(f"\n[{task.name}] test results ({len(te)} windows):\n" + table.round(4).to_string(index=False))

    per_step = pd.DataFrame({n: r["rmse_step"] for n, r in res.items()},
                            index=pd.Index(task.offsets, name="step"))
    per_step.to_csv(os.path.join(out, f"{task.name}_test_rmse_per_step.csv"))
    pd.DataFrame({n: r["mae_step"] for n, r in res.items()},
                 index=pd.Index(task.offsets, name="step")).to_csv(
        os.path.join(out, f"{task.name}_test_mae_per_step.csv"))
    np.savez_compressed(os.path.join(out, f"{task.name}_test_predictions.npz"),
                        origins=te, times=np.array(task.times[te].astype(str)), true=true_te,
                        **{n.replace(" ", "_").replace("(", "").replace(")", ""): p.astype(np.float32)
                           for n, p in preds.items()})

    entry = {"test_windows": int(len(te)), "val_windows": int(len(va)),
             "test_period": [str(task.times[te[0] + 1]), str(task.times[te[-1] + task.max_off])],
             "metrics": table.to_dict(orient="records"), "best_configs": best_cfgs,
             "ridge": ridge_info, "xgboost": xgb_info}

    if task.name == "main":
        plot_horizon(per_step, task.step_minutes, os.path.join(out, "main_rmse_vs_horizon.png"))
        plot_histories(hists, task.std_T, os.path.join(out, "main_loss_curves.png"))
        entry["rmse_at_100_min"] = {n: float(r["rmse_step"][9]) for n, r in res.items()}
    else:
        # second test period: the one used by the derinteke GitHub benchmark
        sub = task.times[te + 24] >= pd.Timestamp("2015-05-27")
        sub_rows = [{"model": n, "rmse_degC": float(np.sqrt(((p[sub] - true_te[sub]) ** 2).mean())),
                     "mae_degC": float(np.abs(p[sub] - true_te[sub]).mean())} for n, p in preds.items()]
        pd.DataFrame(sub_rows).to_csv(os.path.join(out, "day_test_metrics_from_2015-05-27.csv"), index=False)
        entry["from_2015_05_27"] = {"windows": int(sub.sum()), "metrics": sub_rows}
        log("[day] test from 2015-05-27:\n" + pd.DataFrame(sub_rows).round(4).to_string(index=False))
        plot_histories(hists, task.std_T, os.path.join(out, "day_loss_curves.png"))
    summary[task.name] = entry


def main():
    global LOG_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["main", "day", "all"], default="all")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--csv", default=None, help="path to jena_climate_2009_2016.csv (downloaded if omitted)")
    ap.add_argument("--trials-main", type=int, default=20)
    ap.add_argument("--trials-day", type=int, default=12)
    ap.add_argument("--budget-main", type=float, default=35, help="minutes of tuning per model, main task")
    ap.add_argument("--budget-day", type=float, default=8, help="minutes of tuning per model, day task")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--quick", action="store_true", help="tiny smoke test on a slice of the data")
    args = ap.parse_args()
    if args.quick:
        args.trials_main = args.trials_day = 2
        args.max_epochs, args.patience = 2, 1

    os.makedirs(args.out, exist_ok=True)
    LOG_FILE = open(os.path.join(args.out, "log.txt"), "a")
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    log(f"\n==== experiments.py started {time.strftime('%Y-%m-%d %H:%M:%S')} on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), torch {torch.__version__} ====")

    csv = args.csv
    if csv is None:
        fc.download_data()
        csv = fc.CSV_PATH
    df, bad, gaps = load_grid(csv, max_rows=60000 if args.quick else None)
    log(f"regular 10-min grid: {len(df)} rows; gaps in the raw data: {gaps}; "
        f"rows inside gaps longer than 30 min: {int(bad.sum())}")

    summary_path = os.path.join(args.out, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    summary["data"] = {"grid_rows": int(len(df)), "gaps": gaps, "unusable_rows": int(bad.sum())}
    if args.task in ("main", "all"):
        task = build_main_task(df, bad, l_eval=72 if args.quick else 288)
        run_task(task, args, args.out, device, summary)
        json.dump(summary, open(summary_path, "w"), indent=2, default=float)
    if args.task in ("day", "all"):
        task = build_day_task(df, bad)
        run_task(task, args, args.out, device, summary)
        json.dump(summary, open(summary_path, "w"), indent=2, default=float)
    summary["run"] = {"device": str(device),
                      "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                      "torch": torch.__version__,
                      "minutes_this_run": round((time.time() - t_start) / 60, 1)}
    json.dump(summary, open(summary_path, "w"), indent=2, default=float)
    log(f"\nAll done in {(time.time() - t_start) / 60:.1f} min. Results are in {args.out}")


if __name__ == "__main__":
    main()
