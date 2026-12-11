# Multivariate Time-Series Forecasting

Forecasts temperature up to 4 hours ahead (24 steps of 10 minutes) from 19
features built from 14 weather sensors, using up to 48 hours of history.
Compares tuned LSTM and Transformer models with four baselines: persistence,
seasonal naive, ridge regression and gradient boosting (XGBoost). A second
task repeats a published 24 hours ahead benchmark so the numbers can be
compared one to one.

Dataset: Jena Climate 2009-2016 (Max Planck Institute for Biogeochemistry),
14 weather variables recorded every 10 minutes.

## Results (version 2: tuned models and stronger baselines)

Produced by `experiments.py` on a Colab T4 GPU (86 minutes in total). All
models of a task are scored on exactly the same test windows. Files are in
`results_v2/`.

### Task 1: temperature 1 to 24 steps (10 min to 4 h) ahead

Test period 14 Mar 2016 to 31 Dec 2016, 41,298 windows. RMSE is the mean of
the 24 per-step RMSEs.

| Model | RMSE (deg C) | MAE (deg C) | RMSE vs persistence |
|-------|:-----------:|:-----------:|:-------------------:|
| Persistence (last value) | 1.873 | 1.394 | baseline |
| Seasonal naive (same time yesterday) | 3.100 | 2.381 | 65% worse |
| Ridge regression on the input window | 1.016 | 0.747 | 45.8% lower |
| XGBoost, one model per step | **0.884** | **0.636** | **52.8% lower** |
| LSTM, tuned | 0.902 | 0.657 | 51.8% lower |
| Transformer, tuned | 0.893 | 0.648 | 52.3% lower |

![RMSE vs horizon](results_v2/main_rmse_vs_horizon.png)

What the numbers say:

- Every learned model beats persistence by a wide margin (Diebold-Mariano
  test, p < 1e-60). The gain grows with the horizon: at 4 h ahead the
  Transformer's RMSE is 1.32 deg C against 3.29 deg C for persistence.
- XGBoost, the LSTM and the Transformer are within 2% of each other. XGBoost
  and the Transformer are statistically tied (p = 0.94); the Transformer is
  about 1% better than the LSTM (p = 0.02); XGBoost against the LSTM is not
  significant at the 5% level (p = 0.09).
- Ridge regression, a linear model on the same 48 h window, is clearly worse
  (p < 1e-23), so the nonlinear models do add value.
- Tuning helped a little: the best configuration lowered validation RMSE by
  1.9% for the LSTM and 1.3% for the Transformer compared with the original
  settings. The Transformer search stopped at 7 of 20 trials when its time
  budget ran out.

Best configurations (chosen on the validation set only):

| Model | Lookback | Architecture | Dropout | Learning rate | Parameters |
|-------|:--------:|--------------|:-------:|:-------------:|:----------:|
| LSTM | 288 (48 h) | 1 layer, 128 units | 0.3 | 5e-4 | 79,384 |
| Transformer | 72 (12 h) | 2 layers, d_model 128, 2 heads | 0.1 | 5e-4 | 270,616 |
| Ridge | 288 (48 h) | alpha 1e-6 (relative) | | | |
| XGBoost | 50 engineered features | max depth 8 | | | |

Training curves of the best LSTM and Transformer:

![Loss curves v2](results_v2/main_loss_curves.png)

### Task 2: 24 hours ahead, the benchmark from *Deep Learning with Python*

Same setup as Chollet's book: hourly data, 120 hours (5 days) of input, the
temperature 24 hours after the end of the input, 50/25/25 chronological
split. Test period 2015 to 2016, 17,292 windows.

| Model | Test MAE (deg C) | Test RMSE (deg C) |
|-------|:----------------:|:-----------------:|
| Persistence (this repo) | 2.615 | 3.421 |
| Persistence (book) | 2.62 | |
| LSTM with recurrent dropout (book) | 2.45 | |
| Stacked GRU (book, best reported) | 2.39 | |
| Ridge regression (this repo) | 2.407 | 3.060 |
| XGBoost (this repo) | **2.290** | **2.921** |
| LSTM, tuned (this repo) | 2.292 | 2.929 |
| Transformer, tuned (this repo) | 2.327 | 2.951 |

- The persistence baseline gives 2.615 deg C against 2.62 deg C in the book,
  which confirms that the test setup is the same.
- The tuned LSTM reaches 2.29 deg C MAE, 4% lower than the best result in the
  book (2.39 deg C) and 6% lower than its LSTM (2.45 deg C).
- XGBoost, LSTM and Transformer are statistically tied here (all p > 0.27).

## Results (version 1: original run)

The first version (`forecast.py`, results in `results/`) trained one LSTM and
one Transformer with fixed settings and compared them only with persistence.
Its numbers are on a slightly different test set (41,855 windows; the time
gaps in the data were not handled), so they are kept for reference only.

| Model | RMSE (deg C) | MAE (deg C) |
|-------|:-----------:|:-----------:|
| Persistence | 1.864 | 1.383 |
| LSTM | 0.934 | 0.676 |
| Transformer | 0.906 | 0.657 |

![RMSE vs horizon v1](results/rmse_vs_horizon.png)
![Training and validation loss v1](results/loss_curves.png)

Sample forecasts of version 1:

![LSTM sample forecast](results/sample_forecast_lstm.png)
![Transformer sample forecast](results/sample_forecast_transformer.png)

## How to run

**Version 2 on a free Colab GPU (recommended):** open
[notebooks/colab_experiments.ipynb](https://colab.research.google.com/github/srijal20/timeseries-forecasting/blob/main/notebooks/colab_experiments.ipynb),
choose Runtime > Change runtime type > T4 GPU, then Run all. It takes about
1.5 hours and saves the results to Google Drive (or downloads a zip).

**Version 2 on your own machine:**

```bash
pip install -r requirements.txt
python experiments.py --task all --out results_v2   # a GPU is strongly recommended
python significance.py --results results_v2          # Diebold-Mariano tests
python experiments.py --task all --out /tmp/check --quick   # 5 minute CPU smoke test
```

If a run stops, start the same command again: finished trials and baselines
are read back from the output folder and skipped.

**Version 1:**

```bash
python forecast.py
```

The scripts download the dataset on first run (~13.5 MB zip) from Google's
public TensorFlow datasets bucket and cache it in `data/`. On a laptop CPU
version 1 took about 9 hours 20 minutes.

## Method

1. **Regular time grid**: the raw file has 327 duplicate timestamps and 5 time
   gaps, the longest about 3 days (October 2016, inside the test period).
   Data is put on a regular 10-minute grid; gaps up to 30 minutes are filled
   by linear interpolation, and every window that touches a longer gap is
   dropped.
2. **Features**: wind speed and direction become x and y vector components
   (computed before interpolation, because an angle cannot be interpolated
   across 0/360 degrees); wind speeds of -9999 (a sensor fault code) are
   clipped to 0; time of day and time of year are encoded as sine and cosine.
   19 features in total.
3. **Chronological split**: 70/20/10 for task 1 and 50/25/25 for task 2,
   never shuffled across the split. Scaling statistics come from the
   training part only.
4. **Same test windows for every model**: test windows are defined with the
   longest lookback in the search (48 h), so models with shorter lookbacks are
   scored on the same targets.
5. **Baselines**: persistence; seasonal naive; ridge regression on the
   flattened window (lookback and regularization chosen on validation);
   XGBoost with one model per forecast step, trained on the change from the
   last value, using current values, lagged temperatures, recent changes and
   rolling statistics (tree depth chosen on validation).
6. **Tuning**: random search for the LSTM and the Transformer over lookback,
   size, depth, dropout and learning rate, with early stopping (patience 4,
   at most 30 epochs) on validation MSE. Trial 0 is always the original
   version 1 configuration.
7. **Evaluation**: RMSE and MAE in deg C for every forecast step, and
   Diebold-Mariano tests on squared errors with Newey-West variance (lag of
   one day of windows for task 1, two days for task 2).

## Files

```
experiments.py               Version 2: grid, baselines, tuning, both tasks
significance.py              Diebold-Mariano tests on saved test predictions
notebooks/colab_experiments.ipynb   Runs version 2 on a Colab GPU
forecast.py                  Version 1 training / evaluation script
test_pipeline.py             Smoke test of version 1 on synthetic data
results_v2/                  Version 2 metrics, trial logs, plots, summary.json
results/                     Version 1 plots and per-epoch loss CSVs
requirements.txt             Dependencies
data/                        Dataset cache (git-ignored, auto-downloaded)
```

Trained weights (`*.pt`) and the test prediction files (`*_test_predictions.npz`,
about 12 MB) are written by `experiments.py` and are not committed.

## Challenges and learnings

- **Gaps in the time series**: a 3-day gap inside the test period meant some
  version 1 test windows joined data that was days apart. Version 2 uses a
  regular grid and drops those windows.
- **Circular variables**: wind direction and time are turned into vector and
  sine/cosine form, so that nearby physical states are nearby numbers.
- **No look-ahead**: chronological split, training-only scaling, shuffling
  only inside the training set, and all tuning done on the validation set.
- **Fair comparison**: all models are scored on the same windows, and the
  task 2 baseline reproduces the book's number (2.615 against 2.62 deg C)
  before any model is compared with it.
- **Strong baselines change the story**: a well-featured XGBoost model matches
  the tuned LSTM and Transformer. Going from persistence to any learned model
  cut the error by about half; the choice between the learned models changed
  it by about 1 to 2%.
- **Tuning gains are small but real**: about 1 to 2% on validation, which
  shows the original settings were already reasonable.
- **Metric choice**: percentage error (MAPE) is not used. Celsius has no true
  zero, so temperatures near 0 deg C make MAPE explode.
- **Compute**: version 1 took 9 hours 20 minutes on a laptop CPU. Gathering
  windows by index on the GPU, mixed precision and early stopping let version
  2 run 50 neural network trainings plus all baselines in 86 minutes on a T4.

## Extending this further

- Several random seeds per final model, to separate model differences from
  run-to-run noise
- A larger tuning budget for the Transformer (only 7 of 20 trials ran)
- Probabilistic forecasts (quantiles) instead of point forecasts
- Planned future inputs as model inputs, as needed for model predictive control
