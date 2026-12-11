"""
Diebold-Mariano tests on the saved test predictions of experiments.py.

For each pair of models it compares the squared forecast error, averaged over
the forecast steps of each test window. The variance of the mean loss
difference uses a Newey-West (HAC) estimate, because errors of neighbouring
windows are strongly correlated (overlapping windows, persistent weather).

    python significance.py --results results_v2

Writes <results>/significance.csv. A negative z means the first model of the
pair has the smaller error.
"""
import argparse
import itertools
import math
import os

import numpy as np
import pandas as pd

HAC_LAG = {"main": 144, "day": 48}  # one day of 10-minute windows; two days of hourly windows


def newey_west_var_of_mean(d, lag):
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v / n


def dm_test(loss_a, loss_b, lag):
    d = loss_a - loss_b
    z = d.mean() / math.sqrt(newey_west_var_of_mean(d, lag))
    p = math.erfc(abs(z) / math.sqrt(2))  # two-sided normal p-value
    return z, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    args = ap.parse_args()
    rows = []
    for task, lag in HAC_LAG.items():
        path = os.path.join(args.results, f"{task}_test_predictions.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        true = z["true"]
        models = [k for k in z.files if k not in ("origins", "times", "true")]
        loss = {m: ((z[m] - true) ** 2).mean(axis=1) for m in models}
        for a, b in itertools.combinations(models, 2):
            stat, p = dm_test(loss[a], loss[b], lag)
            rows.append({"task": task, "model_a": a, "model_b": b, "dm_z": round(stat, 3),
                         "p_value": p, "hac_lag": lag, "windows": len(true)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.results, "significance.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
