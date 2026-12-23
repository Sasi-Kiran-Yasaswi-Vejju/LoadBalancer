"""
G064 - Milestone 7a: forecast the Azure load so the scaling agent can act BEFORE a peak arrives.

Model: Auto-SARIMA with the daily cycle given as Fourier terms (sine/cosine columns).
       A plain seasonal ARIMA with a 288-step season (one day of 5-minute windows) is very slow;
       Fourier terms describe the same daily shape and fit in seconds.
Setup: fit on days 1-2, then walk forward one window at a time: at each window t, forecast the
       next 5 windows using only data before t, then add window t to the model and move on.
Check: compare with two simple forecasts - "same as last window" (naive) and
       "same as this time yesterday" (seasonal naive) - on day 4, which training never touches.

Run:
    python forecast.py          # about 2-5 minutes; writes forecast.csv
"""

import numpy as np
import pandas as pd
import pmdarima as pm

import workload

PERIOD = 288          # windows per day (24 h x 12 five-minute windows)
K = 4                 # Fourier pairs: 4 sine + 4 cosine columns describe the daily shape
FIT_WINDOWS = 576     # fit on the first 2 days
HORIZON = 5           # forecast 5 windows ahead (25 minutes of trace = 10 s of live demo)
TEST_FROM = 864       # day 4 starts here: used only for the final comparison
OUT_CSV = "forecast.csv"


# ---------- BLOCK 1: the data and the daily-cycle columns ----------
def load_series():
    return np.array([w["load"] for w in workload.load_windows()])


def fourier(start, n, period=PERIOD, k=K):
    # one row per window, 2k columns: sin and cos of the time of day at k speeds
    t = np.arange(start, start + n)
    cols = []
    for i in range(1, k + 1):
        cols.append(np.sin(2 * np.pi * i * t / period))
        cols.append(np.cos(2 * np.pi * i * t / period))
    return np.column_stack(cols)


# ---------- BLOCK 2: fit Auto-SARIMA once ----------
def fit(y):
    model = pm.auto_arima(
        y, X=fourier(0, len(y)),
        seasonal=False,               # the daily season is carried by the Fourier columns
        stepwise=True, max_p=3, max_q=3,
        suppress_warnings=True, error_action="ignore",
    )
    return model


# ---------- BLOCK 3: walk forward through the rest of the trace ----------
def walk_forward(y, model):
    rows = []
    for t in range(FIT_WINDOWS, len(y)):
        steps = min(HORIZON, len(y) - t)
        fc = model.predict(n_periods=steps, X=fourier(t, steps))
        row = {"window": t, "actual": y[t], "naive": y[t - 1],
               "snaive": y[t - PERIOD] if t >= PERIOD else np.nan}
        for h in range(HORIZON):
            row[f"f{h + 1}"] = float(fc[h]) if h < steps else np.nan   # forecast for window t+h
        rows.append(row)
        model.update(y[t:t + 1], X=fourier(t, 1))   # now window t is known: add it to the model
        if (t - FIT_WINDOWS) % 100 == 0:
            print(f"  window {t} / {len(y) - 1}", flush=True)
    return pd.DataFrame(rows)


# ---------- BLOCK 4: how good is it, compared with the simple forecasts? ----------
def evaluate(df, y):
    test = df[df["window"] >= TEST_FROM]
    print(f"\nDay-4 forecast error ({len(test)} windows), MAE in load units (1.0 = average load):")
    print(f"{'horizon':<10}{'Auto-SARIMA':>13}{'naive':>9}{'seasonal':>10}")
    for h in range(1, HORIZON + 1):
        # f{h} at window t predicts window t+h-1
        target = test["window"] + h - 1
        ok = target < len(y)
        actual = y[target[ok]]
        sarima = np.abs(test.loc[ok, f"f{h}"].values - actual).mean()
        naive = np.abs(y[test.loc[ok, "window"].values - 1] - actual).mean()
        snaive = np.abs(y[target[ok].values - PERIOD] - actual).mean()
        print(f"{'t+' + str(h - 1):<10}{sarima:>13.4f}{naive:>9.4f}{snaive:>10.4f}")
    print("(naive = 'same as the window before'; seasonal = 'same as this time yesterday')")


if __name__ == "__main__":
    y = load_series()
    print(f"{len(y)} windows. Fitting Auto-SARIMA on the first {FIT_WINDOWS} (days 1-2) ...")
    model = fit(y[:FIT_WINDOWS])
    print(f"  chosen model: ARIMA{model.order} with {2 * K} Fourier columns for the daily cycle")
    print(f"Walking forward through windows {FIT_WINDOWS}-{len(y) - 1} ...")
    df = walk_forward(y, model)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")
    evaluate(df, y)
