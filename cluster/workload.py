"""
G064 - Milestone 3: turn the Azure V2 load curve into a stream of requests.

Azure V2 tells us HOW BUSY the cloud was every 5 minutes (and split by VM category).
We turn that into: how many requests arrive per second, and which applications they are.
"""

import random
import pandas as pd

AZURE_CSV = "../azure_v2/azure_v2_load_5min.csv"

# Which applications each Azure VM category produces (shares add up to 1)
CATEGORY_MIX = {
    "Interactive":       {"web": 0.7, "stream": 0.3},
    "Delay-insensitive": {"analytics": 0.5, "backup": 0.3, "ml": 0.2},
    "Unknown":           {"web": 0.2, "analytics": 0.2, "ml": 0.2, "backup": 0.2, "stream": 0.2},
}

# Average size of each application's task (work units, as understood by the servers)
MEAN_WORK = {"web": 200, "analytics": 300, "ml": 400, "backup": 300, "stream": 100}


# ---------- BLOCK 1: read the Azure summary into a list of 5-minute windows ----------
def load_windows(path=AZURE_CSV):
    d = pd.read_csv(path)

    # drop readings that were cut in half at a file boundary (far fewer VMs than normal)
    vms = d.groupby("timestamp")["n_vms"].sum()
    complete = vms[vms >= 0.9 * vms.median()].index
    d = d[d["timestamp"].isin(complete)]

    # one row per timestamp, one column per category
    table = d.pivot_table(index="timestamp", columns="category",
                          values="total_cpu", aggfunc="sum").fillna(0)
    totals = table.sum(axis=1)
    mean_total = totals.mean()

    windows = []
    for ts, row in table.iterrows():
        windows.append({
            "timestamp": int(ts),
            "load": float(row.sum() / mean_total),                  # 1.0 = an average window
            "shares": {c: float(row[c] / row.sum()) for c in table.columns},
        })
    return windows


# ---------- BLOCK 2: pick the application for one request ----------
def pick_job_kind(shares, rng):
    categories = list(shares)
    category = rng.choices(categories, weights=[shares[c] for c in categories])[0]
    mix = CATEGORY_MIX.get(category, CATEGORY_MIX["Unknown"])
    return rng.choices(list(mix), weights=list(mix.values()))[0]


# ---------- BLOCK 3: build the full arrival schedule ----------
def window_rate(load, base_rate, gain, max_rate=None):
    # requests per second in one window; max_rate protects the cluster from more than it can serve
    rate = max(1.0, base_rate * (1 + gain * (load - 1)))
    return rate if max_rate is None else min(rate, max_rate)


def make_arrivals(windows, start=0, n_windows=60, base_rate=20.0, gain=5.0,
                  window_seconds=2.0, seed=42, max_rate=None):
    """
    base_rate      requests per second in an average window
    gain           Azure's total load only moves about +-10% (225,000 VMs average out),
                   so we stretch the ups and downs by `gain` to make them visible
    window_seconds how many real seconds one 5-minute Azure window lasts (time compression)
    max_rate       a window that would be busier than this is scaled down to it (None = no cap)
    """
    rng = random.Random(seed)
    arrivals = []
    task_id = 0
    for w_index in range(start, min(start + n_windows, len(windows))):
        w = windows[w_index]
        rate = window_rate(w["load"], base_rate, gain, max_rate)
        window_start = (w_index - start) * window_seconds
        t = window_start
        while True:
            t += rng.expovariate(rate)          # random gap between arrivals (Poisson process)
            if t >= window_start + window_seconds:
                break
            kind = pick_job_kind(w["shares"], rng)
            work = max(20, int(MEAN_WORK[kind] * rng.lognormvariate(0, 0.5)))
            arrivals.append({"task_id": task_id, "t": round(t, 4), "window": w_index,
                             "job_kind": kind, "work_units": work})
            task_id += 1
    return arrivals


if __name__ == "__main__":
    ws = load_windows()
    print(f"{len(ws)} complete windows, load from {min(w['load'] for w in ws):.3f} "
          f"to {max(w['load'] for w in ws):.3f}")
    arr = make_arrivals(ws)
    kinds = {}
    for a in arr:
        kinds[a["job_kind"]] = kinds.get(a["job_kind"], 0) + 1
    print(f"{len(arr)} requests over {arr[-1]['t']:.0f} s; mix = {kinds}")
