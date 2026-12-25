"""
G064 - Milestone 7b: scaling policies. Each one is a plain function:

    scaler(obs, memory) -> {pool: number of replicas wanted}

  obs = {"pools": {"cpu-1": {"util": 0.82, "replicas": 1, "max": 2}, ...},
         "rate_now": 17.3,          requests per second during the last interval
         "rate_forecast": 21.0}     requests per second expected next (from Auto-SARIMA)

  util = tasks in flight / slots of the running replicas, averaged over the last interval
         (1.0 = every slot busy; above 1.0 = tasks are queueing)
"""

import csv
import os

import workload
from config import CONFIG

SCALE_INTERVAL_S = CONFIG["scaling"]["interval_s"]      # the scaler decides every 5 s (overload can build up within 10 s)
MAX_REPLICAS = 2            # per pool (the always-on server + one extra)
MIN_REPLICAS = 1
TARGET = CONFIG["scaling"]["target_busy"]                # aim for pools that are 60% busy (Kubernetes' default target is similar)
STABILIZE = CONFIG["scaling"]["stabilize"]               # remove a replica only if the last 6 recommendations (30 s) ALL said fewer.
                            # Adding is immediate. Without this, a new replica halves the pool's load,
                            # the rule sees "idle" and removes it again ("flapping").


# ---------- BLOCK 1: forecasts and request rates ----------
def load_forecasts(path="forecast.csv"):
    # window -> forecast of the load for the next 5 windows (from forecast.py)
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[int(row["window"])] = [float(row[f"f{h}"]) for h in range(1, 6) if row[f"f{h}"] != ""]
    return out


def expected_rate(load, base_rate, gain, max_rate=None):
    # the same formula workload.py uses to turn Azure load into requests per second (cap included)
    return workload.window_rate(load, base_rate, gain, max_rate)


# ---------- BLOCK 2: the scaling policies ----------
def clamp(n):
    return max(MIN_REPLICAS, min(MAX_REPLICAS, n))


def hpa_rule(obs, memory, busy):
    # Kubernetes' formula: desired = ceil(current replicas x busy / target)
    #   e.g. 1 replica at 90% busy -> ceil(1 x 0.9 / 0.6) = 2 replicas
    #        2 replicas at 25% busy -> ceil(2 x 0.25 / 0.6) = 1 replica (but only after 30 s of agreement)
    import math
    history = memory.setdefault("history", {})
    want = {}
    for p, o in obs["pools"].items():
        n = o["replicas"]
        rec = clamp(math.ceil(n * busy[p] / TARGET - 1e-9))
        h = history.setdefault(p, [])
        h.append(rec)
        del h[:-STABILIZE]
        if rec > n:
            want[p] = rec                      # scale up straight away
        elif len(h) == STABILIZE and max(h) < n:
            want[p] = max(h)                   # scale down only when the whole window agrees
        else:
            want[p] = n
    return want


def scaler_fixed(obs, memory):
    # never scale: one replica per pool (the cluster you have been using so far)
    return {p: o["replicas"] for p, o in obs["pools"].items()}


def scaler_all_on(obs, memory):
    # always the maximum: best latency, highest cost
    return {p: MAX_REPLICAS for p in obs["pools"]}


def scaler_threshold(obs, memory):
    # reactive (like the Kubernetes Horizontal Pod Autoscaler): uses how busy the pool WAS
    return hpa_rule(obs, memory, {p: o["util"] for p, o in obs["pools"].items()})


def scaler_forecast(obs, memory):
    # proactive: uses how busy the pool is EXPECTED to be (Auto-SARIMA forecast of the request rate).
    # Takes the larger of "now" and "expected", so it never removes capacity a peak still needs.
    growth = obs["rate_forecast"] / max(obs["rate_now"], 1e-6)
    return hpa_rule(obs, memory, {p: max(o["util"], o["util"] * growth) for p, o in obs["pools"].items()})


QUEUE_ADD = CONFIG["scaling"]["queue_add"]      # tasks queued per slot
QUEUE_KEEP = CONFIG["scaling"]["queue_keep"]


def react_to_queue(obs, want):
    # safety net around ANY scaler: a pool with a long queue gets its extra replica now, and no pool
    # loses one while tasks are still queueing
    out = dict(want)
    for p, o in obs["pools"].items():
        if o["queue"] >= QUEUE_ADD:
            out[p] = MAX_REPLICAS
        elif o["queue"] > QUEUE_KEEP:
            out[p] = max(want[p], o["replicas"])
    return out


# ---------- BLOCK 3: the learned scaler (Milestone 7c) ----------
SCALER_PATH = "ppo_scaler.zip"
POOLS = ["cpu-1", "gpu-1", "storage-1", "io-1"]
FEATURES = 21


def scaler_features(obs, memory):
    # what the RL scaler sees - ALL pools at once (the rules look at one pool at a time):
    #   per pool: busy level (log scale), busy change since last decision, has 2 replicas, is starting
    #   global:   request rate now, forecast, forecast minus now, busiest pool, starting anywhere
    import math
    import numpy as np
    prev = memory.get("prev_util", {})
    f = []
    for p in POOLS:
        o = obs["pools"][p]
        u = min(o["util"], 8.0)
        f += [math.log1p(u) / math.log1p(8.0),
              max(-1.0, min(1.0, (u - prev.get(p, u)) / 2.0)),
              1.0 if o["replicas"] >= 2 else 0.0,
              1.0 if o.get("starting", 0) else 0.0]
    memory["prev_util"] = {p: min(obs["pools"][p]["util"], 8.0) for p in POOLS}
    busiest = max(min(obs["pools"][p]["util"], 8.0) for p in POOLS)
    f += [obs["rate_now"] / 30.0, obs["rate_forecast"] / 30.0,
          max(-1.0, min(1.0, (obs["rate_forecast"] - obs["rate_now"]) / 10.0)),
          math.log1p(busiest) / math.log1p(8.0),
          1.0 if any(obs["pools"][p].get("starting", 0) for p in POOLS) else 0.0]
    return np.array(f, dtype=np.float32)


def action_to_want(obs, action):
    # action per pool: 0 = remove one, 1 = keep, 2 = add one
    return {p: clamp(obs["pools"][p]["replicas"] + int(a) - 1) for p, a in zip(POOLS, action)}


_SCALER_CACHE = {}
SCALER_FILES = {"rl": SCALER_PATH,                       # Milestone 7c (simple CPU-weight rule)
                "rl_fixed": "ppo_scaler_fixed.zip",      # Milestone 10, weights frozen
                "rl_adrs": "ppo_scaler_adrs.zip",        # Milestone 10, paper's ADRS
                "rl_joint": "ppo_joint.zip"}             # Milestone 11, trained with the DQN dispatcher


def rl_scaler_from(path):
    def scaler(obs, memory):
        if "model" not in memory:
            key = (path, os.path.getmtime(path))
            if key not in _SCALER_CACHE:
                from stable_baselines3 import PPO
                _SCALER_CACHE[key] = PPO.load(path, device="cpu")
            memory["model"] = _SCALER_CACHE[key]
        action, _ = memory["model"].predict(scaler_features(obs, memory), deterministic=True)
        return action_to_want(obs, action)
    return scaler


scaler_rl = rl_scaler_from(SCALER_PATH)


SCALERS = {
    "fixed": scaler_fixed,
    "all_on": scaler_all_on,
    "threshold": scaler_threshold,
    "forecast": scaler_forecast,
    "rl": scaler_rl,
    "rl_fixed": rl_scaler_from(SCALER_FILES["rl_fixed"]),
    "rl_adrs": rl_scaler_from(SCALER_FILES["rl_adrs"]),
    "rl_joint": rl_scaler_from(SCALER_FILES["rl_joint"]),
}


def register_scaler_files():
    # every other trained scaler runs by its file name: ppo_joint_s4.zip -> "rl_joint_s4"
    import glob
    for path in sorted(glob.glob("ppo_*.zip")):
        stem = path[:-4]
        if "candidate" in stem or stem.endswith("_last") or path in SCALER_FILES.values():
            continue
        name = "rl_" + stem[len("ppo_"):].replace("scaler_", "")
        if name not in SCALERS:
            SCALER_FILES[name] = path
            SCALERS[name] = rl_scaler_from(path)


register_scaler_files()
