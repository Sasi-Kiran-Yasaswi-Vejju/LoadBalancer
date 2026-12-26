"""
G064 - Milestone 11: the DISPATCH agent's environment on the SCALING cluster, with the scaling agent
running inside it. This is where the two agents meet.

  step         one task arrives -> the dispatch agent picks a pool (least connections picks the replica)
  in between   every 5 simulated seconds the (frozen) scaling agent adds or removes replicas
  observation  the same 10 numbers as before (scheduling.make_obs); a pool's slots now count all its
               active replicas, so the agent sees when the scaler has added capacity
  reward       -( w_latency x task-seconds + w_drops per drop + w_overload per task sent to a full pool ) / 10
               weights from ADRS (adrs.DISPATCH_OBJECTIVES), exactly as in rl_env.py

A WIDE range of request rates (8-24 per second), so some episodes are quiet and some near the cliff.
harsh=True adds slow start-ups and more laptop hiccups (like scaler_env.py); the dispatch phase of
train_joint.py uses harsh=False (the fitted, realistic hiccups), because with harsh conditions a third
of the episodes missed the latency goal whatever the dispatcher did, and ADRS hit its ceiling at once.

Plain functions (env_reset, env_step); JointDispatchEnv is the thin class Gymnasium needs.
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"   # the half-size scaling cluster

import json
import random
import numpy as np
import gymnasium as gym

import workload
import scaling
import scale_sim as ss
import scaler_env as E
from scheduling import SERVER_IDS, admission, make_obs, shield

RATE_RANGE = (8.0, 24.0)
TRAIN_WINDOWS = E.TRAIN_WINDOWS          # (576, 900): the live test stretch (976-) stays unseen
REWARD_SCALE = 10.0
OBS_SIZE = 10


# ---------- BLOCK 1: start an episode ----------
def env_reset(windows, calib, forecasts, rng, weights, scaler, experiment=None, harsh=True,
              rate_range=RATE_RANGE, n_windows=60):
    if experiment is None:
        experiment = {"start": rng.randrange(TRAIN_WINDOWS[0], TRAIN_WINDOWS[1] - n_windows),
                      "n_windows": n_windows,
                      "base_rate": rng.uniform(*rate_range), "gain": 5.0, "window_seconds": 2.0,
                      "seed": rng.randrange(10 ** 9)}
    arrivals = workload.make_arrivals(windows, **experiment)
    state = ss.new_state(0)
    if harsh:
        state["hiccups"] = ss.make_hiccups(arrivals[-1]["t"], rng, E.HARSH_HICCUP)
        calib = dict(calib, startup_idle_s=calib["startup_busy_s"])       # always slow start-ups
    else:
        state["hiccups"] = ss.make_hiccups(arrivals[-1]["t"], rng)        # fitted to the live runs
    env = {"state": state, "arrivals": arrivals, "i": 0, "experiment": experiment, "forecasts": forecasts,
           "calib": calib, "rng": rng,
           "scaler": scaler, "scaler_memory": {}, "next_decision": scaling.SCALE_INTERVAL_S,
           "memory": {"rng": random.Random(rng.randrange(10 ** 9))}, "weights": dict(weights),
           "drops": 0, "shed": 0, "overloads": 0}
    move_clock(env, arrivals[0]["t"])
    return env, make_obs(arrivals[0], ss.pool_view(state["cluster"]))


def move_clock(env, until):
    # let time pass until `until`, letting the scaling agent act every 5 s on the way
    st = env["state"]
    while env["next_decision"] <= until:
        ss.advance(st, env["next_decision"])
        obs = ss.scaler_obs(st, env["experiment"], env["forecasts"])
        busy = max(o["util"] for o in obs["pools"].values())
        want = env["scaler"](obs, env["scaler_memory"])
        if ss.OVERLOAD_GUARD:
            want = scaling.react_to_queue(obs, want)                      # as live and in scale_sim.simulate
        ss.apply_scaling(st, want, env["rng"], env["calib"], busy)
        env["next_decision"] += scaling.SCALE_INTERVAL_S
    ss.advance(st, until)


# ---------- BLOCK 2: one dispatch decision ----------
def env_step(env, action):
    st, w = env["state"], env["weights"]
    task = env["arrivals"][env["i"]]
    view = ss.pool_view(st["cluster"])
    pool = shield(task, view, SERVER_IDS[int(action)], env["memory"])     # same guard as live
    area0 = st["area"]
    refused = ss.dispatch(st, task, lambda t, v, m: pool, env["memory"], env["rng"], env["calib"])
    if ss.OVERLOAD_GUARD:                    # the guard may have moved the task: judge the pool really used
        pool = admission(task, view, pool, st["gate"])[0]      # same view, so the gate does not change again
    overloaded = view[pool]["inflight"] >= view[pool]["slots"]
    shed = bool(refused) and refused["status"] == "shed"
    dropped = bool(refused) and not shed
    reward = 0.0
    if refused:                              # a shed request costs the same as a drop (as in summarise)
        env["shed" if shed else "drops"] += 1
        reward -= w["drops"]
    elif overloaded:
        env["overloads"] += 1
        reward -= w["overload"]

    env["i"] += 1
    done = env["i"] >= len(env["arrivals"])
    if not done:
        move_clock(env, env["arrivals"][env["i"]]["t"])
        obs = make_obs(env["arrivals"][env["i"]], ss.pool_view(st["cluster"]))
    else:
        st["metering"] = False
        ss.advance(st, st["now"] + 3600)            # let every task finish: its latency counts too
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
    reward -= w["latency"] * (st["area"] - area0)
    reward /= REWARD_SCALE

    info = {"pool": pool, "dropped": dropped, "shed": shed}
    if done:
        n = len(env["arrivals"])
        lat = sorted(j["finished"] - j["arrived"] for j in st["finished"])
        info.update({"p95_latency": lat[int(0.95 * (len(lat) - 1))] if lat else 0.0,
                     "drop_rate": (env["drops"] + env["shed"]) / n,     # ADRS: every request not served
                     "shed_rate": env["shed"] / n, "overload_rate": env["overloads"] / n,
                     "mean_latency": sum(lat) / len(lat) if lat else float("nan"),
                     "cpu_per_task": st["cpu_s"] / n})
    return obs, reward, done, info


# ---------- BLOCK 3: thin wrapper for Stable-Baselines3 ----------
class JointDispatchEnv(gym.Env):
    # gym.Env is a library class; only reset and step are filled in, both call the functions above

    def __init__(self, scaler, seed=0, harsh=True):
        self.windows = workload.load_windows()
        with open(ss.CALIB_PATH) as f:
            self.calib = json.load(f)
        ss.use_fitted_hiccups(self.calib)
        self.forecasts = scaling.load_forecasts()
        self.rng = random.Random(seed)
        self.scaler = scaler                      # the frozen scaling agent (a plain function)
        self.weights = None                       # set by the trainer (ADRS)
        self.observation_space = gym.spaces.Box(0.0, 2.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(SERVER_IDS))
        self.env = None
        self.harsh = harsh
        self.rate_range = RATE_RANGE              # a curriculum can change these between episodes
        self.n_windows = 60

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self.env, obs = env_reset(self.windows, self.calib, self.forecasts, self.rng, self.weights,
                                  self.scaler, harsh=self.harsh, rate_range=self.rate_range,
                                  n_windows=self.n_windows)
        return obs, {}

    def step(self, action):
        obs, reward, done, info = env_step(self.env, action)
        return obs, reward, done, False, info
