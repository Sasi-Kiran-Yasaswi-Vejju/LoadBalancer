"""
G064 - Milestone 5: the simulator as an RL environment (one decision = one step).

  state (observation)  4 server loads (in flight / slots) + job type (5) + task size   = 10 numbers
  action               which server gets this task: 0=cpu-1, 1=gpu-1, 2=storage-1, 3=io-1
  reward               -( w_latency x tasks-in-system x seconds until the next arrival
                          + w_drops    per dropped task
                          + w_overload per task sent to a server with no free slot ), all divided by 10
                       The weights come from ADRS (adrs.py, Milestone 9). The old fixed reward of DQN v4
                       is w_latency 1, w_drops 20, w_overload 0 (FIXED_V4_WEIGHTS).
  shield               the agent's choice passes through the same safety guard as live (scheduling.shield)
  slowdowns            30% of the episodes include a random period where the whole laptop is 3-10x
                       slower (we saw this live), so the agent learns to spread work when a server backs up

Why that reward: adding it up over an episode gives exactly MINUS the total latency of all tasks
(Little's law). So maximising reward = minimising latency, without waiting for each task to finish.

The logic is in plain functions (env_reset, env_step). Gymnasium needs a class, so ClusterEnv at the
bottom is only a thin wrapper that calls those functions.
"""

import json
import random
import numpy as np
import gymnasium as gym

import workload
import simulator as sim
import random as _random
from scheduling import SERVER_IDS, make_obs, shield

EPISODE_TASKS = 300          # decisions per episode (the paper's 300 steps)
DROP_PENALTY = 20.0          # a drop costs 20 task-seconds. With only 2, the agent learned to dump
                             # work on gpu-1 during slowdowns: drops were cheaper than waiting (reward hacking)
TRAIN_WINDOWS = (0, 860)     # about days 1-3 of the Azure trace are used for training ...
TEST_WINDOWS = (870, 1150)   # ... and day 4 is kept apart for testing
OBS_SIZE = 10
FIXED_V4_WEIGHTS = {"latency": 1.0, "drops": DROP_PENALTY, "overload": 0.0}
REWARD_SCALE = 10.0          # rewards are divided by 10: smaller numbers make DQN learn more steadily
SLOWDOWN_CHANCE = 0.3        # 30% of training episodes contain one "laptop got busy" event ...
SLOWDOWN_FACTOR = (3.0, 10.0)  # ... that makes everything 3-10x slower ...
SLOWDOWN_LENGTH = (3.0, 12.0)  # ... for 3-12 seconds (what we saw live)


# ---------- BLOCK 1: start an episode ----------
def env_reset(windows, calib, rng, window_range, slowdowns=True, weights=None):
    start = rng.randrange(window_range[0], window_range[1] - 40)
    arrivals = workload.make_arrivals(windows, start=start, n_windows=40,
                                      base_rate=10.0, gain=5.0, window_seconds=2.0,
                                      seed=rng.randrange(10 ** 9))[:EPISODE_TASKS]
    events = []
    if slowdowns and rng.random() < SLOWDOWN_CHANCE:
        length = rng.uniform(*SLOWDOWN_LENGTH)
        begin = rng.uniform(arrivals[0]["t"], max(arrivals[0]["t"], arrivals[-1]["t"] - length))
        events.append({"start": begin, "end": begin + length, "factor": rng.uniform(*SLOWDOWN_FACTOR)})
    state = {"cluster": sim.new_cluster(), "arrivals": arrivals, "i": 0, "now": arrivals[0]["t"],
             "finished": [], "calib": calib, "drops": 0, "overloads": 0, "total_reward": 0.0,
             "events": events, "weights": dict(weights or FIXED_V4_WEIGHTS),
             "memory": {"rng": _random.Random(rng.randrange(10 ** 9))}}
    return state, make_obs(arrivals[0], sim.view_of(state["cluster"]))


# ---------- BLOCK 2: one decision ----------
def env_step(state, action):
    task = state["arrivals"][state["i"]]
    view = sim.view_of(state["cluster"])
    server = shield(task, view, SERVER_IDS[action], state["memory"])   # same safety guard as live
    w = state["weights"]
    reward = 0.0

    overloaded = view[server]["inflight"] >= view[server]["slots"]     # no free slot: the task must wait
    job = sim.place_task(state["cluster"], server, task, state["now"], state["calib"])
    if job is None:
        state["drops"] += 1
        reward -= w["drops"]
    elif overloaded:
        state["overloads"] += 1
        reward -= w["overload"]

    state["i"] += 1
    stats = {"area": 0.0}
    done = state["i"] >= len(state["arrivals"])
    if not done:
        t_next = state["arrivals"][state["i"]]["t"]
        state["cluster"]["_slowdown"] = sim.slowdown_at(state["events"], state["now"])
        sim.advance(state["cluster"], state["now"], t_next, state["finished"], state["calib"], stats)
        state["now"] = t_next
        obs = make_obs(state["arrivals"][state["i"]], sim.view_of(state["cluster"]))
    else:
        # last task placed: let everything finish so its latency is counted too
        state["cluster"]["_slowdown"] = 1.0
        sim.advance(state["cluster"], state["now"], float("inf"), state["finished"], state["calib"], stats)
        obs = np.zeros(OBS_SIZE, dtype=np.float32)

    reward -= w["latency"] * stats["area"]
    reward /= REWARD_SCALE
    state["total_reward"] += reward
    info = {"server": server, "dropped": job is None}
    if done:
        lat = [j["finished"] - j["arrived"] for j in state["finished"]]
        n = len(state["arrivals"])
        info["mean_latency"] = sum(lat) / len(lat) if lat else float("nan")
        info["drops"] = state["drops"]
        # the three numbers ADRS checks against its goals
        info["p95_latency"] = sorted(lat)[int(0.95 * (len(lat) - 1))] if lat else 0.0
        info["drop_rate"] = state["drops"] / n
        info["overload_rate"] = state["overloads"] / n
    return obs, reward, done, info


# ---------- BLOCK 3: thin wrapper so Stable-Baselines3 can use it ----------
class ClusterEnv(gym.Env):
    # gym.Env is a library class; we only fill in the two methods it requires (reset, step)

    def __init__(self, split="train", seed=0):
        self.windows = workload.load_windows()
        with open(sim.CALIBRATION_PATH) as f:
            self.calib = json.load(f)
        self.window_range = TRAIN_WINDOWS if split == "train" else TEST_WINDOWS
        self.rng = random.Random(seed)
        self.observation_space = gym.spaces.Box(0.0, 2.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(SERVER_IDS))
        self.state = None
        self.weights = dict(FIXED_V4_WEIGHTS)     # the trainer replaces these between episodes (ADRS)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self.state, obs = env_reset(self.windows, self.calib, self.rng, self.window_range,
                                    weights=self.weights)
        return obs, {}

    def step(self, action):
        obs, reward, done, info = env_step(self.state, int(action))
        return obs, reward, done, False, info     # (obs, reward, terminated, truncated, info)
