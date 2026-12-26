"""
G064 - Task 10: a DISPATCH agent that can learn on the scaling cluster, trained with PPO.

Fine-tuning the DQN there failed (README section 4, M11): its Q-values were about 30x off the returns of
the new environment. PPO's decisions do not depend on the size of its value estimates, each update is
clipped, and the rewards are normalised (VecNormalize), so a change of scale cannot scramble the agent.

  partner      ppo_joint.zip (the live scaling agent), frozen
  environment  joint_env.py with the overload guard ON, because live always runs it
  reward       as before, with ADRS after every episode (start weights from config.json)

  warm      1. copy the decisions of dqn_adrs_s2 into a PPO network (supervised, "behaviour cloning")
            2. let only the value network learn for a while, the decisions stay frozen
            3. normal PPO with small steps
  continue  go on from ppo_dispatch.zip with a longer horizon (gamma 0.995)
  scratch   a new PPO network

The best snapshot on validation seeds 1-2 is kept. The verdict uses OTHER seeds (3-12) and the unseen live
test stretch (20-49): PASS = at least 1% better than dqn_adrs_s2 + ppo_joint on both.

Run:
    python train_ppo_dispatch.py warm                    # attempt 1, at most 25 minutes -> ppo_dispatch.zip
    python train_ppo_dispatch.py continue                # attempt 2 -> ppo_dispatch_2.zip
    python train_ppo_dispatch.py scratch                 # attempt 2, the other choice -> ppo_dispatch_2.zip
    python train_ppo_dispatch.py verdict ppo_dispatch.zip
    options: minutes=1 out=smoke.zip                     # a quick check that everything runs

live_learner.py uses short_phase() to keep a PPO dispatcher learning while the system runs.
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"   # BEFORE anything imports scheduling

import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import adrs as A
from awake import keep_awake
import fast_policy as F
import joint_env as J
import scale_sim as ss
import scaling
import train_joint as T
from scheduling import POLICIES, SERVER_IDS

TEACHER, SCALER = "dqn_adrs_s2.zip", "ppo_joint.zip"
MINUTES = 25.0
N_ENVS = 8
CLONE_STEPS = 200_000           # decisions of the DQN to copy
CLONE_EPS = 0.10                # some random ones, so the copy also sees states the DQN avoids
CLONE_LIMIT = 1.03              # the copy may score at most 3% worse than the DQN
VALUE_STEPS = 200_000           # only the value network learns
EVAL_EVERY = 200_000
SETTINGS = {"warm":     {"learning_rate": 1e-4, "clip_range": 0.1, "gamma": 0.99,  "seed": 1},
            "continue": {"learning_rate": 1e-4, "clip_range": 0.1, "gamma": 0.995, "seed": 2},
            "scratch":  {"learning_rate": 3e-4, "clip_range": 0.2, "gamma": 0.99,  "seed": 2}}


# ---------- BLOCK 1: the environments and a new PPO agent ----------
def make_envs(scaler_fn, weights, seed):
    envs = [J.JointDispatchEnv(scaler_fn, seed=1000 * seed + i, harsh=False) for i in range(N_ENVS)]
    for e in envs:
        e.weights = dict(weights)
    vec = DummyVecEnv([lambda e=e: e for e in envs])
    return envs, VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=0.99)


def new_ppo(vec, cfg):
    vec.gamma = cfg["gamma"]
    return PPO("MlpPolicy", vec, n_steps=2048, batch_size=512, n_epochs=5, gae_lambda=0.95, ent_coef=0.001,
               policy_kwargs={"net_arch": [64, 64]}, device="cpu", verbose=0, **cfg)


# ---------- BLOCK 2: warm start ----------
def teacher_decisions(env, layers, steps, seed):
    # the DQN runs the cluster (10% random moves); store what it saw and what it WOULD choose
    rng = np.random.default_rng(seed)
    seen, chosen = [], []
    obs, _ = env.reset()
    for _ in range(steps):
        a = int(np.argmax(F.forward(layers, obs)))
        seen.append(obs)
        chosen.append(a)
        obs, _, done, _, _ = env.step(int(rng.integers(len(SERVER_IDS))) if rng.random() < CLONE_EPS else a)
        if done:
            obs, _ = env.reset()
    return np.array(seen, dtype=np.float32), np.array(chosen)


def clone(model, seen, chosen, epochs=15, batch=512):
    x, y = torch.as_tensor(seen), torch.as_tensor(chosen)
    p = model.policy
    params = list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(batch):
            logits = p.action_net(p.mlp_extractor.policy_net(x[idx]))
            loss = torch.nn.functional.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        same = (p.action_net(p.mlp_extractor.policy_net(x)).argmax(1) == y).float().mean().item()
    print(f"  the copy agrees with the DQN on {100 * same:.1f}% of {len(x):,} decisions", flush=True)


def freeze_decisions(model, frozen):
    p = model.policy
    for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()):
        q.requires_grad = not frozen


# ---------- BLOCK 3: ADRS, snapshots and the time limit (SB3 calls on_step at every step) ----------
def make_callback(common, envs, adrs, scaler_fn, out, best, t_end, history, every=EVAL_EVERY):
    track = {"last": 0, "episodes": 0, "best": best, "saved": False, "p95": []}

    def on_step(local_vars, global_vars):
        model = local_vars["self"]
        for info in local_vars["infos"]:
            if "p95_latency" in info:
                w = A.update(adrs, info)
                track["episodes"] += 1
                track["p95"].append(info["p95_latency"])
                for e in envs:
                    e.weights = dict(w)                   # used from each environment's next episode
        if model.num_timesteps - track["last"] >= every:
            track["last"] = model.num_timesteps
            s = T.pair_score(common, F.dispatch_policy(F.ppo_layers(model)), scaler_fn)
            mark = ""
            if s["score"] < track["best"]:
                track["best"], track["saved"], mark = s["score"], True, "  <- best so far"
                model.save(out)
            w = A.weights(adrs)
            history.append({"step": model.num_timesteps, **s, "adrs": w})
            print(f"  step {model.num_timesteps:>9,}  ep {track['episodes']:>5}  "
                  f"train p95 {statistics.mean(track['p95'][-50:]):.2f}  ADRS "
                  f"{'/'.join(f'{v:.2f}' for v in w.values())}  {T.fmt(s)}  "
                  f"{(t_end - time.time()) / 60:.1f} min left{mark}", flush=True)
        return time.time() < t_end
    return on_step, track


# ---------- BLOCK 4: one training attempt ----------
def train(mode, out, minutes):
    ss.OVERLOAD_GUARD = True
    keep_awake()                                          # Windows must not go to sleep half-way
    t_end = time.time() + 60 * minutes
    cfg = SETTINGS[mode]
    common = T.load_common()
    scaler_fn = F.scaler_policy(F.export_ppo(SCALER))
    teacher = F.export_dqn(TEACHER)
    start = T.pair_score(common, F.dispatch_policy(teacher), scaler_fn)
    print(f"{mode}, {minutes:g} min, guard on, settings {cfg}\n  to beat: {TEACHER} {T.fmt(start)}", flush=True)
    adrs = A.new_adrs(A.DISPATCH_OBJECTIVES)
    envs, vec = make_envs(scaler_fn, A.weights(adrs), cfg["seed"])
    best, history = float("inf"), [{"step": 0, "agent": TEACHER, **start}]

    if mode == "continue":
        vec.gamma = cfg["gamma"]
        model = PPO.load("ppo_dispatch.zip", env=vec, device="cpu",
                         custom_objects={k: v for k, v in cfg.items() if k != "seed"})
        model.set_random_seed(cfg["seed"])
    else:
        model = new_ppo(vec, cfg)
    if mode == "warm":
        env = J.JointDispatchEnv(scaler_fn, seed=77, harsh=False)
        env.weights = A.weights(adrs)
        clone(model, *teacher_decisions(env, teacher, CLONE_STEPS, seed=0))
    if mode != "scratch":
        s = T.pair_score(common, F.dispatch_policy(F.ppo_layers(model)), scaler_fn)
        print(f"  PPO before training: {T.fmt(s)}", flush=True)
        history.append({"step": 0, "agent": "ppo start", **s})
        if mode == "warm" and s["score"] > CLONE_LIMIT * start["score"]:
            raise SystemExit("  STOP: the copy is more than 3% worse than the DQN")
        model.save(out)
        best = s["score"]
        freeze_decisions(model, True)
        model.learn(VALUE_STEPS, callback=lambda l, g: time.time() < t_end)
        freeze_decisions(model, False)
        print(f"  value network ready, {(t_end - time.time()) / 60:.1f} min left", flush=True)

    cb, track = make_callback(common, envs, adrs, scaler_fn, out, best, t_end, history)
    model.learn(10 ** 9, callback=cb)                     # the time limit in the callback ends it
    with open(out[:-4] + "_history.json", "w") as f:
        json.dump({"mode": mode, "settings": cfg, "minutes": minutes, "scores": history}, f, indent=1)
    print(f"  best on validation seeds 1-2: {track['best']:.4f} against {start['score']:.4f} "
          f"({100 * (track['best'] / start['score'] - 1):+.1f}%) -> {out}", flush=True)


# ---------- BLOCK 4b: a short phase for the live learner ----------
SHORT_VALUE_STEPS, SHORT_STEPS, SHORT_EVERY = 50_000, 300_000, 100_000


def short_phase(common, path, scaler_fn, adrs, version, out):
    # the agent at `path` learns a little on the newest calibration, with the guard on.
    # -> (True if a snapshot at least 1% better was saved to `out`, score before, best score)
    guard_before, ss.OVERLOAD_GUARD = ss.OVERLOAD_GUARD, True
    try:
        start = T.pair_score(common, F.dispatch_policy(F.export_ppo_dispatch(path)), scaler_fn)
        envs, vec = make_envs(scaler_fn, A.weights(adrs), 900 + version)      # new episodes every cycle
        model = PPO.load(path, env=vec, device="cpu")
        model.set_random_seed(900 + version)
        freeze_decisions(model, True)             # the value network first gets used to the new calibration
        model.learn(SHORT_VALUE_STEPS)
        freeze_decisions(model, False)
        needed = start["score"] * (1 - T.GATE)
        cb, track = make_callback(common, envs, adrs, scaler_fn, out, needed, time.time() + 3600, [], SHORT_EVERY)
        model.learn(SHORT_STEPS, callback=cb)
        return track["saved"], start["score"], track["best"] if track["saved"] else start["score"]
    finally:
        ss.OVERLOAD_GUARD = guard_before          # the scaler phase and its scores stay as they were


# ---------- BLOCK 5: the verdict, on seeds that never chose anything ----------
VERDICT = {"validation, seeds 3-12": (T.VALIDATION, range(3, 13)),
           "live stretch 18 req/s, seeds 20-49": ([(976, 18.0)], range(20, 50)),
           "live stretch 10 req/s, seeds 20-49": ([(976, 10.0)], range(20, 50))}


def verdict_part(job):
    # one pair on one test, in its own process -> (names, the score of every run)
    guard, title, dispatcher = job
    torch.set_num_threads(1)
    ss.OVERLOAD_GUARD = guard
    common = T.load_common()
    if dispatcher == "best_fit + threshold":
        d, s = POLICIES["best_fit"], scaling.scaler_threshold
    else:
        d, s = F.dispatch_policy(F.export_dispatcher(dispatcher)), F.scaler_policy(F.export_ppo(SCALER))
    tests, seeds = VERDICT[title]
    runs = [T.run_pair(common, d, s, start, rate, seed) for start, rate in tests for seed in seeds]
    return job, [r["cost"] + T.CPU_WEIGHT * r["cpu"] for r in runs]


def verdict(path):
    names = [TEACHER, path, "best_fit + threshold"]
    jobs = [(g, t, n) for g in (True, False) for t in VERDICT for n in names]
    with ProcessPoolExecutor(6) as pool:
        got = dict(pool.map(verdict_part, jobs))
    gains = {}
    for g in (True, False):
        print(f"\nguard {'ON (decides)' if g else 'off (for comparison)'}")
        by_name = {n: {"validation": got[(g, "validation, seeds 3-12", n)],
                       "live": [x for t in VERDICT if t.startswith("live") for x in got[(g, t, n)]]}
                   for n in names}
        for t in VERDICT:
            for n in names:
                show(t, n, got[(g, t, n)], got[(g, t, TEACHER)])
        for n in names:
            show("live stretch, both rates", n, by_name[n]["live"], by_name[TEACHER]["live"])
        if g:
            gains = {k: 1 - statistics.mean(by_name[path][k]) / statistics.mean(by_name[TEACHER][k])
                     for k in ("validation", "live")}
    ok = all(v >= T.GATE for v in gains.values())
    print(f"\n{'PASS' if ok else 'FAIL'}: {path} is better than {TEACHER} by "
          f"{100 * gains['validation']:.1f}% on validation and {100 * gains['live']:.1f}% on the live stretch "
          f"(needed: 1% on both)")


def show(title, name, v, base):
    diff = [a - b for a, b in zip(v, base)]
    se = statistics.stdev(diff) / len(diff) ** 0.5
    print(f"  {title:<36}{name:<24}{statistics.mean(v):.4f}  difference {statistics.mean(diff):+.4f} +- {se:.4f}")


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    args = [a for a in sys.argv[1:] if "=" not in a]
    torch.set_num_threads(2)
    if args[0] == "verdict":
        verdict(args[1])
    else:
        out = opts.get("out", "ppo_dispatch.zip" if args[0] == "warm" else "ppo_dispatch_2.zip")
        train(args[0], out, float(opts.get("minutes", MINUTES)))
