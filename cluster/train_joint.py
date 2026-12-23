"""
G064 - Milestone 11: train the two agents TOGETHER (multi-agent), each with its own ADRS.

Until now each agent learned with the other one switched off: the DQN dispatcher on the full cluster
with no scaling, the PPO scaler with best_fit doing the dispatch. Live they run together, so each
meets a partner it has never seen. Here they take turns learning while the other one acts
(this is called alternating, or "iterated best response", training):

  round r:   A) DISPATCH phase  the DQN learns on the scaling cluster, the current PPO scaler running
             B) SCALING phase   the PPO learns, the new DQN dispatching
  each phase keeps its best snapshot, and replaces the agent ONLY if the PAIR gets better (a gate).

Both agents keep their own ADRS across rounds (adrs.DISPATCH_OBJECTIVES, adrs.SCALER_OBJECTIVES).
The pair is scored on held-out stretches (windows 900-915) at quiet, normal and busy load:
    score = mean cost (latency + 20 s per drop)  +  0.5 x CPU-seconds per task

Run:
    python train_joint.py            # 3 rounds, about 25-35 minutes
    python train_joint.py 2          # 2 rounds
    python train_joint.py 3 seed=2   # a second, independent training run -> dqn_joint_s2.zip, ppo_joint_s2.zip
    python train_joint.py eval       # only the final comparison (includes every seed it finds)
    python train_joint.py 3 dispatch=scratch   # the DQN starts from zero on the scaling cluster in round 1
    python train_joint.py 3 dispatch=curriculum seed=4
          # from zero too, but an easier start: short episodes (20 windows, 40 s) and request rates that
          # rise from 8-14 to 8-24 per second over the first 60% of round 1 (a "curriculum")

Dispatch phase, version 3. Versions 1 and 2 broke the agent within 20,000 steps every time, because
SB3's DQN takes COMPLETELY RANDOM actions until `learning_starts` steps have passed (meant for training
from zero). So the replay buffer was filled with random dispatching, ADRS saw terrible episodes and hit
its ceiling, and the first updates taught the agent from that. Now:
  - the replay buffer is pre-filled with the agent's OWN decisions (prefill_buffer), and
    learning_starts = 0, so SB3 never takes a random warm-up step
  - near-greedy: 2% random choices. 10% random choices on the half-size cluster doubled the
    episodes that missed the latency goal and made the worst ones twice as slow
  - ADRS starts from the latency weight the agent was trained with (about 2.1, read from its ADRS log),
    not from 1.0, so its rewards do not suddenly change size
  - realistic hiccups (harsh=False) and a smaller learning rate
Saves dqn_joint.zip + ppo_joint.zip, and joint_history.json (every phase, score and ADRS weights).
Then live:   docker compose stop
             python scale_live.py repeat=3 dqn_joint rl_joint
             docker compose up -d
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"   # BEFORE anything imports scheduling

import glob
import json
import shutil
import statistics
import sys
import time

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

import adrs as A
import fast_policy as F
import joint_env as J
import scaler_env as E
import scale_sim as ss
import scaling
import workload
from scheduling import POLICIES, summarise

START_DQN = ["dqn_adrs_s2.zip", "dqn_adrs.zip", "dqn_dispatch.zip"]   # first one that exists
START_PPO = ["ppo_scaler_adrs.zip", "ppo_scaler.zip"]
DQN_OUT, PPO_OUT = "dqn_joint.zip", "ppo_joint.zip"
DISPATCH_STEPS = 120_000        # tasks per dispatch phase (about 60 episodes)
SCRATCH_STEPS = 300_000         # dispatch=scratch: round 1 trains a new DQN (about 4 minutes)
SCALING_STEPS = 36_000          # 5-second decisions per scaling phase (about 1,500 episodes)
GATE = 0.01                     # a phase must improve the pair's score by at least 1%
CPU_WEIGHT = 0.5
VALIDATION = [(start, rate) for start in (900, 906, 912) for rate in (10.0, 18.0, 22.0)]


# ---------- BLOCK 1: score a PAIR of agents (dispatcher + scaler) in the simulator ----------
def load_common():
    with open(ss.CALIB_PATH) as f:
        calib = json.load(f)
    ss.use_fitted_hiccups(calib)
    return {"windows": workload.load_windows(), "calib": calib, "forecasts": scaling.load_forecasts()}


def run_pair(common, dispatch_fn, scaler_fn, start, rate, seed):
    exp = {"start": start, "n_windows": 60, "base_rate": rate, "gain": 5.0, "window_seconds": 2.0,
           "seed": seed}
    arrivals = workload.make_arrivals(common["windows"], **exp)
    POLICIES["_pair"] = dispatch_fn                     # ss.simulate looks the dispatcher up by name
    rows, extra = ss.simulate("_pair", None, arrivals, common["calib"], common["forecasts"], seed=seed,
                              experiment=exp, scaler_fn=scaler_fn)
    s = summarise(rows)
    return {"cost": s["cost"], "cpu": extra["cpu_s"] / len(arrivals), "p95": s["p95_latency"],
            "drop_%": s["drop_%"]}


def pair_score(common, dispatch_fn, scaler_fn, tests=VALIDATION, seeds=(1, 2)):
    runs = [run_pair(common, dispatch_fn, scaler_fn, st, r, sd) for st, r in tests for sd in seeds]
    cost = statistics.mean(x["cost"] for x in runs)
    cpu = statistics.mean(x["cpu"] for x in runs)
    return {"score": cost + CPU_WEIGHT * cpu, "cost": cost, "cpu": cpu,
            "tipped": sum(x["cost"] > 1.0 for x in runs), "runs": len(runs)}


def fmt(s):
    return (f"score {s['score']:.3f} (cost {s['cost']:.3f}, CPU-s/task {s['cpu']:.3f}, "
            f"tipped {s['tipped']}/{s['runs']})")


# ---------- BLOCK 2: a callback that runs ADRS and keeps the best snapshot ----------
def make_callback(phase, common, env, adrs, every, partner_fn, save_path, best):
    # phase "dispatch": the training model is the DQN; partner_fn is the frozen scaler (and vice versa)
    track = {"last": 0, "best": best, "episodes": 0, "t0": time.time()}

    def on_step(local_vars, global_vars):
        model = local_vars["self"]
        for info in local_vars["infos"]:
            if phase == "dispatch" and "p95_latency" in info:           # end of a dispatch episode
                env.weights = A.update(adrs, info)
                track["episodes"] += 1
            if phase == "scaling" and "episode_cost" in info:           # end of a scaling episode
                env.w_cpu = A.update(adrs, {"p95_latency": info["episode_p95"],
                                            "drop_rate": info["episode_drop_pct"] / 100,
                                            "cpu_per_task": info["episode_cpu_per_task"]})
                track["episodes"] += 1
        if model.num_timesteps - track["last"] >= every:
            track["last"] = model.num_timesteps
            if phase == "dispatch":
                s = pair_score(common, F.dispatch_policy(F.dqn_layers(model)), partner_fn)
            else:
                s = pair_score(common, partner_fn, F.scaler_policy(F.ppo_layers(model)))
            mark = ""
            if s["score"] < track["best"]["score"]:
                track["best"] = s
                model.save(save_path)
                mark = "  <- best so far"
            w = A.weights(adrs)
            ws = "/".join(f"{v:.2f}" for v in w.values())
            print(f"    step {model.num_timesteps:>7,}  ep {track['episodes']:>5}  ADRS {'/'.join(w)} {ws}  "
                  f"pair {fmt(s)}  ({time.time() - track['t0']:.0f} s){mark}", flush=True)
        return True
    return on_step, track


# ---------- BLOCK 3: the two phases ----------
def schedule(start, end, fraction):
    def value(progress_remaining):
        done = 1.0 - progress_remaining
        return end if done >= fraction else start + (end - start) * done / fraction
    return value


SEED = 1                        # training seed: changes exploration, episode order and network updates


def suffix():
    return "" if SEED == 1 else f"_s{SEED}"


def dispatch_objectives(dqn_path):
    # ADRS for the dispatcher starts (w0) at the latency weight this agent was trained with,
    # so the size of its rewards does not jump when the joint training begins
    obj = dict(A.DISPATCH_OBJECTIVES)
    log = f"adrs_log_{dqn_path[:-4]}.json"
    if os.path.exists(log):
        w = [e["weights"]["latency"] for e in json.load(open(log))]
        start = round(statistics.mean(w[-100:]), 2)
        obj["latency"] = dict(obj["latency"], w0=start)
        print(f"  dispatch ADRS starts at latency weight {start} (from {log})")
    return obj


def prefill_buffer(model, env, adrs, steps, eps=0.02, seed=0):
    # run the agent itself (numpy copy, 2% random) and store every step in SB3's replay buffer,
    # exactly as SB3 would have stored it: (obs, next_obs, action, reward, done)
    import random as _r
    import numpy as np
    layers, rng = F.dqn_layers(model), _r.Random(seed)
    obs, _ = env.reset()
    for _ in range(steps):
        if rng.random() < eps:
            action = rng.randrange(len(F.SERVER_IDS))
        else:
            action = int(np.argmax(F.forward(layers, obs)))
        next_obs, reward, done, _, info = env.step(action)
        model.replay_buffer.add(np.array([obs]), np.array([next_obs]), np.array([[action]]),
                                np.array([reward]), np.array([done]), [{}])
        obs = next_obs
        if done:
            env.weights = A.update(adrs, info)       # ADRS keeps working during the pre-fill
            obs, _ = env.reset()
    print(f"    replay buffer pre-filled with {steps:,} of the agent's own decisions; "
          f"ADRS now {'/'.join(f'{v:.2f}' for v in A.weights(adrs).values())}")


CURRICULUM = False              # dispatch=curriculum
SHORT_WINDOWS = 20


def curriculum_callback(cb, env, steps):
    # wrap the usual callback: before each episode the top request rate grows 14 -> 24 over 60% of training
    def on_step(local_vars, global_vars):
        done = local_vars["self"].num_timesteps / (0.6 * steps)
        env.rate_range = (8.0, 14.0 + 10.0 * min(1.0, done))
        return cb(local_vars, global_vars)
    return on_step


def dispatch_phase(common, r, dqn_path, scaler_fn, adrs, best, scratch=False):
    env = J.JointDispatchEnv(scaler_fn, seed=1000 * SEED + 100 + r, harsh=False)
    env.weights = A.weights(adrs)
    if CURRICULUM:
        env.n_windows = SHORT_WINDOWS            # every dispatch phase uses the short episodes
    if scratch:                                      # a new DQN, same settings as train_dqn.py
        model = DQN("MlpPolicy", Monitor(env), learning_rate=5e-4, buffer_size=100_000,
                    learning_starts=2_000, batch_size=64, gamma=0.99, train_freq=4,
                    target_update_interval=1_000, exploration_fraction=0.3, exploration_final_eps=0.02,
                    policy_kwargs={"net_arch": [64, 64]}, seed=1000 * SEED + r, device="cpu", verbose=0)
        steps, every = SCRATCH_STEPS, 30_000
    else:                                            # careful changes to an agent that already works
        model = DQN.load(dqn_path, env=Monitor(env), device="cpu")
        model.lr_schedule = lambda _: 3e-5
        model.exploration_schedule = lambda _: 0.02
        model.set_random_seed(1000 * SEED + r)
        prefill_buffer(model, env, adrs, 20_000, seed=1000 * SEED + r)   # the buffer is not saved
        model.learning_starts = 0                    # no random warm-up: learn from the first step
        steps, every = DISPATCH_STEPS, 20_000
    cand = f"dqn_joint_candidate{suffix()}.zip"
    cb, track = make_callback("dispatch", common, env, adrs, every, scaler_fn, cand, best)
    if CURRICULUM and scratch:
        env.rate_range = (8.0, 14.0)
        cb = curriculum_callback(cb, env, steps)
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True)
    return (cand, track["best"]) if track["best"] is not best else (None, best)


def scaling_phase(common, r, ppo_path, dispatch_fn, adrs, best):
    E.RATE_RANGE = J.RATE_RANGE                      # quiet AND busy episodes: scaling down must pay off
    env = E.ScalerEnv(seed=1000 * SEED + 200 + r, w_cpu=A.weights(adrs), dispatch=dispatch_fn)
    model = PPO.load(ppo_path, env=Monitor(env), device="cpu")
    model.learning_rate = 1e-4
    model.lr_schedule = lambda _: 1e-4
    model.set_random_seed(1000 * SEED + 500 + r)
    cand = f"ppo_joint_candidate{suffix()}.zip"
    cb, track = make_callback("scaling", common, env, adrs, 6_000, dispatch_fn, cand, best)
    model.learn(total_timesteps=SCALING_STEPS, callback=cb, reset_num_timesteps=True)
    return (cand, track["best"]) if track["best"] is not best else (None, best)


# ---------- BLOCK 4: the rounds ----------
def first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"none of {paths} exists - train the single agents first")


def train(rounds, scratch=False):
    global DQN_OUT, PPO_OUT
    DQN_OUT, PPO_OUT = f"dqn_joint{suffix()}.zip", f"ppo_joint{suffix()}.zip"
    common = load_common()
    dqn_path, ppo_path = first_existing(START_DQN), first_existing(START_PPO)
    shutil.copy(dqn_path, DQN_OUT)
    shutil.copy(ppo_path, PPO_OUT)
    print(f"Start pair: {dqn_path} + {ppo_path} (each trained ALONE); training seed {SEED}")
    d_layers, s_layers = F.export_dqn(DQN_OUT), F.export_ppo(PPO_OUT)     # self-checked numpy copies
    best = pair_score(common, F.dispatch_policy(d_layers), F.scaler_policy(s_layers))
    print(f"  start pair {fmt(best)}")
    adrs_d, adrs_s = A.new_adrs(dispatch_objectives(dqn_path)), A.new_adrs(A.SCALER_OBJECTIVES)
    history = [{"round": 0, "phase": "start", **best}]

    for r in range(1, rounds + 1):
        for phase in ("dispatch", "scaling"):
            print(f"\nRound {r}, {phase} phase: the {'DQN' if phase == 'dispatch' else 'PPO'} learns, "
                  f"the {'PPO scaler' if phase == 'dispatch' else 'DQN dispatcher'} is frozen")
            needed = {**best, "score": best["score"] * (1 - GATE)}           # must beat this
            if phase == "dispatch":
                cand, got = dispatch_phase(common, r, DQN_OUT, F.scaler_policy(s_layers), adrs_d, needed,
                                           scratch=(scratch and r == 1))
            else:
                cand, got = scaling_phase(common, r, PPO_OUT, F.dispatch_policy(d_layers), adrs_s, needed)
            accepted = cand is not None
            if accepted:
                out = DQN_OUT if phase == "dispatch" else PPO_OUT
                shutil.copy(cand, out)
                if phase == "dispatch":
                    d_layers = F.export_dqn(out)
                else:
                    s_layers = F.export_ppo(out)
                best = got
            print(f"  -> {'ACCEPTED' if accepted else 'rejected (not 1% better), kept the previous agent'}: "
                  f"pair {fmt(best)}")
            history.append({"round": r, "phase": phase, "accepted": accepted, **best,
                            "adrs": A.weights(adrs_d if phase == "dispatch" else adrs_s)})
            with open(f"joint_history{suffix()}.json", "w") as f:
                json.dump(history, f, indent=2)
    print(f"\nFinal pair: {DQN_OUT} + {PPO_OUT}   {fmt(best)}")


# ---------- BLOCK 5: compare the joint pair with everything else ----------
def evaluate():
    common = load_common()
    pairs = {"best_fit + threshold": (POLICIES["best_fit"], scaling.scaler_threshold),
             "best_fit + all_on": (POLICIES["best_fit"], scaling.scaler_all_on)}
    try:
        pairs["trained alone (start)"] = (F.dispatch_policy(F.export_dqn(first_existing(START_DQN))),
                                          F.scaler_policy(F.export_ppo(first_existing(START_PPO))))
    except FileNotFoundError:
        pass
    joint = []
    for d in sorted(glob.glob("dqn_joint*.zip")):
        tag = d[len("dqn_joint"):-4]                          # "" or "_s2", ...
        if "candidate" not in d and os.path.exists(f"ppo_joint{tag}.zip"):
            name = f"trained together{tag or ' (seed 1)'}"
            pairs[name] = (F.dispatch_policy(F.export_dqn(d)), F.scaler_policy(F.export_ppo(f"ppo_joint{tag}.zip")))
            joint.append(name)
    tests = {"held-out validation (900-915, 10/18/22 req/s)": (VALIDATION, (1, 2)),
             "live test stretch, 18 req/s, 10 seeds (never trained on)": ([(976, 18.0)], range(10, 20)),
             "live test stretch, quiet 10 req/s, 10 seeds": ([(976, 10.0)], range(10, 20))}
    scores = {}
    for title, (t, seeds) in tests.items():
        print(f"\n{title}")
        print(f"  {'pair':<28}{'score':>7}{'cost':>8}{'CPU-s/task':>12}{'tipped':>10}")
        for name, (d, s) in pairs.items():
            x = pair_score(common, d, s, tests=t, seeds=seeds)
            print(f"  {name:<28}{x['score']:>7.3f}{x['cost']:>8.3f}{x['cpu']:>12.3f}"
                  f"{x['tipped']:>5} of {x['runs']}")
            if name in joint:
                scores.setdefault(title, []).append(x["score"])
        if len(scores.get(title, [])) > 1:
            v = scores[title]
            print(f"  {'trained together, all seeds':<28}{statistics.mean(v):>7.3f}  "
                  f"(spread {min(v):.3f} - {max(v):.3f}, {len(v)} seeds)")


if __name__ == "__main__":
    args = sys.argv[1:]
    for a in args:
        if a.startswith("seed="):
            SEED = int(a.split("=")[1])
    CURRICULUM = "dispatch=curriculum" in args
    scratch = "dispatch=scratch" in args or CURRICULUM
    args = [a for a in args if "=" not in a]
    arg = args[0] if args else "3"
    if arg != "eval":
        train(int(arg), scratch)
    evaluate()
