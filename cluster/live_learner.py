"""
G064 - Milestone 13: ONE background learning cycle, started by live_system.py every 5 minutes.
It runs at low priority with one CPU thread, so the live cluster keeps most of the CPU.

  1. recalibrate the scaling simulator from the HEALTHY half-size runs in task_log.db (the experiment runs
     and the newest 60 live segments, minus runs with over 5% of the requests not served), so it has seen
     the newest traffic but not learned from a collapsed cluster (the fitted laptop hiccups are kept,
     refitting them takes minutes)
  2. ADRS starts from the LIVE weights (table adrs_live, latest live episode of each agent), so live ADRS
     and training ADRS are one continuous process
  3. score the CURRENT pair on the new simulator, then a short scaling phase (PPO learns, DQN frozen) and,
     if the dispatcher can learn on the scaling cluster (ppo_dispatch, or a *joint* DQN), a short dispatch phase
  4. the gate from train_joint.py: a phase is kept only if the pair gets at least 1% better
  5. accepted agents are saved as models/live/ppo_vN.zip (scaler), ppo_dispatch_vN.zip or dqn_vN.zip and
     live_models.json is rewritten: live_system.py notices and swaps them in. N continues after the highest
     file of that kind, also after a switch of agents, and an existing file is never overwritten

Can also be run by hand (python live_learner.py) while nothing else is training.
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"

import json
import re
import shutil
import sqlite3
import time

import torch
torch.set_num_threads(1)                         # leave the other CPU cores to the live cluster

import adrs as A
from config import CONFIG
import fast_policy as F
import scale_sim as ss
import train_joint as T
import train_ppo_dispatch as P

MODELS_FILE = "live_models.json"
LEARN_LOG = "learn_log.json"
OUT_DIR = "models/live"                          # forward slashes: laptop 4 may be Windows, Linux or Mac
T.SCALING_STEPS = 12_000                          # short phases: a cycle should take minutes, not an hour
T.DISPATCH_STEPS = 40_000


def live_adrs_weights():
    # the latest live ADRS weights of each agent, or None (= start values)
    con = sqlite3.connect(ss.DB_PATH)
    out = {}
    try:
        for agent in ("dispatch", "scaler"):
            row = con.execute("SELECT weights, observed FROM adrs_live WHERE agent = ? ORDER BY rowid DESC LIMIT 1",
                              (agent,)).fetchone()
            # still in a collapse (3 healthy episodes have not passed yet): use the start values instead
            collapsed = row and json.loads(row[1]).get("collapsed", False)
            out[agent] = json.loads(row[0]) if row and not collapsed else None
    except sqlite3.OperationalError:
        out = {"dispatch": None, "scaler": None}
    con.close()
    return out


def start_adrs(objectives, live_w):
    a = A.new_adrs(objectives)
    if live_w:
        for k, o in objectives.items():
            if k in live_w:
                a["w"][k] = max(o["lo"], min(o["hi"], live_w[k]))
    return a


def save_new(candidate, kind):
    # copy an accepted agent to models/live/<kind>_vN.zip, N = highest existing number of this kind + 1.
    # (N used to be the version in live_models.json, which starts at 0 again when the agents are switched:
    # the next accepted scaler then overwrote an old ppo_v1.zip.)
    os.makedirs(OUT_DIR, exist_ok=True)
    found = [re.fullmatch(rf"{kind}_v(\d+)\.zip", f) for f in os.listdir(OUT_DIR)]
    n = max([int(m.group(1)) for m in found if m], default=0) + 1
    while True:
        path = f"{OUT_DIR}/{kind}_v{n}.zip"
        try:
            with open(path, "xb") as dst, open(candidate, "rb") as src:     # "x": refuses an existing file
                shutil.copyfileobj(src, dst)
            return path
        except FileExistsError:                   # another learner was faster
            n += 1


def main():
    t_start = time.time()
    models = F.read_models(MODELS_FILE)
    entry = {"started": time.strftime("%H:%M:%S"), "version_before": models["version"]}

    # 1. recalibrate, keeping the fitted hiccups
    old = {"hiccup": CONFIG["learning"]["hiccup_if_not_fitted"]}     # a new laptop has no calibration file yet
    if os.path.exists(ss.CALIB_PATH):
        with open(ss.CALIB_PATH) as f:
            old = json.load(f)
    con = sqlite3.connect(ss.DB_PATH)
    runs, counts = ss.healthy_runs(con)
    con.close()
    print(f"[{entry['started']}] calibration runs: {counts['used']} used of {counts['all']} "
          f"({counts['experiments']} experiments + newest {counts['recent_live']} of {counts['live']} live, "
          f"minus {counts['unhealthy']} unhealthy)", flush=True)
    entry["calibration_runs"] = counts
    calib = ss.calibrate(runs=runs)
    if "hiccup" in old:
        calib["hiccup"] = old["hiccup"]
    with open(ss.CALIB_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    con = sqlite3.connect(ss.DB_PATH)
    entry["live_runs"] = sum(1 for (e,) in con.execute("SELECT experiment FROM run_info WHERE kind='scaling'")
                             if json.loads(e or "{}").get("live"))
    con.close()

    # 2. ADRS from the live weights
    live_w = live_adrs_weights()
    adrs_s = start_adrs(A.SCALER_OBJECTIVES, live_w["scaler"])
    adrs_d = start_adrs(A.DISPATCH_OBJECTIVES, live_w["dispatch"])
    entry["adrs_start"] = {"scaler": A.weights(adrs_s), "dispatch": A.weights(adrs_d)}

    # 3. the current pair on the new simulator
    common = T.load_common()
    d_layers, s_layers = F.export_dispatcher(models["dispatch"]), F.export_ppo(models["scaler"])
    best = T.pair_score(common, F.dispatch_policy(d_layers), F.scaler_policy(s_layers))
    entry["score_before"] = round(best["score"], 4)
    print(f"[{entry['started']}] current pair (version {models['version']}): {T.fmt(best)}", flush=True)

    T.SEED = 900 + models["version"]              # candidate files get their own names
    version = models["version"] + 1
    changed = []

    # scaling phase
    needed = {**best, "score": best["score"] * (1 - T.GATE)}
    cand, got = T.scaling_phase(common, version, models["scaler"], F.dispatch_policy(d_layers), adrs_s, needed)
    entry["scaling"] = {"accepted": cand is not None, "score": round(got["score"], 4)}
    if cand:
        path = save_new(cand, "ppo")
        models["scaler"], best = path, got
        s_layers = F.export_ppo(path)
        changed.append("scaler")

    # dispatch phase, PPO dispatcher (Task 10): trained and scored with the overload guard on, as live
    if F.is_ppo_dispatcher(models["dispatch"]):
        cand = "ppo_dispatch_candidate.zip"
        ok, before, after = P.short_phase(common, models["dispatch"], F.scaler_policy(s_layers), adrs_d, version, cand)
        entry["dispatch"] = {"accepted": ok, "score_before_guard_on": round(before, 4),
                             "score_guard_on": round(after, 4)}
        if ok:
            path = models["dispatch"] = save_new(cand, "ppo_dispatch")
            best = T.pair_score(common, F.dispatch_policy(F.export_ppo_dispatch(path)), F.scaler_policy(s_layers))
            changed.append("dispatch")
    # DQN dispatcher: only one whose Q-values fit the scaling cluster (see Milestone 11)
    elif "joint" in models["dispatch"] or models["dispatch"].startswith(OUT_DIR):
        needed = {**best, "score": best["score"] * (1 - T.GATE)}
        cand, got = T.dispatch_phase(common, version, models["dispatch"], F.scaler_policy(s_layers), adrs_d,
                                     needed)
        entry["dispatch"] = {"accepted": cand is not None, "score": round(got["score"], 4)}
        if cand:
            path = save_new(cand, "dqn")
            models["dispatch"], best = path, got
            changed.append("dispatch")
    else:
        entry["dispatch"] = {"skipped": "dispatcher not trained on the scaling cluster"}

    entry["score_after"] = round(best["score"], 4)
    entry["changed"] = changed
    entry["minutes"] = round((time.time() - t_start) / 60, 1)
    if changed:                                   # live_system.py swaps them in when this file changes
        models["version"] = version
        tmp = MODELS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(models, f, indent=2)
        os.replace(tmp, MODELS_FILE)
    entry["version_after"] = models["version"]
    try:
        with open(LEARN_LOG) as f:
            log = json.load(f)
    except (OSError, ValueError):
        log = []
    log.append(entry)
    with open(LEARN_LOG, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  done in {entry['minutes']} min: {entry}", flush=True)


if __name__ == "__main__":
    main()
