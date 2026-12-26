"""
G064 - Milestone 13: the NONSTOP live system that keeps learning.

    docker compose stop                                   # the main cluster must not compete for CPU
    python live_system.py                                 # dqn_adrs_s2 + rl_joint, 18 req/s on average
    python live_system.py dqn_joint_s4 rl_joint_s4 rate=16
    python live_system.py rate=18 max_rate=20             # windows busier than max_rate are capped (default 20)
    python live_system.py cluster rate=12                 # Milestone 14: on the 4-laptop cluster (nodes.json)
    python live_system.py rate=12 burst=60:30:40           # overload test: 40 req/s from t=60 s, for 30 s (no cap)
    python live_system.py learn=off                       # no background learning (used by demo.ps1)
    then open http://localhost:8050 ; press Ctrl+C to stop (everything is saved)

What runs, and how often:
  every request   Agent 1 (DQN) picks the pool, least connections the replica
  every 5 s       Agent 2 (PPO) decides the replicas per pool
  every 15 s      live ADRS episode: both agents' goals are checked, their weights move
  every 60 s      one SEGMENT ends: its tasks, scaling events and ADRS weights are saved in task_log.db
                  as one run (kind 'scaling'), so the simulator can learn from it
  every 5 min     live_learner.py starts in the background at LOW priority (see that file):
                  recalibrate -> retrain from the live ADRS weights -> gate -> new model files
  any time        when live_models.json changes, the new agent is swapped in without stopping

The request stream is the Azure trace on a loop (windows 576-1159, about 20 minutes per lap),
starting at window 976 (the rising stretch used in every live test so far).
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"   # before anything imports scheduling
import sys
if "cluster" in sys.argv:                                   # Milestone 14: the 4-laptop cluster (nodes.json)
    os.environ["G064_NODES"] = "nodes.json"
    sys.argv.remove("cluster")

import json
import random
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fast_policy as F
from config import CONFIG
from awake import keep_awake
import scale_live as L
import scaling
import workload
from scheduling import POLICIES, SERVER_IDS, BEST_SERVER, MODEL_FILES, admission

SEGMENT_WINDOWS = CONFIG["live"]["segment_windows"]            # 30 windows x 2 s = one 60-second segment = one saved run
RATE = CONFIG["rates"]["live"]          # req/s in an average window (rate=...)
MAX_RATE = CONFIG["rates"]["live_max"]                 # req/s: busier trace windows are scaled down to this (max_rate=...)
TRACE = tuple(CONFIG["live"]["trace_windows"])             # the windows the stream loops over (forecasts exist for all of them)
START_WINDOW = CONFIG["live"]["start_window"]
LEARN_EVERY_S = CONFIG["learning"]["every_s"]             # start a background learning cycle every 5 minutes ...
LEARN_AFTER_SEGMENTS = CONFIG["learning"]["after_segments"]        # ... once at least 3 live segments are saved
MODELS_FILE = "live_models.json"
DISPATCHERS = dict(MODEL_FILES, ppo_dispatch="ppo_dispatch.zip")     # Task 10: the PPO dispatcher learns live too
LEARN_LOG = "learn_log.json"
KEEP_S = CONFIG["live"]["keep_requests_s"]                    # seconds of finished requests kept in memory (dashboard, live ADRS)
KEEP_ADRS_S = CONFIG["live"]["keep_adrs_s"]               # the ADRS weight charts go back 15 minutes, like the other charts
STOP_FILE = "stop_live.tmp"     # stop_demo.ps1 creates it: same as pressing Ctrl+C here


# ---------- BLOCK 1: which agents are live (plain dict, swapped in place) ----------
live = {"dispatch": None, "scaler": None, "models": None, "mtime": 0.0, "new_scaler": False,
        "learn": True, "learner": None, "last_learn": 0.0, "segments_saved": 0, "swaps": [], "n_swaps": 0}


def model_path(kind, name):
    # a policy name ("dqn_adrs_s2", "rl_joint") -> its model file
    if kind == "dispatch":
        return DISPATCHERS[name]
    return scaling.SCALER_FILES[name]


def write_models(models):
    tmp = MODELS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(models, f, indent=2)
    os.replace(tmp, MODELS_FILE)


def load_agents():
    # (re)load both agents from live_models.json as fast numpy copies (fast_policy checks each copy)
    models = F.read_models(MODELS_FILE)
    old = live["models"]
    live["dispatch"] = F.dispatch_policy(F.export_dispatcher(models["dispatch"]))
    if old is None or old["scaler"] != models["scaler"]:
        live["new_scaler"] = True                 # the scaler keeps a little memory: start it fresh
    live["scaler"] = F.scaler_policy(F.export_ppo(models["scaler"]))
    live["models"], live["mtime"] = models, os.path.getmtime(MODELS_FILE)
    L.feed["dispatch"] = os.path.basename(models["dispatch"])
    L.feed["scaler"] = os.path.basename(models["scaler"])


def check_for_new_models(t0):
    if os.path.getmtime(MODELS_FILE) != live["mtime"]:
        before = dict(live["models"])
        load_agents()
        live["n_swaps"] += 1
        live["swaps"].append({"t": round(time.time() - t0, 1), "version": live["models"]["version"],
                              "dispatch": os.path.basename(live["models"]["dispatch"]),
                              "scaler": os.path.basename(live["models"]["scaler"]),
                              "changed": [k for k in ("dispatch", "scaler") if before[k] != live["models"][k]]})
        print(f"  ** swapped in model version {live['models']['version']}: {live['swaps'][-1]['changed']}",
              flush=True)


def scaler_proxy(obs, memory):
    # scale_live.scaler_loop calls this every 5 s; it always uses the CURRENT scaling agent
    if live["new_scaler"]:
        memory.clear()
        live["new_scaler"] = False
    return live["scaler"](obs, memory)


# ---------- BLOCK 2: the endless request stream ----------
def next_segment(pointer, number, rate, max_rate, t_offset):
    n = min(SEGMENT_WINDOWS, TRACE[1] - pointer)
    exp = {"start": pointer, "n_windows": n, "base_rate": rate, "gain": 5.0, "window_seconds": 2.0,
           "seed": 1000 + number, "max_rate": max_rate}
    arrivals = workload.make_arrivals(WINDOWS, **exp)
    for a in arrivals:
        a["t"] += t_offset
        a["task_id"] = f"L{number}-{a['task_id']}"
    nxt = pointer + n if pointer + n < TRACE[1] else TRACE[0]
    return exp, arrivals, nxt


def add_burst(arrivals, exp, t_offset, number, burst):
    # overload test: between t = start and start + length the stream runs at burst["rate"] instead
    lo = max(burst["start"], t_offset)
    hi = min(burst["start"] + burst["length"], t_offset + exp["n_windows"] * exp["window_seconds"])
    if hi <= lo:
        return arrivals
    rng = random.Random(77 + number)
    out = [a for a in arrivals if not lo <= a["t"] < hi]
    t, i = lo + rng.expovariate(burst["rate"]), 0
    while t < hi:
        window = exp["start"] + int((t - t_offset) / exp["window_seconds"])
        kind = workload.pick_job_kind(WINDOWS[window]["shares"], rng)
        work = max(20, int(workload.MEAN_WORK[kind] * rng.lognormvariate(0, 0.5)))
        out.append({"task_id": f"L{number}-b{i}", "t": t, "window": window, "job_kind": kind, "work_units": work})
        t, i = t + rng.expovariate(burst["rate"]), i + 1
    print(f"  !! overload test: {burst['rate']:.0f} req/s from t = {lo:.0f} s to {hi:.0f} s", flush=True)
    return sorted(out, key=lambda a: a["t"])


def wanted_rate(window, rate):
    # what the trace asks for in this window, before the cap
    return workload.window_rate(WINDOWS[window]["load"], rate, 5.0)


def print_cap(exp):
    # tell the user when (part of) a segment is held at the cap
    wanted = [wanted_rate(w, exp["base_rate"]) for w in range(exp["start"], exp["start"] + exp["n_windows"])]
    capped = [r for r in wanted if r > exp["max_rate"]]
    if capped:
        print(f"  !! rate cap active: {len(capped)} of {len(wanted)} windows held at {exp['max_rate']:.0f} req/s "
              f"(the trace wanted up to {max(capped):.1f})", flush=True)


def cap_status():
    # for the dashboard: the cap, and what the window playing now would have been without it
    if not segment_map:
        return None
    window = min(window_at(time.time() - L.feed["t0"]), TRACE[1] - 1)
    wanted, cap = wanted_rate(window, L.EXPERIMENT["base_rate"]), L.EXPERIMENT["max_rate"]
    return {"max_rate": cap, "wanted": round(wanted, 1), "active": wanted > cap}


segment_map = []                # (segment start, in seconds after t0, its first window)


def window_at(elapsed):
    start, window = segment_map[0]
    for s, w in segment_map:
        if s <= elapsed:
            start, window = s, w
    return window + int((elapsed - start) / 2.0)


# ---------- BLOCK 3: background learning ----------
def maybe_start_learner():
    if not live["learn"]:                         # learn=off: the agents stay as they are for this run
        return
    running = live["learner"] is not None and live["learner"].poll() is None
    if running or live["segments_saved"] < LEARN_AFTER_SEGMENTS or time.time() - live["last_learn"] < LEARN_EVERY_S:
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    flags = 0x00004000 if os.name == "nt" else 0          # Windows: BELOW_NORMAL priority
    log = open("live_learner.log", "a")
    live["learner"] = subprocess.Popen([sys.executable, "live_learner.py"], env=env, creationflags=flags,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       preexec_fn=(lambda: os.nice(10)) if os.name != "nt" else None)
    live["last_learn"] = time.time()
    print("  >> background learning cycle started (log: live_learner.log)", flush=True)


def learning_status():
    try:
        with open(LEARN_LOG) as f:
            log = json.load(f)
    except (OSError, ValueError):
        log = []
    running = live["learner"] is not None and live["learner"].poll() is None
    m = live["models"] or {}
    return {"version": m.get("version", 0), "dispatch": os.path.basename(m.get("dispatch", "")),
            "scaler": os.path.basename(m.get("scaler", "")), "running": running, "off": not live["learn"],
            "segments": live["segments_saved"],
            "next_in": None if running else max(0, LEARN_EVERY_S - (time.time() - live["last_learn"])),
            "waiting_for": max(0, LEARN_AFTER_SEGMENTS - live["segments_saved"]),
            "log": log[-6:], "swaps": live["swaps"][-6:]}


# ---------- BLOCK 3b: the log collector (4-laptop cluster, Milestone 14) ----------
node_logs = {}                  # node name -> its latest log message and when it arrived


def on_post(path, data):
    # every node agent sends its workers' metrics every 5 s; keep the latest and store all of them
    if path != "/log" or "node" not in data:
        return
    node_logs[data["node"]] = {"received": time.time(), **data}
    con = sqlite3.connect(L.DB_PATH, timeout=5)
    con.execute("CREATE TABLE IF NOT EXISTS node_log (node TEXT, t REAL, data TEXT)")
    con.execute("INSERT INTO node_log VALUES (?, ?, ?)", (data["node"], data.get("t", time.time()), json.dumps(data)))
    con.commit()
    con.close()


def nodes_status():
    if not L.CLUSTER:
        return None
    out = {}
    for name, n in L.CLUSTER["nodes"].items():
        log = node_logs.get(name)
        workers = (log or {}).get("workers", {})
        out[name] = {"host": n["host"], "mode": n.get("mode", "docker"),
                     "last_log_s": round(time.time() - log["received"], 1) if log else None,
                     "replicas": {r: {"up": w.get("up", False), "answering": w.get("answering"),
                                      "tasks": w.get("running"), "waiting": w.get("waiting"),
                                      "completed": w.get("completed"), "dropped": w.get("dropped")}
                                  for r, w in workers.items()} or {r: {} for r in n["replicas"]}}
    return out


def snapshot():
    s = L.snapshot()
    s["learning"] = learning_status()
    s["nodes"] = nodes_status()
    s["cap"] = cap_status()
    return s


# ---------- BLOCK 4: save one finished segment as a run ----------
def save_segment(seg, rows, events, meter, t0):
    # this segment's requests, plus any of an earlier segment that came back after it was saved
    mine = [r for r in list(rows) if r["run_id"] <= seg["run_id"] and not r.get("saved")]
    lo, hi = seg["t_start"], seg["t_end"]
    evs = [e for e in list(events) if lo <= e.get("t", -1) < hi]
    adrs = [h for h in list(L.feed["adrs_history"]) if lo <= h["t"] < hi]
    cpu = {"cpu_seconds": seg["cpu_end"] - seg["cpu_start"]}
    exp = dict(seg["experiment"], live=True)
    L.save(mine, evs, seg["run_id"], seg["label"], cpu, experiment=exp, adrs_history=adrs)
    for r in mine:
        r["saved"] = True
    live["segments_saved"] += 1


def drop_oldest(items, is_old):
    # remove the old entries at the front, in place; other threads may append at the end meanwhile
    n = 0
    while n < len(items) and is_old(items[n]):
        n += 1
    del items[:n]


def forget_old(rows, events, arrived, seg, t0):
    # memory stays flat in long runs: everything dropped here is already in task_log.db and in the totals
    now = time.time()
    with L.lock:
        rows[:] = [r for r in rows if not r.get("saved") or r["finished_at"] > now - KEEP_S]
    drop_oldest(arrived, lambda a: a < now - KEEP_S)
    drop_oldest(L.feed["dispatch_log"], lambda d: d[0] < now - KEEP_S)
    drop_oldest(events, lambda e: e.get("t", 0) < seg["t_end"] - KEEP_S)
    drop_oldest(L.feed["adrs_history"], lambda h: h["t"] < now - t0 - KEEP_ADRS_S)
    for a in L.feed["adrs"].values():
        del a["log"][:-10]
    del segment_map[:-3]                          # window_at only needs the segment playing now
    del live["swaps"][:-6]                        # the dashboard shows six


# ---------- BLOCK 5: the main loop ----------
def main(dispatch_name, scaler_name, rate, max_rate, burst=None):
    keep_awake()
    if os.path.exists(STOP_FILE):                 # left over from an earlier stop
        os.remove(STOP_FILE)
    L.EXPERIMENT.update({"base_rate": rate, "max_rate": max_rate})   # the scaler's forecast uses the same rates
    if not os.path.exists(MODELS_FILE) or "fresh" in sys.argv:
        write_models({"version": 0, "dispatch": model_path("dispatch", dispatch_name),
                      "scaler": model_path("scaler", scaler_name)})
    print(f"Starting the half-size scaling cluster ...")
    L.start_base_cluster()
    L.find_containers()
    L.reset_state()
    L.stop_extras()
    forecasts = scaling.load_forecasts()
    L.new_feed("live system", dispatch_name, scaler_name, None, "live")
    load_agents()
    print(f"Agents: {live['models']['dispatch']} + {live['models']['scaler']} (version {live['models']['version']})")
    if L.CLUSTER:                                 # other laptops send logs here and may open the page
        L.dashboard.start_server(snapshot, on_post=on_post, host="0.0.0.0")
        print(f"Live dashboard: http://localhost:{L.dashboard.PORT}  (other laptops: "
              f"http://{L.CLUSTER['control']['host']}:{L.dashboard.PORT})  -  collecting node logs  -  Ctrl+C to stop\n")
    else:
        L.dashboard.start_server(snapshot)
        print(f"Live dashboard: http://localhost:{L.dashboard.PORT}   -   Ctrl+C to stop\n")

    rows, events, arrived, meter = [], [], [], {"cpu_seconds": 0.0}
    memory, rng = {"rng": random.Random(7)}, random.Random(8)
    stop = threading.Event()
    t0 = time.time()
    L.feed.update({"t0": t0, "state": "running"})
    segment_map.append((0.0, START_WINDOW))
    threading.Thread(target=L.scaler_loop, daemon=True,
                     args=(scaler_proxy, stop, t0, arrived, forecasts, events, meter, window_at)).start()
    threading.Thread(target=L.feed_loop, args=(stop, t0, rows, meter), daemon=True).start()

    pointer, number, previous, seg = START_WINDOW, 0, None, None
    pool_exec = ThreadPoolExecutor(max_workers=300)
    try:
        while True:
            number += 1
            offset = time.time() - t0
            exp, arrivals, pointer_next = next_segment(pointer, number, rate, max_rate, offset)
            if burst:
                arrivals = add_burst(arrivals, exp, offset, number, burst)
                exp["burst"] = burst
            segment_map.append((offset, pointer))
            run_id = f"live-{int(t0)}-{number:04d}"
            label = f"live:{os.path.basename(live['models']['dispatch'])[:-4]}+" \
                    f"{os.path.basename(live['models']['scaler'])[:-4]}"
            seg = {"run_id": run_id, "label": label, "experiment": exp, "t_start": offset,
                   "cpu_start": meter["cpu_seconds"]}
            print(f"segment {number:>4}: windows {pointer}-{pointer + exp['n_windows'] - 1}, "
                  f"{len(arrivals)} requests  [{label}]", flush=True)
            print_cap(exp)
            for i, task in enumerate(arrivals):
                delay = t0 + task["t"] - time.time()
                if delay > 0:
                    time.sleep(delay)
                if i % 10 == 0 and os.path.exists(STOP_FILE):
                    os.remove(STOP_FILE)
                    raise KeyboardInterrupt
                if i % 200 == 0:
                    check_for_new_models(t0)
                view = L.pool_view()
                pool = live["dispatch"](task, view, memory)
                pool, shed = admission(task, view, pool, L.gate)      # overload: right pools only, or reject
                if shed:
                    now = time.time()
                    L.count_dispatch(now, True, pool == BEST_SERVER[task["job_kind"]])
                    arrived.append(now)
                    L.shed_task(task, pool, view, run_id, label, now, rows)
                    continue
                replica = L.pick_replica(pool, rng)
                with L.lock:
                    L.inflight[replica] += 1
                full = view[pool]["inflight"] >= view[pool]["slots"]
                best = BEST_SERVER[task["job_kind"]]
                now = time.time()
                L.count_dispatch(now, full, best == pool)
                L.feed["decisions"].appendleft({"t": round(now - t0, 1), "kind": task["job_kind"],
                                                "work": round(task["work_units"]), "pool": pool,
                                                "replica": replica, "best": best == pool,
                                                "best_server": best, "overload": full})
                arrived.append(now)
                pool_exec.submit(L.send_task, task, pool, replica, view, run_id, label, now, rows, events, t0)
            seg["t_end"], seg["cpu_end"] = time.time() - t0, meter["cpu_seconds"]
            if previous:                          # save the segment BEFORE this one: its tasks are all back
                save_segment(previous, rows, events, meter, t0)
                forget_old(rows, events, arrived, previous, t0)
            previous = seg
            pointer = pointer_next
            check_for_new_models(t0)
            maybe_start_learner()
    except KeyboardInterrupt:
        print("\nStopping: waiting for the requests still in flight ...")
    pool_exec.shutdown(wait=True)
    stop.set()
    time.sleep(1.5)
    unsaved = [previous] if seg is previous else [previous, seg]   # + the segment cut short by Ctrl+C
    for s in unsaved:
        if s is not None:
            if "t_end" not in s:
                s["t_end"], s["cpu_end"] = time.time() - t0, meter["cpu_seconds"]
            if any(r["run_id"] == s["run_id"] for r in rows):
                save_segment(s, rows, events, meter, t0)
    L.feed["state"] = "finished"
    if live["learner"] is not None and live["learner"].poll() is None:
        print("A learning cycle is still running in the background; it will finish on its own.")
    L.shutdown_cluster()
    c = L.feed["count"]
    print(f"\n{c['done']} requests in {time.time() - t0:.0f} s, {live['segments_saved']} segments saved, "
          f"mean latency {c['latency_sum'] / max(1, c['ok']):.3f} s, failed {c['failed']}, shed {c['shed']}, "
          f"CPU-seconds {meter['cpu_seconds']:.0f}, model swaps {live['n_swaps']}")
    print("Scaling cluster stopped." + ("" if L.CLUSTER else
          " Start your main cluster again with:  docker compose up -d"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if "=" not in a and a != "fresh"]
    rate, max_rate, burst = RATE, MAX_RATE, None
    for a in sys.argv[1:]:
        if a.startswith("rate="):
            rate = float(a.split("=")[1])
        elif a.startswith("max_rate="):
            max_rate = float(a.split("=")[1])
        elif a == "learn=off":
            live["learn"] = False
        elif a.startswith("burst="):
            burst = dict(zip(("start", "length", "rate"), map(float, a.split("=")[1].split(":"))))
    WINDOWS = workload.load_windows()
    d = args[0] if args else "dqn_adrs_s2"
    s = args[1] if len(args) > 1 else "rl_joint"
    if d not in DISPATCHERS:
        raise SystemExit(f"unknown dispatch agent {d!r}; trained ones: {sorted(DISPATCHERS)}")
    if s not in scaling.SCALER_FILES:
        raise SystemExit(f"unknown scaling agent {s!r}; trained ones: {sorted(scaling.SCALER_FILES)}")
    if args and os.path.exists(MODELS_FILE):
        m = F.read_models(MODELS_FILE)
        if m["dispatch"] != model_path("dispatch", d) or m["scaler"] != model_path("scaler", s):
            sys.argv.append("fresh")          # different agents asked for: start from them
    main(d, s, rate, max_rate, burst)
