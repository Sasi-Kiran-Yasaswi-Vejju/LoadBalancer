"""
G064 - Milestone 7b: the live cluster WITH SCALING.

Two decision-makers, at two speeds:
  every request : the dispatch policy (best_fit or dqn) picks a POOL; least connections then picks
                  a running replica inside that pool
  every 10 s    : the scaling policy decides how many replicas each pool should have (1 or 2) and
                  starts / stops the extra containers  (docker compose up -d / stop)

The workload is a rising stretch of Azure day 4 (windows 976-1035),
so a cluster with one replica per pool gets overloaded towards the end.
The rate is 18 requests/s on average: the half-size cluster handles the start easily with one replica
per pool, but needs two near the end (simulator: cost 0.28 -> 1.79 with one, 0.14-0.15 with two).

Run (stop the MAIN cluster first so it does not compete for CPU:  docker compose stop):
    python scale_live.py                          # best_fit dispatch, scalers: fixed, threshold, forecast, all_on
    python scale_live.py dqn threshold forecast   # dqn dispatch, only these scalers
    python scale_live.py repeat=3                 # every scaler 3 times (interleaved), averaged

Milestone 12 - live dashboard + live ADRS: every run is shown at http://localhost:8050 while it runs.
    python scale_live.py demo dqn_adrs_s2 rl_joint             # ONE run for a demo; the page stays open
    python scale_live.py demo dqn_adrs_s2 rl_joint windows=150 # a longer run (5 minutes)
Every 15 s of a run is a "live episode": ADRS checks both agents' goals on the tasks of those 15 s and
moves their weights, exactly as in training (the agents themselves stay frozen while live). The
weights and measurements are saved in task_log.db (table adrs_live) for the next retraining.
"""

import os
import sys
import json
import math
import time
import random
import sqlite3
import threading
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor

COMPOSE_FILE = "docker-compose.scaling.yml"     # the half-size cluster (see the top of that file)
os.environ["G064_COMPOSE"] = COMPOSE_FILE         # must be set before scheduling.py is imported
if "cluster" in sys.argv:                         # Milestone 14: the 4-laptop cluster from nodes.json
    os.environ["G064_NODES"] = "nodes.json"
    sys.argv.remove("cluster")

from collections import deque

import adrs as A
import dashboard
from config import CONFIG
from awake import keep_awake
import workload
import scaling
from scheduling import (REPLICAS, SERVER_IDS, POLICIES, BEST_SERVER, CLUSTER, summarise, print_table, admission,
                        new_gate, queue_per_slot)

DB_PATH = "task_log.db"
AGENT_PORT = CONFIG["ports"]["node_agent"]      # used when nodes.json gives no agent_port
EXPERIMENT = {"start": 976, "n_windows": 60, "base_rate": CONFIG["rates"]["scaling_test"], "gain": 5.0,
              "window_seconds": 2.0, "seed": 42}
EXTRAS = [r for r, v in REPLICAS.items() if not v["always_on"]]


# ---------- BLOCK 0: reusable connections ----------
# One pool of open connections per replica (like a production load balancer). Opening a NEW connection
# for every request (~20 per second per server, each through Docker Desktop's port forwarding) made
# gpu-1 fail to accept connections under load (~4 s stalls).
def make_session():
    session = requests.Session()                 # library object: keeps connections open for reuse
    adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=100, max_retries=0)
    session.mount("http://", adapter)
    return session


sessions = {r: make_session() for r in REPLICAS}


# ---------- BLOCK 1: live state (plain dicts) ----------
status = {}        # replica -> "active" | "starting" | "draining" | "stopped"
inflight = {}      # replica -> tasks sent and not yet back
lock = threading.Lock()


gate = new_gate()  # overload guard + admission control (scheduling.admission)


def reset_state():
    gate.update(new_gate())
    for r, v in REPLICAS.items():
        status[r] = "active" if v["always_on"] else "stopped"
        inflight[r] = 0


def replicas_of(pool, states=("active",)):
    return [r for r, v in REPLICAS.items() if v["pool"] == pool and status[r] in states]


def pool_view():
    # what the dispatch policy sees: one entry per POOL (same shape as before scaling existed)
    with lock:
        view = {}
        for p in SERVER_IDS:
            members = [r for r, v in REPLICAS.items() if v["pool"] == p]
            slots = sum(REPLICAS[r]["slots"] for r in members if status[r] == "active")
            view[p] = {"inflight": sum(inflight[r] for r in members), "slots": max(slots, 1)}
        return view


def pick_replica(pool, rng):
    # least connections among the running replicas of the chosen pool
    with lock:
        active = replicas_of(pool)
        scores = {r: inflight[r] / REPLICAS[r]["slots"] for r in active}
    best = min(scores.values())
    return rng.choice([r for r in active if scores[r] == best])


# ---------- BLOCK 2: starting and stopping containers ----------
# Containers are started/stopped DIRECTLY by id, one command at a time. (The first version ran several
# `docker compose up` commands in parallel; compose re-checks the whole project each time, and the
# parallel commands broke one another's containers.)
container_id = {}                 # replica -> docker container id
docker_lock = threading.Lock()
failures = {}                     # replica -> connection failures in a row
MAX_FAILURES = 3                  # after 3 in a row the replica is taken out of service


def compose(*args):
    return subprocess.run(["docker", "compose", "-f", COMPOSE_FILE, *args], capture_output=True, text=True)


def agent_url(r):
    # the node agent on the laptop that hosts replica r (4-laptop cluster only)
    n = CLUSTER["nodes"][REPLICAS[r]["node"]]
    return f"http://{n['host']}:{n.get('agent_port', AGENT_PORT)}"


def start_base_cluster():
    # the four always-on servers of the scaling cluster; wait until they all answer
    if CLUSTER:                                   # 4-laptop cluster: the node agents run the workers
        for name, n in CLUSTER["nodes"].items():
            try:
                requests.get(f"http://{n['host']}:{n.get('agent_port', AGENT_PORT)}/health", timeout=3)
            except requests.RequestException:
                raise SystemExit(f"Node agent on {name} ({n['host']}) does not answer - start "
                                 f"`python node_agent.py {name}` there, or run network_check.py")
        for r, v in REPLICAS.items():
            if v["always_on"]:
                requests.post(agent_url(r) + f"/start/{r}", timeout=70)
    else:
        base = [v["service"] for v in REPLICAS.values() if v["always_on"]]
        compose("up", "-d", *base)
    for r, v in REPLICAS.items():
        if not v["always_on"]:
            continue
        began = time.time()
        while time.time() - began < 60:
            try:
                if requests.get(v["url"] + "/metrics", timeout=0.5).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.3)
        else:
            raise SystemExit(f"{r} did not answer at {v['url']} - is Docker Desktop running"
                             + (" / is the firewall open on that laptop?" if CLUSTER else "?"))


def docker(*args):
    with docker_lock:             # one docker command at a time
        return subprocess.run(["docker", *args], capture_output=True, text=True)


def find_containers():
    if CLUSTER:                                   # the node agents know their own containers
        return
    for r in EXTRAS:
        service = REPLICAS[r]["service"]
        cid = compose("ps", "-a", "-q", service).stdout.strip()
        if not cid:
            compose("--profile", "replicas", "create", service)
            cid = compose("ps", "-a", "-q", service).stdout.strip()
        if not cid:
            raise SystemExit(f"Could not find or create the container for {service}")
        container_id[r] = cid.splitlines()[0]


def start_replica(r, events, t0):
    restart = status[r] == "failed"
    status[r] = "starting"
    sessions[r] = make_session()
    began = time.time()
    if CLUSTER:
        try:
            requests.post(agent_url(r) + f"/start/{r}", timeout=70)
        except requests.RequestException:
            pass                                  # the readiness check below decides
    else:
        docker("restart" if restart else "start", container_id[r])
    ready = False
    while time.time() - began < 60:                 # ready = answers /metrics
        try:
            if requests.get(REPLICAS[r]["url"] + "/metrics", timeout=0.5).status_code == 200:
                ready = True
                break
        except requests.RequestException:
            time.sleep(0.2)
    failures[r] = 0
    status[r] = "active" if ready else "failed"
    events.append({"t": round(time.time() - t0, 1), "replica": r,
                   "action": "started" if ready else "failed_to_start",
                   "startup_s": round(time.time() - began, 2)})


def stop_replica(r, events, t0):
    status[r] = "draining"                          # no new tasks; let running ones finish
    began = time.time()
    while inflight[r] > 0 and time.time() - began < 60:
        time.sleep(0.2)
    stop_container(r)
    sessions[r] = make_session()                 # its old connections are dead now
    status[r] = "stopped"
    events.append({"t": round(time.time() - t0, 1), "replica": r, "action": "stopped"})


def stop_container(r):
    if CLUSTER:
        try:
            requests.post(agent_url(r) + f"/stop/{r}", timeout=15)
        except requests.RequestException:
            pass
    else:
        docker("stop", "-t", "2", container_id[r])


def stop_extras():
    # back to one replica per pool
    if CLUSTER:
        for r in EXTRAS:
            stop_container(r)
    else:
        docker("stop", "-t", "2", *[container_id[r] for r in EXTRAS])


def shutdown_cluster():
    # end of a session. Single laptop: stop the scaling cluster. 4 laptops: stop the extras and leave
    # the always-on workers running (their node agents keep them; Ctrl+C on a node stops them)
    if CLUSTER:
        stop_extras()
    else:
        compose("--profile", "replicas", "stop", "-t", "2")     # the profile: also the extra replicas


def note_result(replica, connection_failed, events, t0):
    # safety net: a replica that keeps refusing connections is taken out of service
    if not connection_failed:
        failures[replica] = 0
        return
    failures[replica] = failures.get(replica, 0) + 1
    if failures[replica] >= MAX_FAILURES and status[replica] == "active" and not REPLICAS[replica]["always_on"]:
        status[replica] = "failed"
        events.append({"t": round(time.time() - t0, 1), "replica": replica, "action": "failed"})


# ---------- BLOCK 2b: the live feed for the dashboard, and live ADRS (Milestone 12) ----------
LIVE_EPISODE_S = CONFIG["live"]["adrs_episode_s"]
feed = {"state": "idle"}


# Totals are running counters, so a run of many hours does not need its old requests in memory
# (live_system.py keeps only the last few minutes; every request is in task_log.db).
def new_count():
    return {"sent": 0, "best": 0, "done": 0, "ok": 0, "failed": 0, "shed": 0, "latency_sum": 0.0, "histogram": {}}


def count_dispatch(now, full, best):
    # one dispatch decision: for the dashboard, live ADRS (recent ones) and the totals
    feed["dispatch_log"].append((now, full, best))
    feed["count"]["sent"] += 1
    feed["count"]["best"] += best


def add_row(rows, row):
    # one finished (or shed) request; called from many threads
    with lock:
        rows.append(row)
        c = feed["count"]
        c["done"] += 1
        if row["status"] == "ok":
            c["ok"] += 1
            c["latency_sum"] += row["latency_s"]
            b = math.floor(math.log(max(row["latency_s"], 1e-4)) / HISTOGRAM_STEP)
            c["histogram"][b] = c["histogram"].get(b, 0) + 1
        else:
            c["shed" if row["status"] == "shed" else "failed"] += 1


HISTOGRAM_STEP = math.log(1.01)      # latency bins 1% wide: the p95 of the whole run is right to about 1%


def total_p95(c):
    if not c["ok"]:
        return None
    rank, seen = int(0.95 * (c["ok"] - 1)), 0
    for b in sorted(c["histogram"]):
        seen += c["histogram"][b]
        if seen > rank:
            return math.exp((b + 0.5) * HISTOGRAM_STEP)


def new_feed(label, dispatch_name, scaler_name, duration, run_id):
    feed.clear()
    feed.update({"state": "starting", "label": label, "dispatch": dispatch_name, "scaler": scaler_name,
                 "run_id": run_id, "duration": duration, "t0": None, "t": 0.0,
                 "decisions": deque(maxlen=12), "scaler_decisions": deque(maxlen=8), "series": deque(maxlen=900),
                 "dispatch_log": [], "count": new_count(), "last_obs": None, "totals": {}, "adrs_history": [],
                 "adrs": {"dispatch": A.new_adrs(A.DISPATCH_OBJECTIVES), "scaler": A.new_adrs(A.SCALER_OBJECTIVES)}})


def p95(values):
    v = sorted(values)
    return v[int(0.95 * (len(v) - 1))] if v else None


def live_episode(rows, since, until, cpu_used):
    # the numbers ADRS needs, measured on the tasks of one 15-second live episode
    done = [r for r in rows if since <= r["finished_at"] < until]
    sent = [d for d in list(feed["dispatch_log"]) if since <= d[0] < until]
    if not done or not sent:
        return None
    ok = [r["latency_s"] for r in done if r["status"] == "ok"]
    return {"p95_latency": p95(ok) or 0.0,
            "drop_rate": sum(1 for r in done if r["status"] not in ("ok", "shed")) / len(done),
            "shed_rate": sum(1 for r in done if r["status"] == "shed") / len(done),
            "overload_rate": sum(1 for d in sent if d[1]) / len(sent),
            "cpu_per_task": cpu_used / len(sent)}


def update_feed(t0, rows, meter, marks):
    now = time.time()
    rows = list(rows)                                            # other threads keep appending
    with lock:
        n_running = sum(1 for r in REPLICAS if status[r] in ("active", "starting"))
        c = dict(feed["count"], histogram=dict(feed["count"]["histogram"]))
    log = list(feed["dispatch_log"])
    recent = [r["latency_s"] for r in rows if r["status"] == "ok" and r["finished_at"] > now - 10]
    last_obs = feed["last_obs"] or {}
    feed["t"] = now - t0
    feed["series"].append({"t": round(now - t0, 1), "rate": sum(1 for d in log if d[0] > now - 5) / 5,
                           "forecast": last_obs.get("rate_forecast"), "p95": p95(recent),
                           "replicas": n_running})
    feed["totals"] = {"sent": c["sent"], "done": c["done"], "failed": c["failed"], "shed": c["shed"],
                      "mean_latency": c["latency_sum"] / c["ok"] if c["ok"] else None, "p95_latency": total_p95(c),
                      "cpu_seconds": meter["cpu_seconds"],
                      "best_server_%": 100 * c["best"] / c["sent"] if c["sent"] else None}
    if now - marks["since"] >= LIVE_EPISODE_S:                    # ---- one live episode ends: ADRS ----
        observed = live_episode(rows, marks["since"], now, meter["cpu_seconds"] - marks["cpu"])
        if observed:
            for agent, a in feed["adrs"].items():
                A.update(a, observed)
                reset = A.recover(a, observed)
                if reset:
                    print(f"  ** ADRS {agent}: recovered from the collapse ({A.RECOVERED_AFTER} healthy episodes "
                          f"in a row), weights back at their start values", flush=True)
                feed["adrs_history"].append({"t": round(now - t0, 1), "agent": agent, "weights": dict(a["w"]),
                                             "observed": dict(observed, collapsed=a.get("collapsed", False),
                                                              reset=reset)})
        marks["since"], marks["cpu"] = now, meter["cpu_seconds"]


def feed_loop(stop, t0, rows, meter):
    marks = {"since": t0, "cpu": 0.0}
    while not stop.is_set():
        time.sleep(1.0)
        update_feed(t0, rows, meter, marks)
    update_feed(t0, rows, meter, marks)


def snapshot():
    # what the dashboard page receives from /status
    with lock:
        reps = {r: {"pool": v["pool"], "status": status.get(r, "stopped"), "inflight": inflight.get(r, 0),
                    "slots": v["slots"]} for r, v in REPLICAS.items()}
    if feed.get("state") == "idle":
        return {"state": "idle", "pools": SERVER_IDS, "replicas": reps}
    last = {}
    history = list(feed["adrs_history"])
    for h in history:
        last[h["agent"]] = h
    return {"state": feed["state"], "label": feed["label"], "dispatch": feed["dispatch"], "scaler": feed["scaler"],
            "t": feed["t"], "duration": feed["duration"], "pools": SERVER_IDS, "replicas": reps,
            "gate": gate, "series": list(feed["series"]), "decisions": list(feed["decisions"]),
            "scaler_decisions": list(feed["scaler_decisions"]), "totals": feed["totals"],
            "adrs": {k: {"weights": a["w"], "objectives": a["objectives"], "last": last.get(k)}
                     for k, a in feed["adrs"].items()},
            "adrs_history": history}


# ---------- BLOCK 3: the scaler loop and the resource meter ----------
def scaler_loop(scaler, stop, t0, arrived_times, forecasts, events, meter, window_at=None):
    # window_at(elapsed) -> trace window now playing (live_system.py loops the trace, so it passes its own)
    memory, samples = {}, {p: [] for p in SERVER_IDS}
    next_decision = t0 + scaling.SCALE_INTERVAL_S
    while not stop.is_set():
        time.sleep(0.5)
        view = pool_view()
        with lock:
            running = [r for r in REPLICAS if status[r] != "stopped"]
        meter["cpu_seconds"] += 0.5 * sum(REPLICAS[r]["cpus"] for r in running)   # resource cost
        for p in SERVER_IDS:
            samples[p].append(view[p]["inflight"] / view[p]["slots"])
        if time.time() < next_decision:
            continue
        next_decision += scaling.SCALE_INTERVAL_S

        elapsed = time.time() - t0
        window = (window_at(elapsed) if window_at else
                  EXPERIMENT["start"] + int(elapsed / EXPERIMENT["window_seconds"]))
        recent = [a for a in list(arrived_times) if a > time.time() - scaling.SCALE_INTERVAL_S]
        fc = forecasts.get(window)
        rate_now = len(recent) / scaling.SCALE_INTERVAL_S
        rate_fc = (sum(scaling.expected_rate(x, EXPERIMENT["base_rate"], EXPERIMENT["gain"],
                                             EXPERIMENT.get("max_rate")) for x in fc) / len(fc)
                   if fc else rate_now)
        queue = queue_per_slot(view)
        obs = {"pools": {p: {"queue": queue[p],
                             "util": sum(samples[p]) / len(samples[p]),
                             "replicas": len(replicas_of(p, ("active", "starting"))),
                             "starting": len(replicas_of(p, ("starting",))),
                             "max": scaling.MAX_REPLICAS} for p in SERVER_IDS},
               "rate_now": rate_now, "rate_forecast": rate_fc}
        samples = {p: [] for p in SERVER_IDS}

        want = scaler(obs, memory)                                   # <-- THE SCALING DECISION
        want = scaling.react_to_queue(obs, want)                     # safety net: long queues add a replica
        events.append({"t": round(elapsed, 1), "action": "decide", "obs": obs, "want": want})
        feed["last_obs"] = obs
        feed["scaler_decisions"].appendleft({"t": round(elapsed, 1), "rate_now": rate_now, "rate_fc": rate_fc,
                                             "util": {p: obs["pools"][p]["util"] for p in SERVER_IDS},
                                             "replicas": {p: obs["pools"][p]["replicas"] for p in SERVER_IDS},
                                             "want": dict(want)})
        for p in SERVER_IDS:
            have = len(replicas_of(p, ("active", "starting")))
            if want[p] > have:
                spare = replicas_of(p, ("stopped", "failed"))
                if spare:
                    threading.Thread(target=start_replica, args=(spare[0], events, t0), daemon=True).start()
            elif want[p] < have:
                extra = [r for r in replicas_of(p) if not REPLICAS[r]["always_on"]]
                if extra:
                    threading.Thread(target=stop_replica, args=(extra[0], events, t0), daemon=True).start()


# ---------- BLOCK 4: one request ----------
def shed_task(task, pool, state, run_id, label, arrived_at, rows):
    # admission control said no: answer at once, send nothing to the cluster, log it as "shed"
    add_row(rows, {"run_id": run_id, "policy": label, "task_id": task["task_id"], "window": task["window"],
                   "job_kind": task["job_kind"], "work_units": task["work_units"], "server_id": pool,
                   "replica_id": None, "state": json.dumps(state), "arrived_at": arrived_at, "status": "shed",
                   "wait_s": None, "run_s": None, "finished_at": time.time(), "latency_s": 0.0})


def send_task(task, pool, replica, state, run_id, label, arrived_at, rows, events, t0):
    row = {"run_id": run_id, "policy": label, "task_id": task["task_id"], "window": task["window"],
           "job_kind": task["job_kind"], "work_units": task["work_units"], "server_id": pool,
           "replica_id": replica, "state": json.dumps(state), "arrived_at": arrived_at,
           "status": "ok", "wait_s": None, "run_s": None}
    try:
        r = sessions[replica].post(REPLICAS[replica]["url"] + "/run", json=task, timeout=60)
        if r.status_code == 503:
            row["status"] = "dropped"
        elif r.status_code != 200:
            row["status"] = f"error_{r.status_code}"
        else:
            out = r.json()
            row["wait_s"], row["run_s"] = out["wait_s"], out["run_s"]
    except requests.Timeout:
        row["status"] = "error_timeout"
    except requests.RequestException:
        row["status"] = "error_connection"          # the replica did not accept the connection
    finally:
        row["finished_at"] = time.time()
        row["latency_s"] = row["finished_at"] - arrived_at
        with lock:
            inflight[replica] -= 1
        note_result(replica, row["status"] == "error_connection", events, t0)
        add_row(rows, row)


# ---------- BLOCK 5: one full run (dispatch policy + scaling policy) ----------
def run(dispatch_name, scaler_name, arrivals, forecasts):
    reset_state()
    stop_extras()                                                          # start from 1 replica per pool
    policy, scaler = POLICIES[dispatch_name], scaling.SCALERS[scaler_name]
    memory, rng = {"rng": random.Random(EXPERIMENT["seed"])}, random.Random(EXPERIMENT["seed"] + 1)
    label = f"{dispatch_name}+{scaler_name}"
    run_id = f"{label}-{int(time.time())}"
    rows, events, arrived_times, meter = [], [], [], {"cpu_seconds": 0.0}
    new_feed(label, dispatch_name, scaler_name, arrivals[-1]["t"], run_id)

    if dispatch_name.startswith("dqn"):
        policy(arrivals[0], pool_view(), memory)    # load the network before the clock starts
    if scaler_name.startswith("rl"):                 # load the scaling network before the clock starts
        scaler({"pools": {p: {"util": 0.0, "replicas": 1, "starting": 0} for p in SERVER_IDS},
                           "rate_now": 0.0, "rate_forecast": 0.0}, {})
    print(f"\n[{label}] {len(arrivals)} requests over {arrivals[-1]['t']:.0f} s ...", flush=True)
    stop = threading.Event()
    t0 = time.time()
    scaler_thread = threading.Thread(target=scaler_loop, daemon=True,
                                     args=(scaler, stop, t0, arrived_times, forecasts, events, meter))
    scaler_thread.start()
    feed.update({"t0": t0, "state": "running"})
    feed_thread = threading.Thread(target=feed_loop, args=(stop, t0, rows, meter), daemon=True)
    feed_thread.start()
    with ThreadPoolExecutor(max_workers=300) as pool_exec:
        for task in arrivals:
            delay = t0 + task["t"] - time.time()
            if delay > 0:
                time.sleep(delay)
            view = pool_view()
            pool = policy(task, view, memory)              # dispatch: which pool
            pool, shed = admission(task, view, pool, gate)  # overload: right pools only, or reject
            if shed:
                count_dispatch(time.time(), True, pool == BEST_SERVER[task["job_kind"]])
                arrived_times.append(time.time())
                shed_task(task, pool, view, run_id, label, time.time(), rows)
                continue
            replica = pick_replica(pool, rng)              # least connections inside the pool
            with lock:
                inflight[replica] += 1
            full = view[pool]["inflight"] >= view[pool]["slots"]
            best = BEST_SERVER[task["job_kind"]]
            count_dispatch(time.time(), full, best == pool)
            feed["decisions"].appendleft({"t": round(time.time() - t0, 1), "kind": task["job_kind"],
                                          "work": round(task["work_units"]), "pool": pool, "replica": replica,
                                          "best": best == pool, "best_server": best, "overload": full})
            arrived_times.append(time.time())
            pool_exec.submit(send_task, task, pool, replica, view, run_id, label, time.time(), rows,
                             events, t0)
    stop.set()
    scaler_thread.join()
    feed_thread.join()
    feed["state"] = "finished"
    stop_extras()
    save(rows, events, run_id, label, meter)
    return rows, events, meter


# ---------- BLOCK 6: saving ----------
def save(rows, events, run_id, label, meter, experiment=None, adrs_history=None):
    # experiment / adrs_history: live_system.py passes each 60-s segment's own
    con = sqlite3.connect(DB_PATH)
    cols = [c[1] for c in con.execute("PRAGMA table_info(task_log)").fetchall()]
    if "replica_id" not in cols:
        con.execute("ALTER TABLE task_log ADD COLUMN replica_id TEXT")
    names = ["run_id", "policy", "task_id", "window", "job_kind", "work_units", "server_id", "state",
             "arrived_at", "finished_at", "status", "wait_s", "run_s", "latency_s", "replica_id"]
    con.executemany(f"INSERT INTO task_log ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                    [[r[c] for c in names] for r in rows])
    con.execute("""CREATE TABLE IF NOT EXISTS run_info (
        run_id TEXT PRIMARY KEY, policy TEXT, kind TEXT, experiment TEXT, saved_at REAL)""")
    con.execute("INSERT OR REPLACE INTO run_info VALUES (?, ?, 'scaling', ?, ?)",
                (run_id, label, json.dumps(dict(experiment or EXPERIMENT, cpu_seconds=meter["cpu_seconds"],
                                                # 4-laptop runs get their own name: the half-size simulator
                                                # must not be calibrated from them (scale_sim.half_size_runs)
                                                compose="nodes.json" if CLUSTER else COMPOSE_FILE)),
                 time.time()))
    con.execute("CREATE TABLE IF NOT EXISTS adrs_live (run_id TEXT, agent TEXT, t REAL, observed TEXT, weights TEXT)")
    con.executemany("INSERT INTO adrs_live VALUES (?, ?, ?, ?, ?)",
                    [(run_id, h["agent"], h["t"], json.dumps(h["observed"]), json.dumps(h["weights"]))
                     for h in (feed.get("adrs_history", []) if adrs_history is None else adrs_history)])
    con.execute("CREATE TABLE IF NOT EXISTS scale_log (run_id TEXT, event TEXT)")
    con.executemany("INSERT INTO scale_log VALUES (?, ?)", [(run_id, json.dumps(e)) for e in events])
    con.commit()
    con.close()


if __name__ == "__main__":
    keep_awake()
    args = sys.argv[1:]
    repeats = 1
    demo = "demo" in args
    if demo:
        args.remove("demo")
    for a in list(args):
        if a.startswith("repeat="):
            repeats = int(a.split("=")[1])
            args.remove(a)
        elif a.startswith("windows="):
            EXPERIMENT["n_windows"] = int(a.split("=")[1])
            args.remove(a)
    unknown = [a for a in args[1:] if a not in scaling.SCALERS]
    if args and args[0] not in POLICIES and args[0] not in scaling.SCALERS:
        raise SystemExit(f"unknown dispatch policy {args[0]!r}; choose from {sorted(POLICIES)}")
    if unknown:
        raise SystemExit(f"unknown scaler(s) {unknown}; choose from {sorted(scaling.SCALERS)}")
    dashboard.start_server(snapshot)
    print(f"Live dashboard: http://localhost:{dashboard.PORT}")
    dispatch = args.pop(0) if args and args[0] in POLICIES else "best_fit"
    scalers = args or ["fixed", "threshold", "forecast", "all_on"]

    print(f"Starting the half-size scaling cluster ({COMPOSE_FILE}) ...")
    start_base_cluster()
    find_containers()
    arrivals = workload.make_arrivals(workload.load_windows(), **EXPERIMENT)
    forecasts = scaling.load_forecasts()
    if not forecasts:
        print("note: forecast.csv not found - the 'forecast' scaler will behave like 'threshold'")

    runs = {}                                    # "best_fit+threshold" -> list of (summary, extras)
    first = True
    for rep in range(1, repeats + 1):            # interleaved: fixed, threshold, ..., then again
        for name in scalers:
            if not first:
                print("  cooling down 10 s ...")
                time.sleep(10)
            first = False
            if repeats > 1:
                print(f"\n=== repeat {rep}/{repeats} ===", end="")
            rows, events, meter = run(dispatch, name, arrivals, forecasts)
            key = f"{dispatch}+{name}"
            starts = [e for e in events if e["action"] == "started"]
            stops = [e for e in events if e["action"] == "stopped"]
            for e in sorted(starts + stops, key=lambda e: e["t"]):
                extra = f" (ready after {e['startup_s']} s)" if "startup_s" in e else ""
                print(f"  {e['t']:>6.1f} s  {e['action']:<7} {e['replica']}{extra}")
            for e in events:
                if e["action"] in ("failed", "failed_to_start"):
                    print(f"  {e['t']:>6.1f} s  {e['action']:<15} {e['replica']}  <- taken out of service")
            runs.setdefault(key, []).append((summarise(rows), {
                "cpu_s": meter["cpu_seconds"], "starts": len(starts), "stops": len(stops),
                "startup": sum(e["startup_s"] for e in starts) / len(starts) if starts else None}))

    # average over the repeats (all rows in a run count equally)
    avg = {}
    for key, items in runs.items():
        n = len(items)
        a = {k: sum(s[k] for s, _ in items) / n for k in
             ("tasks", "cost", "drop_%", "shed_%", "error_%", "mean_latency", "p95_latency", "mean_wait", "mismatch_%")}
        a["tasks"] = int(a["tasks"])
        a["share"] = {sid: sum(s["share"][sid] for s, _ in items) / n for sid in SERVER_IDS}
        avg[key] = a
    title = (f"LIVE SCALING TEST ({len(arrivals)} requests, rising load, "
             f"{EXPERIMENT['base_rate']:.0f} req/s average)")
    print_table(avg, title=title + (f" - AVERAGE of {repeats} runs each" if repeats > 1 else ""))

    print(f"\n{'run':<26}{'CPU-seconds':>12}{'per task':>10}{'starts':>8}{'stops':>7}{'startup':>9}"
          + ("   cost in each run" if repeats > 1 else ""))
    for key, items in runs.items():
        cpu_s = sum(x["cpu_s"] for _, x in items) / len(items)
        ups = sum(x["starts"] for _, x in items) / len(items)
        downs = sum(x["stops"] for _, x in items) / len(items)
        sus = [x["startup"] for _, x in items if x["startup"]]
        su = f"{sum(sus) / len(sus):.1f} s" if sus else "-"
        spread = "   " + " / ".join(f"{s['cost']:.2f}" for s, _ in items) if repeats > 1 else ""
        print(f"{key:<26}{cpu_s:>12.0f}{cpu_s / avg[key]['tasks']:>10.3f}{ups:>8.1f}{downs:>7.1f}{su:>9}{spread}")
    print("\nCPU-seconds = resource cost: sum over time of the CPU limits of every running replica.")
    shutdown_cluster()
    print("Scaling cluster stopped." + ("" if CLUSTER else
          " Start your main cluster again with:  docker compose up -d"))
    if demo:
        print(f"The dashboard stays open at http://localhost:{dashboard.PORT}  -  press Ctrl+C to close it.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
