"""
G064 - Milestone 3: the dispatcher (the "scheduler" of the mini-cloud).

For every request: look at the cluster, let a POLICY choose a server, forward the request,
and when it finishes write one row into the task log (SQLite) - the history the RL agents
will learn from later.

Run (cluster must be up):
    python dispatcher.py all            # every policy on the SAME requests, then compare
    python dispatcher.py least_connections
"""

import sys
import json
import time
import random
import sqlite3
import threading
import requests
from concurrent.futures import ThreadPoolExecutor

import workload
from config import CONFIG
from awake import keep_awake

# ---------- BLOCK 1: the cluster and policies live in scheduling.py (shared with the simulator) ----------
from scheduling import SERVERS, SERVER_IDS, POLICIES, available_policies, summarise, print_table

DB_PATH = "task_log.db"
EXPERIMENT = {"start": 0, "n_windows": 60, "base_rate": CONFIG["rates"]["dispatch_test"], "gain": 5.0,
              "window_seconds": 2.0, "seed": 42}

# ---------- BLOCK 2: what the dispatcher knows right now ----------
inflight = {s: 0 for s in SERVER_IDS}      # tasks we sent that have not come back yet
latest_metrics = {s: {} for s in SERVER_IDS}
lock = threading.Lock()


def poll_metrics(stop_event):
    # background loop: refresh every server's /metrics 5 times a second
    while not stop_event.is_set():
        for s in SERVER_IDS:
            try:
                latest_metrics[s] = requests.get(SERVERS[s]["url"] + "/metrics", timeout=1).json()
            except requests.RequestException:
                latest_metrics[s] = {"error": True}
        time.sleep(0.2)


def snapshot():
    # the "state" at decision time: what an RL agent would see
    with lock:
        return {s: {"inflight": inflight[s],
                    "running": latest_metrics[s].get("running"),
                    "waiting": latest_metrics[s].get("waiting")} for s in SERVER_IDS}


# ---------- BLOCK 3: what a policy is allowed to see ----------
def policy_view():
    with lock:
        return {s: {"inflight": inflight[s], "slots": SERVERS[s]["slots"]} for s in SERVER_IDS}


# ---------- BLOCK 4: send one task and record what happened ----------
def send_task(task, server, state, run_id, policy_name, arrived_at, rows):
    url = SERVERS[server]["url"] + "/run"
    row = {"run_id": run_id, "policy": policy_name, "task_id": task["task_id"],
           "window": task["window"], "job_kind": task["job_kind"],
           "work_units": task["work_units"], "server_id": server,
           "state": json.dumps(state), "arrived_at": arrived_at,
           "status": "ok", "wait_s": None, "run_s": None}
    try:
        r = requests.post(url, json=task, timeout=60)
        if r.status_code == 503:
            row["status"] = "dropped"
        elif r.status_code != 200:
            row["status"] = f"error_{r.status_code}"
        else:
            out = r.json()
            row["wait_s"] = out["wait_s"]
            row["run_s"] = out["run_s"]
    except requests.RequestException:
        row["status"] = "error_timeout"
    finally:
        row["finished_at"] = time.time()
        row["latency_s"] = row["finished_at"] - arrived_at
        with lock:
            inflight[server] -= 1
        rows.append(row)   # list.append is safe across threads


# ---------- BLOCK 5: run one policy over the whole arrival schedule ----------
def run_policy(policy_name, arrivals, kind="normal"):
    # kind labels the run in the run_info table: "normal" runs are used to calibrate the simulator,
    # "stress" runs are not (they would make the simulator think the cluster is always slow)
    policy = POLICIES[policy_name]
    memory = {"rng": random.Random(EXPERIMENT["seed"])}
    run_id = f"{policy_name}-{int(time.time())}"
    rows = []

    stop = threading.Event()
    poller = threading.Thread(target=poll_metrics, args=(stop,), daemon=True)
    poller.start()
    time.sleep(0.5)   # let the first metrics arrive
    if policy_name.startswith("dqn"):
        # load the neural network BEFORE the clock starts; loading takes ~1-2 s, and doing it on the
        # first request made requests pile up and then all arrive at once
        policy(arrivals[0], policy_view(), memory)

    duration = arrivals[-1]["t"]
    print(f"\n[{policy_name}] {len(arrivals)} requests over {duration:.0f} s ...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=200) as pool:
        for task in arrivals:
            delay = t0 + task["t"] - time.time()
            if delay > 0:
                time.sleep(delay)              # wait for this request's arrival time
            state = snapshot()
            server = policy(task, policy_view(), memory)   # <-- THE DECISION (RL agents plug in here)
            with lock:
                inflight[server] += 1
            pool.submit(send_task, task, server, state, run_id, policy_name, time.time(), rows)
    stop.set()
    save_rows(rows)
    save_run_info(run_id, policy_name, kind)
    return rows


# ---------- BLOCK 6: the task log (SQLite) ----------
def save_rows(rows):
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS task_log (
        run_id TEXT, policy TEXT, task_id INTEGER, window INTEGER, job_kind TEXT,
        work_units INTEGER, server_id TEXT, state TEXT, arrived_at REAL, finished_at REAL,
        status TEXT, wait_s REAL, run_s REAL, latency_s REAL)""")
    cols = ["run_id", "policy", "task_id", "window", "job_kind", "work_units", "server_id",
            "state", "arrived_at", "finished_at", "status", "wait_s", "run_s", "latency_s"]
    con.executemany(f"INSERT INTO task_log ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [[r[c] for c in cols] for r in rows])
    con.commit()
    con.close()


def save_run_info(run_id, policy_name, kind):
    # one row per run: what kind of run it was and with which settings
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS run_info (
        run_id TEXT PRIMARY KEY, policy TEXT, kind TEXT, experiment TEXT, saved_at REAL)""")
    con.execute("INSERT OR REPLACE INTO run_info VALUES (?, ?, ?, ?, ?)",
                (run_id, policy_name, kind, json.dumps(EXPERIMENT), time.time()))
    con.commit()
    con.close()


if __name__ == "__main__":
    keep_awake()
    choice = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = available_policies() if choice == "all" else [choice]

    windows = workload.load_windows()
    arrivals = workload.make_arrivals(windows, **EXPERIMENT)

    results = {}
    for i, name in enumerate(names):
        if i > 0:
            print("  cooling down 5 s so queues empty ...")
            time.sleep(5)
        results[name] = summarise(run_policy(name, arrivals))
    print_table(results)
    print(f"\nEvery task was logged to {DB_PATH} (table task_log).")
