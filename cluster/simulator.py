"""
G064 - Milestone 4: a fast simulator of YOUR cluster, calibrated from task_log.db.

Why: the live cluster runs in real time (2 minutes per test). RL needs tens of thousands of
decisions, so we train in a simulator that behaves like the cluster but runs in seconds.

How it stays realistic:
  1. calibrate()  reads the live task log and measures, for every (server, application) pair,
                  how long one work unit takes when the task ran ALONE  ->  calibration.json
  2. simulate()   replays the same Azure-driven requests through a model of the servers:
                  same slots, same queue limit, FIFO waiting, drops when the queue is full,
                  and CPU SHARING: running tasks split the server's CPUs between them
  3. shared laptop: all four containers share ONE disk and the laptop's CPUs, so busy servers
                  slow each other down. fit_shared_resources() tries several sizes for the disk
                  and the laptop CPU, and keeps the ones that make the simulator match the LIVE
                  results in task_log.db best.

Run:
    python simulator.py              # calibrate from task_log.db, then simulate every policy
"""

import json
import random
import sqlite3
import statistics

import workload
from config import CONFIG
from scheduling import SERVERS, SERVER_IDS, MAX_QUEUE, POLICIES, available_policies, summarise, print_table

DB_PATH = "task_log.db"
CALIBRATION_PATH = "calibration.json"
EXPERIMENT = {"start": 0, "n_windows": 60, "base_rate": CONFIG["rates"]["dispatch_test"], "gain": 5.0,
              "window_seconds": 2.0, "seed": 42}
KINDS = ["web", "analytics", "ml", "backup", "stream"]


# ---------- BLOCK 1: measure the real servers from the log ----------
def last_change(db_path=DB_PATH):
    # time of the most recent "the cluster changed" mark (python learn_loop.py changed), or 0
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE IF NOT EXISTS cluster_changes (changed_at REAL, note TEXT)")
    (t,) = con.execute("SELECT MAX(changed_at) FROM cluster_changes").fetchone()
    con.close()
    return t or 0.0


def calibrate(db_path=DB_PATH, min_samples=5):
    since = last_change(db_path)        # only tasks handled by the cluster as it is NOW
    con = sqlite3.connect(db_path)
    has_info = con.execute("SELECT name FROM sqlite_master WHERE name = 'run_info'").fetchone()
    if has_info:
        # only NORMAL runs of the main cluster: stress runs (CPU hogs) and scaling runs (the half-size
        # cluster in docker-compose.scaling.yml) would make the main cluster look slower than it is
        rows = con.execute("""SELECT t.server_id, t.job_kind, t.work_units, t.state, t.wait_s, t.run_s, t.latency_s
                              FROM task_log t JOIN run_info r ON t.run_id = r.run_id
                              WHERE t.status = 'ok' AND t.arrived_at > ? AND r.kind = 'normal'""",
                           (since,)).fetchall()
    else:
        rows = con.execute("""SELECT server_id, job_kind, work_units, state, wait_s, run_s, latency_s
                              FROM task_log WHERE status = 'ok' AND arrived_at > ?""", (since,)).fetchall()
    con.close()
    if not rows:
        raise SystemExit("No live runs since the last cluster change - run the dispatcher first.")

    alone, free_slot, overheads = {}, {}, []
    for server, kind, units, state, wait_s, run_s, latency_s in rows:
        overheads.append(latency_s - wait_s - run_s)
        busy = json.loads(state)[server]["inflight"]
        if busy == 0:                                  # nothing else on that server: pure speed
            alone.setdefault((server, kind), []).append(run_s / units)
        if busy < SERVERS[server]["slots"]:            # backup sample set if 'alone' is too rare
            free_slot.setdefault((server, kind), []).append(run_s / units)

    calib = {"sec_per_unit": {}, "samples": {}, "overhead_s": statistics.median(overheads)}
    for s in SERVER_IDS:
        for k in KINDS:
            values = alone.get((s, k), [])
            if len(values) < min_samples:
                values = free_slot.get((s, k), [])
            if values:
                calib["sec_per_unit"].setdefault(s, {})[k] = statistics.median(values)
                calib["samples"].setdefault(s, {})[k] = len(values)

    with open(CALIBRATION_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    return calib


def print_calibration(calib):
    print("\nCalibrated run time for 100 work units when running alone (seconds):")
    print(f"{'server':<11}" + "".join(f"{k:>11}" for k in KINDS))
    for s in SERVER_IDS:
        cells = "".join(f"{100 * calib['sec_per_unit'][s].get(k, float('nan')):>11.3f}" for k in KINDS)
        print(f"{s:<11}{cells}")
    print(f"network + dispatcher overhead per task: {calib['overhead_s'] * 1000:.1f} ms")


# ---------- BLOCK 1b: shared resources of the laptop (fitted to the live log) ----------
CPU_SHARE = {"web": 1.0, "analytics": 1.0, "ml": 1.0, "backup": 0.5, "stream": 0.5}  # CPU a task needs
DISK_JOBS = {"backup", "stream"}
DISK_GRID = [1, 2, 4, 8, 1000]          # how many disk jobs the shared disk serves at full speed
HOST_CPU_GRID = [6, 8, 1000]            # how many CPUs the containers really get together (1000 = no limit)
INTERFERENCE_GRID = [0.0, 0.05, 0.1, 0.2, 0.3]
# interference: each running disk job slows EVERY task on the laptop by this fraction
# (on Docker for Windows, disk work inside the WSL virtual machine also eats CPU time)


def live_targets(db_path=DB_PATH):
    # the most recent NORMAL live run of each policy (stress runs are skipped): mean latency and wait
    since = last_change(db_path)
    con = sqlite3.connect(db_path)
    has_info = con.execute("SELECT name FROM sqlite_master WHERE name = 'run_info'").fetchone()
    out = {}
    for (policy,) in con.execute("SELECT DISTINCT policy FROM task_log").fetchall():
        if has_info:
            row = con.execute("""SELECT MAX(t.run_id) FROM task_log t JOIN run_info r ON t.run_id = r.run_id
                                 WHERE t.policy = ? AND r.kind = 'normal' AND t.arrived_at > ?""",
                              (policy, since)).fetchone()
        else:
            row = con.execute("SELECT MAX(run_id) FROM task_log WHERE policy = ? AND arrived_at > ?",
                              (policy, since)).fetchone()
        if row[0] is None:
            continue
        lat, wait = con.execute("""SELECT AVG(latency_s), AVG(wait_s) FROM task_log
                                   WHERE run_id = ? AND status = 'ok'""", (row[0],)).fetchone()
        out[policy] = {"mean_latency": lat, "mean_wait": wait, "run_id": row[0]}
    con.close()
    return out


def fit_shared_resources(calib, arrivals, targets):
    best = None
    for disk in DISK_GRID:
        for host in HOST_CPU_GRID:
            for alpha in INTERFERENCE_GRID:
                calib["disk_capacity"], calib["host_cpus"], calib["interference"] = disk, host, alpha
                error = 0.0
                for policy, live in targets.items():
                    sim = summarise(simulate(policy, arrivals, calib))
                    error += (sim["mean_latency"] - live["mean_latency"]) ** 2
                    error += (sim["mean_wait"] - live["mean_wait"]) ** 2
                if best is None or error < best[0]:
                    best = (error, disk, host, alpha)
    calib["fit_error"], calib["disk_capacity"], calib["host_cpus"], calib["interference"] = best
    with open(CALIBRATION_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    return calib


# ---------- BLOCK 2: the simulated cluster (plain dicts and lists) ----------
def new_cluster():
    # running: tasks holding a slot, each with the work left (in seconds at full CPU speed)
    # queue:   tasks waiting for a slot, oldest first
    return {s: {"running": [], "queue": []} for s in SERVER_IDS}


def start_waiting(srv, server, now):
    # move tasks from the queue into free slots, oldest first
    while srv["queue"] and len(srv["running"]) < SERVERS[server]["slots"]:
        job = srv["queue"].pop(0)
        job["started"] = now
        srv["running"].append(job)


def job_speeds(cluster, calib):
    """Speed (0..1) of every running task right now, considering three limits:
       its own server's CPUs, the laptop's total CPUs, and the shared disk."""
    disk_cap = calib.get("disk_capacity", 1000)
    host_cpus = calib.get("host_cpus", 1000)
    all_running = [j for s in SERVER_IDS for j in cluster[s]["running"]]
    host_demand = sum(CPU_SHARE[j["task"]["job_kind"]] for j in all_running)
    disk_jobs = sum(1 for j in all_running if j["task"]["job_kind"] in DISK_JOBS)

    host_factor = min(1.0, host_cpus / host_demand) if host_demand else 1.0
    host_factor /= 1.0 + calib.get("interference", 0.0) * disk_jobs
    host_factor /= cluster.get("_slowdown", 1.0)   # outside interference (e.g. Windows busy), 1 = none
    disk_factor = min(1.0, disk_cap / disk_jobs) if disk_jobs else 1.0
    speeds = {}
    for s in SERVER_IDS:
        running = cluster[s]["running"]
        demand = sum(CPU_SHARE[j["task"]["job_kind"]] for j in running)
        server_factor = min(1.0, SERVERS[s]["cpus"] / demand) if demand else 1.0
        for j in running:
            speed = server_factor * host_factor
            if j["task"]["job_kind"] in DISK_JOBS:
                speed *= disk_factor
            speeds[id(j)] = speed
    return speeds


def advance(cluster, now, until, finished, calib, stats=None):
    # move the whole cluster's clock from `now` to `until`, finishing tasks along the way.
    # Servers share the laptop, so they must move together, one event at a time.
    # stats["area"] (optional) adds up  tasks-in-system x seconds  -> used as the RL reward
    while True:
        running = [j for s in SERVER_IDS for j in cluster[s]["running"]]
        if not running:
            return
        speeds = job_speeds(cluster, calib)
        t_next = min(now + j["left"] / speeds[id(j)] for j in running)   # next task to finish
        t_stop = min(t_next, until)
        if stats is not None:
            in_system = sum(len(cluster[s]["running"]) + len(cluster[s]["queue"]) for s in SERVER_IDS)
            stats["area"] += in_system * (t_stop - now)
        for j in running:
            j["left"] -= (t_stop - now) * speeds[id(j)]
        now = t_stop
        if t_next > until:
            return
        for s in SERVER_IDS:
            srv = cluster[s]
            for j in [j for j in srv["running"] if j["left"] <= 1e-9]:
                srv["running"].remove(j)
                j["finished"] = now
                finished.append(j)
            start_waiting(srv, s, now)


def view_of(cluster):
    # exactly what the live dispatcher sees: tasks in flight (running + waiting) per server
    return {s: {"inflight": len(cluster[s]["running"]) + len(cluster[s]["queue"]),
                "slots": SERVERS[s]["slots"]} for s in SERVER_IDS}


def place_task(cluster, server, task, now, calib):
    srv = cluster[server]
    if len(srv["queue"]) >= MAX_QUEUE:
        return None                                       # dropped
    per_unit = calib["sec_per_unit"][server].get(task["job_kind"])
    if per_unit is None:                                  # pair never seen in the log
        per_unit = statistics.mean(calib["sec_per_unit"][server].values())
    job = {"task": task, "server": server, "arrived": now, "work_s": task["work_units"] * per_unit}
    job["left"] = job["work_s"]
    srv["queue"].append(job)
    start_waiting(srv, server, now)
    return job


# ---------- BLOCK 3: replay every request through one policy ----------
def slowdown_at(events, t):
    # events: list of {"start": s, "end": e, "factor": f}; the laptop is f times slower in [s, e)
    for e in events or []:
        if e["start"] <= t < e["end"]:
            return e["factor"]
    return 1.0


def simulate(policy_name, arrivals, calib, seed=42, events=None, memory=None):
    policy = POLICIES[policy_name]
    memory = dict(memory or {}, rng=random.Random(seed))   # e.g. memory={"model": a model in training}
    cluster = new_cluster()
    finished, rows, now = [], [], 0.0

    for task in arrivals:
        cluster["_slowdown"] = slowdown_at(events, now)
        advance(cluster, now, task["t"], finished, calib)   # let time pass until this arrival
        now = task["t"]
        view = view_of(cluster)
        server = policy(task, view, memory)               # <-- THE DECISION
        job = place_task(cluster, server, task, now, calib)
        if job is None:
            rows.append({"task_id": task["task_id"], "job_kind": task["job_kind"], "server_id": server,
                         "state": view, "status": "dropped", "wait_s": None, "run_s": None,
                         "latency_s": None})
        else:
            job["state"] = view

    cluster["_slowdown"] = 1.0
    advance(cluster, now, float("inf"), finished, calib)   # let everything still running finish
    for j in finished:
        rows.append({"task_id": j["task"]["task_id"], "job_kind": j["task"]["job_kind"],
                     "server_id": j["server"], "state": j["state"], "status": "ok",
                     "wait_s": j["started"] - j["arrived"], "run_s": j["finished"] - j["started"],
                     "latency_s": j["finished"] - j["arrived"] + calib["overhead_s"]})
    return rows


if __name__ == "__main__":
    calib = calibrate()
    print_calibration(calib)

    windows = workload.load_windows()
    arrivals = workload.make_arrivals(windows, **EXPERIMENT)

    targets = live_targets()
    print("\nFitting the shared disk, laptop CPU and interference to your live results (about 1 min) ...")
    calib = fit_shared_resources(calib, arrivals, targets)
    print(f"  best: disk serves {calib['disk_capacity']} jobs at full speed, "
          f"containers share {calib['host_cpus']} CPUs, interference {calib['interference']} "
          f"(error {calib['fit_error']:.4f})")

    results = {name: summarise(simulate(name, arrivals, calib)) for name in available_policies()}
    print_table(results, title=f"SIMULATED ({len(arrivals)} requests, same as the live run):")

    print("\nLIVE vs SIMULATED mean latency (s):")
    for name, live in targets.items():
        if name in results:
            print(f"  {name:<19} live {live['mean_latency']:.3f}   sim {results[name]['mean_latency']:.3f}")
