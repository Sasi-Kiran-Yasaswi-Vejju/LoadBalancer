"""
G064 - Milestone 7c: a fast simulator of the SCALING cluster (docker-compose.scaling.yml).

It mirrors scale_live.py:
  - pools with 1 or 2 replicas; a started replica is useful only after a start-up delay
    (drawn from the start-up times measured live), a stopped one first finishes its tasks
  - the dispatch policy picks a pool, least connections picks the replica inside it
  - every 5 s a scaling policy decides how many replicas each pool should have
  - CPU-seconds are counted exactly like the live meter
  - random short "hiccups" (the laptop briefly slowing down), because those are what tipped
    the live runs into overload; several seeds then show the same spread as the live repeats

Calibrated from the scaling cluster's own live runs (run_info kind = 'scaling').

Run:
    python scale_sim.py              # calibrate + fit hiccups, then run every scaler with 20 fresh seeds
"""

import os
os.environ["G064_COMPOSE"] = "docker-compose.scaling.yml"   # model the half-size cluster

import json
import math
import random
import sqlite3
import statistics

import workload
import scaling
from config import CONFIG
import simulator as sim
from scheduling import (REPLICAS, SERVER_IDS, MAX_QUEUE, BEST_SERVER, POLICIES, summarise, print_table, admission, new_gate,
                        queue_per_slot)

DB_PATH = "task_log.db"
CALIB_PATH = "scale_calibration.json"
EXPERIMENT = {"start": 976, "n_windows": 60, "base_rate": CONFIG["rates"]["scaling_test"], "gain": 5.0,
              "window_seconds": 2.0, "seed": 42}
HICCUP = {"per_minute": 1.5, "factor": (2.0, 5.0), "length_s": (1.0, 4.0)}   # laptop noise
OVERLOAD_GUARD = False      # True = model the live admission control and queue reaction (scheduling.admission)
KINDS = ["web", "analytics", "ml", "backup", "stream"]


# ---------- BLOCK 1: calibrate from the live scaling runs ----------
def half_size_runs(con):
    # scaling runs on the half-size cluster only (earlier scaling runs used the full-size cluster)
    out = []
    for run_id, exp in con.execute("SELECT run_id, experiment FROM run_info WHERE kind = 'scaling'").fetchall():
        e = json.loads(exp or "{}")
        if e.get("compose") == "docker-compose.scaling.yml" or (
                "compose" not in e and e.get("base_rate") == 18.0):   # runs from before "compose" was saved
            out.append(run_id)
    return out


RECENT_LIVE = CONFIG["learning"]["recent_live_runs"]          # healthy calibration: only the newest 60 live segments (about an hour) ...
MAX_FAILED = CONFIG["learning"]["max_unserved"]         # ... and no run in which more than 5% of the requests were not served


def healthy_runs(con, recent_live=RECENT_LIVE, max_failed=MAX_FAILED):
    # the runs a recalibration may learn from: the experiment runs + the newest live segments, without
    # the overloaded ones (a collapsed cluster says how a collapse behaves, not how fast the servers are).
    # "Not served" counts drops, errors and shed requests. -> (runs to use, how many of each kind)
    served = {}
    for run_id, n, ok in con.execute("SELECT run_id, COUNT(*), SUM(status = 'ok') FROM task_log GROUP BY run_id"):
        served[run_id] = ok / n
    info = {r: (json.loads(e or "{}"), t) for r, e, t in
            con.execute("SELECT run_id, experiment, saved_at FROM run_info WHERE kind = 'scaling'")}
    every = [r for r in half_size_runs(con) if r in served]
    live = sorted((r for r in every if info[r][0].get("live")), key=lambda r: info[r][1])
    experiments = [r for r in every if not info[r][0].get("live")]
    recent = live[-recent_live:]
    used = [r for r in experiments + recent if 1 - served[r] <= max_failed]
    counts = {"all": len(every), "experiments": len(experiments), "live": len(live), "recent_live": len(recent),
              "unhealthy": len(experiments) + len(recent) - len(used), "used": len(used)}
    return used, counts


MIN_SAMPLES = CONFIG["learning"]["min_samples"]          # a (pool, job) speed needs at least this many tasks measured on an idle pool
# the workers' own speed table (worker/app.py): how fast each server type runs each job
AFFINITY = {"cpu-1":     {"web": 1.0, "analytics": 1.5, "ml": 0.5, "backup": 0.5, "stream": 0.7},
            "gpu-1":     {"web": 0.8, "analytics": 1.0, "ml": 4.0, "backup": 0.5, "stream": 0.7},
            "storage-1": {"web": 0.6, "analytics": 0.5, "ml": 0.3, "backup": 2.0, "stream": 1.0},
            "io-1":      {"web": 0.8, "analytics": 0.5, "ml": 0.3, "backup": 1.0, "stream": 2.0}}


def estimated_speed(alone, pool, kind):
    # for a rare pair (a stream job on the gpu server: 1-6 tasks in 160 runs, 7 to 203 ms per unit) one
    # stalled task would decide the whole simulator. Use the job's best server, measured on thousands of
    # tasks, scaled by the speed table and by how much of a CPU the job gets on each server.
    def cpu_part(p):
        return min(1.0, REPLICAS[p]["cpus"] / sim.CPU_SHARE[kind])
    best = BEST_SERVER[kind]
    v = alone.get((best, kind), [])
    if not v:
        return None
    return statistics.median(v) * (AFFINITY[best][kind] * cpu_part(best)) / (AFFINITY[pool][kind] * cpu_part(pool))


def calibrate(db_path=DB_PATH, runs=None, min_samples=MIN_SAMPLES):
    # runs: the run ids to learn from (default: every half-size run)
    con = sqlite3.connect(db_path)
    runs = half_size_runs(con) if runs is None else runs
    marks = ",".join("?" * len(runs))
    rows = con.execute(f"""SELECT server_id, replica_id, job_kind, work_units, state, wait_s, run_s, latency_s
                           FROM task_log WHERE run_id IN ({marks}) AND status = 'ok'""", runs).fetchall()
    events = []
    startup_idle, startup_busy = [], []
    for run_id in runs:          # pair each start with how busy the cluster was when it was decided
        busy = 0.0
        for (e,) in con.execute("SELECT event FROM scale_log WHERE run_id = ?", (run_id,)).fetchall():
            e = json.loads(e)
            events.append(e)
            if e.get("action") == "decide":
                busy = max(o["util"] for o in e["obs"]["pools"].values())
            elif e.get("action") == "started":
                (startup_busy if busy > 1.0 else startup_idle).append(e["startup_s"])
    con.close()
    if not rows:
        raise SystemExit("No live scaling runs in task_log.db - run scale_live.py first.")
    alone, overhead = {}, []
    for pool, replica, kind, units, state, wait_s, run_s, latency_s in rows:
        overhead.append(latency_s - wait_s - run_s)
        if json.loads(state)[pool]["inflight"] == 0:          # the whole pool was idle: pure speed
            alone.setdefault((pool, kind), []).append(run_s / units)
    calib = {"sec_per_unit": {}, "overhead_s": statistics.median(overhead),
             "startup_s": [e["startup_s"] for e in events if e.get("action") == "started"],
             # starting a container takes much longer when the cluster is overloaded (measured live)
             "startup_idle_s": startup_idle or [1.0], "startup_busy_s": startup_busy or startup_idle or [5.0]}
    for p in SERVER_IDS:
        for k in KINDS:
            v = alone.get((p, k), [])
            speed = statistics.median(v) if len(v) >= min_samples else estimated_speed(alone, p, k)
            if speed is not None:
                calib["sec_per_unit"].setdefault(p, {})[k] = speed
    with open(CALIB_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    return calib


# ---------- BLOCK 2: the simulated scaling cluster (plain dicts) ----------
def new_cluster():
    return {r: {"running": [], "queue": [], "status": "active" if v["always_on"] else "stopped",
                "ready_at": None} for r, v in REPLICAS.items()}


def per_unit(calib, pool, kind):
    table = calib["sec_per_unit"][pool]
    return table.get(kind, statistics.mean(table.values()))


def job_speeds(cluster, slowdown):
    # speed (0..1) of every running task, relative to running alone on its replica:
    # tasks on one replica share its CPU limit; disk jobs need less CPU (simulator.CPU_SHARE)
    speeds = {}
    for r, rep in cluster.items():
        if not rep["running"]:
            continue
        cpus = REPLICAS[r]["cpus"]
        demand = sum(sim.CPU_SHARE[j["kind"]] for j in rep["running"])
        now = min(1.0, cpus / demand)
        for j in rep["running"]:
            alone = min(1.0, cpus / sim.CPU_SHARE[j["kind"]])     # already inside the calibrated speed
            speeds[id(j)] = min(1.0, now / alone) / slowdown
    return speeds


def start_waiting(cluster, r, now):
    rep = cluster[r]
    while rep["queue"] and len(rep["running"]) < REPLICAS[r]["slots"]:
        j = rep["queue"].pop(0)
        j["started"] = now
        rep["running"].append(j)


def advance(state, until):
    # move the clock to `until`: finish tasks, bring started replicas online, stop drained ones,
    # and add up CPU-seconds and the time-average load of each pool
    c, now = state["cluster"], state["now"]
    while now < until:
        running = [j for rep in c.values() for j in rep["running"]]
        speeds = job_speeds(c, slowdown_at(state["hiccups"], now))
        t_next = until
        if running:
            t_next = min(t_next, min(now + j["left"] / speeds[id(j)] for j in running))
        ready = [rep["ready_at"] for rep in c.values() if rep["status"] == "starting"]
        if ready:
            t_next = min(t_next, max(now, min(ready)))
        dt = t_next - now
        for j in running:
            j["left"] -= dt * speeds[id(j)]
        if state["metering"]:
            state["cpu_s"] += dt * sum(REPLICAS[r]["cpus"] for r, rep in c.items() if rep["status"] != "stopped")
        state["area"] += dt * sum(len(rep["running"]) + len(rep["queue"]) for rep in c.values())  # tasks x seconds
        for p in SERVER_IDS:
            members = [r for r in c if REPLICAS[r]["pool"] == p]
            state["load_area"][p] += dt * sum(len(c[r]["running"]) + len(c[r]["queue"]) for r in members)
            state["slot_area"][p] += dt * max(1, sum(REPLICAS[r]["slots"] for r in members
                                                     if c[r]["status"] == "active"))
        now = t_next
        for r, rep in c.items():
            for j in [j for j in rep["running"] if j["left"] <= 1e-9]:
                rep["running"].remove(j)
                j["finished"] = now
                state["finished"].append(j)
            start_waiting(c, r, now)
            if rep["status"] == "starting" and rep["ready_at"] <= now:
                rep["status"] = "active"
            if rep["status"] == "draining" and not rep["running"] and not rep["queue"]:
                rep["status"] = "stopped"
    state["now"] = until


def slowdown_at(hiccups, t):
    return next((h["factor"] for h in hiccups if h["start"] <= t < h["end"]), 1.0)


def make_hiccups(duration, rng, cfg=HICCUP):
    out, t = [], 0.0
    while True:
        t += rng.expovariate(cfg["per_minute"] / 60.0)
        if t >= duration:
            return out
        length = rng.uniform(*cfg["length_s"])
        out.append({"start": t, "end": t + length, "factor": rng.uniform(*cfg["factor"])})


# ---------- BLOCK 3: what the dispatch policy and the scaler see ----------
def pool_view(c):
    view = {}
    for p in SERVER_IDS:
        members = [r for r in c if REPLICAS[r]["pool"] == p]
        view[p] = {"inflight": sum(len(c[r]["running"]) + len(c[r]["queue"]) for r in members),
                   "slots": max(1, sum(REPLICAS[r]["slots"] for r in members if c[r]["status"] == "active"))}
    return view


def scaler_obs(state, experiment, forecasts):
    c, t = state["cluster"], state["now"]
    window = experiment["start"] + int(t / experiment["window_seconds"])
    recent = sum(1 for a in state["arrived"] if a > t - scaling.SCALE_INTERVAL_S)
    rate_now = recent / scaling.SCALE_INTERVAL_S
    fc = forecasts.get(window)
    rate_fc = (sum(scaling.expected_rate(x, experiment["base_rate"], experiment["gain"]) for x in fc) / len(fc)
               if fc else rate_now)
    pools, queue = {}, queue_per_slot(pool_view(c))
    for p in SERVER_IDS:
        util = state["load_area"][p] / state["slot_area"][p] if state["slot_area"][p] else 0.0
        members = [r for r in c if REPLICAS[r]["pool"] == p]
        pools[p] = {"util": util, "queue": queue[p],
                    "replicas": sum(1 for r in members if c[r]["status"] in ("active", "starting")),
                    "starting": sum(1 for r in members if c[r]["status"] == "starting"),
                    "max": scaling.MAX_REPLICAS}
        state["load_area"][p] = state["slot_area"][p] = 0.0
    return {"pools": pools, "rate_now": rate_now, "rate_forecast": rate_fc}


def apply_scaling(state, want, rng, calib, busy=0.0):
    c, t = state["cluster"], state["now"]
    startups = calib.get("startup_busy_s" if busy > 1.0 else "startup_idle_s") or calib["startup_s"] or [2.0]
    for p in SERVER_IDS:
        members = [r for r in c if REPLICAS[r]["pool"] == p]
        have = sum(1 for r in members if c[r]["status"] in ("active", "starting"))
        if want[p] > have:
            spare = [r for r in members if c[r]["status"] == "stopped"]
            if spare:
                c[spare[0]]["status"] = "starting"
                c[spare[0]]["ready_at"] = t + rng.choice(startups)
                state["starts"] += 1
        elif want[p] < have:
            extra = [r for r in members if c[r]["status"] == "active" and not REPLICAS[r]["always_on"]]
            if extra:
                c[extra[0]]["status"] = "draining"
                state["stops"] += 1


# ---------- BLOCK 4: one simulated run ----------
def new_state(seed):
    return {"cluster": new_cluster(), "now": 0.0, "finished": [], "arrived": [], "cpu_s": 0.0, "area": 0.0,
            "gate": new_gate(), "metering": True, "starts": 0, "stops": 0, "hiccups": [],
            "load_area": {p: 0.0 for p in SERVER_IDS}, "slot_area": {p: 0.0 for p in SERVER_IDS}}


def dispatch(state, task, policy, memory, rng, calib):
    c, now = state["cluster"], state["now"]
    view = pool_view(c)
    pool = policy(task, view, memory)
    if OVERLOAD_GUARD:
        pool, shed = admission(task, view, pool, state["gate"])
        if shed:
            state["arrived"].append(now)
            return {"task_id": task["task_id"], "job_kind": task["job_kind"], "server_id": pool,
                    "status": "shed", "wait_s": None, "run_s": None, "latency_s": None}
    active = [r for r in c if REPLICAS[r]["pool"] == pool and c[r]["status"] == "active"]
    scores = {r: (len(c[r]["running"]) + len(c[r]["queue"])) / REPLICAS[r]["slots"] for r in active}
    best = min(scores.values())
    r = rng.choice([x for x in active if scores[x] == best])
    state["arrived"].append(now)
    if len(c[r]["queue"]) >= MAX_QUEUE:
        return {"task_id": task["task_id"], "job_kind": task["job_kind"], "server_id": pool,
                "status": "dropped", "wait_s": None, "run_s": None, "latency_s": None}
    work = task["work_units"] * per_unit(calib, pool, task["job_kind"])
    c[r]["queue"].append({"task": task, "kind": task["job_kind"], "pool": pool, "arrived": now,
                          "left": work})
    start_waiting(c, r, now)
    return None


def simulate(dispatch_name, scaler_name, arrivals, calib, forecasts, seed=0,
             experiment=EXPERIMENT, hiccups=True, scaler_fn=None):
    rng = random.Random(seed)
    state = new_state(seed)
    duration = arrivals[-1]["t"]
    if hiccups:
        state["hiccups"] = make_hiccups(duration, rng)
    policy = POLICIES[dispatch_name]
    scaler = scaler_fn or scaling.SCALERS[scaler_name]
    memory, scaler_memory, rows = {"rng": random.Random(seed + 1)}, {}, []
    next_decision = scaling.SCALE_INTERVAL_S
    for task in arrivals:
        while next_decision <= task["t"]:
            advance(state, next_decision)
            obs = scaler_obs(state, experiment, forecasts)
            busy = max(o["util"] for o in obs["pools"].values())
            want = scaler(obs, scaler_memory)
            if OVERLOAD_GUARD:
                want = scaling.react_to_queue(obs, want)
            apply_scaling(state, want, rng, calib, busy)
            next_decision += scaling.SCALE_INTERVAL_S
        advance(state, task["t"])
        dropped = dispatch(state, task, policy, memory, rng, calib)
        if dropped:
            rows.append(dropped)
    state["metering"] = False
    advance(state, state["now"] + 3600)                    # let every queued task finish
    for j in state["finished"]:
        rows.append({"task_id": j["task"]["task_id"], "job_kind": j["kind"], "server_id": j["pool"],
                     "status": "ok", "wait_s": j["started"] - j["arrived"],
                     "run_s": j["finished"] - j["started"],
                     "latency_s": j["finished"] - j["arrived"] + calib["overhead_s"]})
    return rows, {"cpu_s": state["cpu_s"], "starts": state["starts"], "stops": state["stops"]}


# ---------- BLOCK 5: fit the laptop hiccups to the live repeats ----------
HICCUP_GRID = {"per_minute": [0.5, 1.0, 2.0],
               "factor": [(2.0, 5.0), (3.0, 8.0), (5.0, 12.0)],
               "length_s": [(1.0, 4.0), (3.0, 8.0), (6.0, 15.0)]}
FIT_SCALERS = ["fixed", "threshold", "forecast", "all_on"]


def mean_costs(calib, arrivals, forecasts, seeds):
    out = {}
    for name in FIT_SCALERS:
        out[name] = statistics.mean(summarise(simulate("best_fit", name, arrivals, calib, forecasts,
                                                        seed=s)[0])["cost"] for s in seeds)
    return out


def fit_hiccups(calib, arrivals, forecasts, live, seeds=range(6)):
    # try every combination; keep the one whose mean cost per scaler is closest to live
    global HICCUP
    best = None
    for pm in HICCUP_GRID["per_minute"]:
        for fac in HICCUP_GRID["factor"]:
            for ln in HICCUP_GRID["length_s"]:
                HICCUP = {"per_minute": pm, "factor": fac, "length_s": ln}
                sims = mean_costs(calib, arrivals, forecasts, seeds)
                err = sum((sims[n] - statistics.mean(live[f"best_fit+{n}"])) ** 2
                          for n in FIT_SCALERS if f"best_fit+{n}" in live)
                if best is None or err < best[0]:
                    best = (err, dict(HICCUP))
    HICCUP = best[1]
    calib["hiccup"] = {"per_minute": HICCUP["per_minute"], "factor": list(HICCUP["factor"]),
                       "length_s": list(HICCUP["length_s"]), "fit_error": best[0]}
    with open(CALIB_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    return calib


def use_fitted_hiccups(calib):
    global HICCUP
    h = calib.get("hiccup")
    if h:
        HICCUP = {"per_minute": h["per_minute"], "factor": tuple(h["factor"]), "length_s": tuple(h["length_s"])}


# ---------- BLOCK 6: compare with the live repeats ----------
def live_costs(db_path=DB_PATH, last=12):
    con = sqlite3.connect(db_path)
    keep = set(half_size_runs(con))
    runs = [r for r in con.execute("SELECT run_id, policy FROM run_info WHERE kind = 'scaling' "
                                   "ORDER BY saved_at DESC").fetchall() if r[0] in keep][:last]
    out = {}
    for run_id, policy in reversed(runs):
        rows = con.execute("SELECT status, latency_s FROM task_log WHERE run_id = ?", (run_id,)).fetchall()
        cost = (sum(l for s, l in rows if s == "ok") + 20 * sum(1 for s, _ in rows if s != "ok")) / len(rows)
        out.setdefault(policy, []).append(cost)
    con.close()
    return out


if __name__ == "__main__":
    calib = calibrate()
    print("Calibrated from the live scaling runs: "
          f"start-up median {statistics.median(calib['startup_idle_s']):.1f} s when idle "
          f"({len(calib['startup_idle_s'])} starts), {statistics.median(calib['startup_busy_s']):.1f} s when "
          f"overloaded ({len(calib['startup_busy_s'])} starts); overhead {calib['overhead_s'] * 1000:.0f} ms")
    arrivals = workload.make_arrivals(workload.load_windows(), **EXPERIMENT)
    forecasts = scaling.load_forecasts()
    live = live_costs()
    print("Fitting the size, length and frequency of laptop hiccups to the live runs (about 2-4 min) ...")
    calib = fit_hiccups(calib, arrivals, forecasts, live)
    h = calib["hiccup"]
    print(f"  best: {h['per_minute']} per minute, {h['factor'][0]:.0f}-{h['factor'][1]:.0f}x slower, "
          f"lasting {h['length_s'][0]:.0f}-{h['length_s'][1]:.0f} s (fit error {h['fit_error']:.3f})")
    seeds = range(10, 30)                     # fresh seeds, not the ones used for fitting
    print(f"\nSimulating every scaler with {len(seeds)} seeds (random hiccups and start-up times) ...")
    print(f"\n{'scaler':<11}{'sim mean':>9}{'sim runs that tipped (cost > 1)':>34}{'sim CPU-s':>11}"
          f"{'live mean':>11}   live runs")
    for name in ["fixed", "threshold", "forecast", "all_on"]:
        costs, cpus = [], []
        for s in seeds:
            rows, extra = simulate("best_fit", name, arrivals, calib, forecasts, seed=s)
            costs.append(summarise(rows)["cost"])
            cpus.append(extra["cpu_s"])
        tipped = sum(c > 1.0 for c in costs)
        lv = live.get(f"best_fit+{name}", [])
        lv_txt = " / ".join(f"{c:.2f}" for c in lv) if lv else "-"
        lv_mean = f"{statistics.mean(lv):.3f}" if lv else "-"
        print(f"{name:<11}{statistics.mean(costs):>9.3f}{f'{tipped} of {len(costs)}':>34}"
              f"{statistics.mean(cpus):>11.0f}{lv_mean:>11}   {lv_txt}")
