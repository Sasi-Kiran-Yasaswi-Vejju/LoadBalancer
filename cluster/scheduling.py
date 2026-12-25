"""
G064 - shared pieces used by BOTH the live dispatcher and the simulator:
the cluster description, the scheduling policies, and the summary numbers.

Every policy is a plain function:  policy(task, view, memory) -> server_id
  task   {"job_kind": "ml", "work_units": 420, ...}
  view   {"cpu-1": {"inflight": 3, "slots": 2}, ...}   what the scheduler can see right now
  memory a dict the policy may use to remember things between calls (e.g. round-robin position)
"""

from config import CONFIG

SERVERS = {
    # slots = tasks that may run at once; cpus = the Docker CPU limit in docker-compose.yml
    "cpu-1":     {"url": "http://localhost:8001", "slots": 2, "cpus": 2.0},
    "gpu-1":     {"url": "http://localhost:8002", "slots": 4, "cpus": 4.0},
    "storage-1": {"url": "http://localhost:8003", "slots": 2, "cpus": 1.0},
    "io-1":      {"url": "http://localhost:8004", "slots": 4, "cpus": 1.0},
}
MAX_QUEUE = 20


POOL_OF_TYPE = {"cpu": "cpu-1", "gpu": "gpu-1", "storage": "storage-1", "io": "io-1"}
REPLICAS = {}   # every container in docker-compose.yml: replica id -> pool, url, slots, cpus, ...


def read_compose(path=None):
    # keep slots and CPU limits in step with docker-compose.yml, so changing the cluster there
    # is enough - the simulator then models the cluster as it really is.
    # Also lists every replica (Milestone 7b): the four always-on servers plus the extra ones.
    import os
    import re
    path = path or os.environ.get("G064_COMPOSE", "docker-compose.yml")   # scale_live.py uses its own file
    if not os.path.exists(path):
        for sid, v in SERVERS.items():
            REPLICAS[sid] = dict(v, pool=sid, service=None, always_on=True)
        return
    services, current = {}, None
    for line in open(path):
        text = line.split("#")[0].rstrip()
        if re.match(r"^  [A-Za-z0-9_-]+:\s*$", text):            # a service name, e.g. "  cpu-server:"
            current = text.strip()[:-1]
            services[current] = {"service": current, "always_on": True}
            continue
        if current is None:
            continue
        t = text.strip()
        if t.startswith("SERVER_ID:"):
            services[current]["id"] = t.split(":", 1)[1].strip().strip('"')
        elif t.startswith("SERVER_TYPE:"):
            services[current]["type"] = t.split(":", 1)[1].strip().strip('"')
        elif t.startswith("SLOTS:"):
            services[current]["slots"] = int(t.split(":", 1)[1].strip().strip('"'))
        elif t.startswith("cpus:"):
            services[current]["cpus"] = float(t.split(":", 1)[1].strip().strip('"'))
        elif t.startswith("ports:"):
            services[current]["port"] = int(re.search(r'"(\d+):', t).group(1))
        elif t.startswith("profiles:"):
            services[current]["always_on"] = False
    for v in services.values():
        if "id" not in v:
            continue
        pool = POOL_OF_TYPE[v["type"]]
        REPLICAS[v["id"]] = {"pool": pool, "service": v["service"], "always_on": v["always_on"],
                             "url": f"http://localhost:{v['port']}", "slots": v["slots"], "cpus": v["cpus"]}
        if v["id"] in SERVERS:                                    # the four original servers
            SERVERS[v["id"]]["slots"] = v["slots"]
            SERVERS[v["id"]]["cpus"] = v["cpus"]


def read_nodes(path):
    # Milestone 14 - the 4-laptop cluster: replicas live on other laptops, listed in nodes.json.
    # Every replica gets the laptop's address and the name of the node that hosts it.
    import json
    with open(path) as f:
        cfg = json.load(f)
    for node, n in cfg["nodes"].items():
        for rid, v in n["replicas"].items():
            pool = POOL_OF_TYPE[v["type"]]
            REPLICAS[rid] = {"pool": pool, "service": None, "always_on": v["always_on"], "node": node,
                             "url": f"http://{n['host']}:{v['port']}", "slots": v["slots"], "cpus": v["cpus"]}
            if rid in SERVERS:
                SERVERS[rid]["slots"] = v["slots"]
                SERVERS[rid]["cpus"] = v["cpus"]
    return cfg


def _load_cluster():
    # G064_NODES=nodes.json (set by `... cluster` on the command line) -> the 4-laptop cluster;
    # otherwise the Docker cluster on this laptop, from the compose file
    import os
    nodes = os.environ.get("G064_NODES")
    if nodes:
        return read_nodes(nodes)
    read_compose()
    return None


CLUSTER = _load_cluster()       # the nodes.json contents in 4-laptop mode, else None
SERVER_IDS = list(SERVERS)

# best server for each application (from the Milestone 2 speed table)
BEST_SERVER = {"web": "cpu-1", "analytics": "cpu-1", "ml": "gpu-1",
               "backup": "storage-1", "stream": "io-1"}


# ---------- policies ----------
def policy_round_robin(task, view, memory):
    memory["next"] = (memory.get("next", -1) + 1) % len(SERVER_IDS)
    return SERVER_IDS[memory["next"]]


def policy_least_connections(task, view, memory):
    # fewest tasks in flight per slot; ties broken at random
    scores = {s: view[s]["inflight"] / view[s]["slots"] for s in SERVER_IDS}
    best = min(scores.values())
    return memory["rng"].choice([s for s in SERVER_IDS if scores[s] == best])


def policy_random(task, view, memory):
    return memory["rng"].choice(SERVER_IDS)


FALLBACK_FACTOR = 2   # best_fit leaves the best pool only when it has 2 x slots in flight


def policy_best_fit(task, view, memory):
    # go to the server built for this job; only if it is very busy (2 x its slots in flight), use
    # least connections instead. Waiting one round in the right queue (~0.1 s) beats running 3x slower
    # elsewhere. The first version fell back at 1 x slots: under overload almost every task then went
    # to the wrong pool, the work tripled, and the cluster stayed stuck even after replicas were added
    # (a "metastable failure").
    best = BEST_SERVER[task["job_kind"]]
    if view[best]["inflight"] < view[best]["slots"] * FALLBACK_FACTOR:
        return best
    return policy_least_connections(task, view, memory)


# ---------- the learned policy (Milestone 5) ----------
KINDS = ["web", "analytics", "ml", "backup", "stream"]
DQN_PATH = "dqn_dispatch.zip"


def make_obs(task, view):
    # what the RL agent sees: 4 server loads + 5-way job type + task size  (10 numbers)
    # load uses a log scale up to the drop point (slots + queue limit), so 16 and 46 tasks
    # in flight look different - the first version capped at 4 x slots and went blind
    import math
    import numpy as np
    load = [math.log1p(view[s]["inflight"]) / math.log1p(view[s]["slots"] + MAX_QUEUE) for s in SERVER_IDS]
    kind = [1.0 if task["job_kind"] == k else 0.0 for k in KINDS]
    size = [min(task["work_units"] / 1000.0, 2.0)]
    return np.array(load + kind + size, dtype=np.float32)


SHIELD_QUEUE = 4   # the agent may not pick a server that already has 4 tasks queued beyond its slots


def shield(task, view, choice, memory):
    # safety guard: if the chosen server is already backed up, use least connections instead.
    # Applied in training AND live, so the agent learns with the same rule it runs under.
    if view[choice]["inflight"] >= view[choice]["slots"] + SHIELD_QUEUE:
        return policy_least_connections(task, view, memory)
    return choice


# ---------- overload guard and admission control ----------
# A short stall of the laptop fills every queue at once. The dispatcher then spilled jobs into pools that
# run them 3-60x slower, the total work grew, and the cluster never came back (a "metastable failure").
# Two rules, used live around ANY dispatch policy; when nothing is backed up they change nothing:
#   guard  while some pool has a long queue, a job may only go to a pool that is good at it
#   shed   a pool whose queue passes SHED_ON rejects new requests until it has drained to SHED_OFF
# All limits are "tasks queued per slot" (queue 1.0 = one full round of waiting tasks).
GOOD_SERVERS = {"web": ("cpu-1", "gpu-1")}      # every other job kind: only its BEST_SERVER
GUARD_ON, GUARD_OFF = CONFIG["overload_guard"]["guard_on"], CONFIG["overload_guard"]["guard_off"]
SHED_ON, SHED_OFF = CONFIG["overload_guard"]["shed_on"], CONFIG["overload_guard"]["shed_off"]


def queue_per_slot(view):
    return {p: max(0, v["inflight"] - v["slots"]) / v["slots"] for p, v in view.items()}


def new_gate():
    return {"guard": False, "shedding": {p: False for p in SERVER_IDS}}


def admission(task, view, pool, gate):
    # -> (pool to use, True if the request must be rejected now)
    queue = queue_per_slot(view)
    if max(queue.values()) >= GUARD_ON:
        gate["guard"] = True
    elif max(queue.values()) <= GUARD_OFF:
        gate["guard"] = False
    for p, q in queue.items():
        if q >= SHED_ON:
            gate["shedding"][p] = True
        elif q <= SHED_OFF:
            gate["shedding"][p] = False
    best = BEST_SERVER[task["job_kind"]]
    if gate["guard"] and pool not in GOOD_SERVERS.get(task["job_kind"], (best,)):
        pool = best
    return pool, gate["shedding"][pool]


_MODEL_CACHE = {}   # loaded networks, so a file is read from disk only once (until it changes)


def load_dqn(path=DQN_PATH):
    import os
    key = (path, os.path.getmtime(path))
    if key not in _MODEL_CACHE:
        from stable_baselines3 import DQN
        _MODEL_CACHE[key] = DQN.load(path, device="cpu")
    return _MODEL_CACHE[key]


def policy_dqn(task, view, memory):
    if "model" not in memory:                     # load the trained network once
        memory["model"] = load_dqn()
    action, _ = memory["model"].predict(make_obs(task, view), deterministic=True)
    return shield(task, view, SERVER_IDS[int(action)], memory)


def dqn_from(path):
    # the same DQN policy, reading another trained file (Milestone 9: dqn_adrs.zip, dqn_fixed.zip)
    def policy(task, view, memory):
        if "model" not in memory:
            memory["model"] = load_dqn(path)
        action, _ = memory["model"].predict(make_obs(task, view), deterministic=True)
        return shield(task, view, SERVER_IDS[int(action)], memory)
    return policy


MODEL_FILES = {"dqn": DQN_PATH, "dqn_fixed": "dqn_fixed.zip", "dqn_adrs": "dqn_adrs.zip",
               "dqn_joint": "dqn_joint.zip"}         # Milestone 11: trained together with the scaler

POLICIES = {
    "round_robin": policy_round_robin,
    "least_connections": policy_least_connections,
    "random": policy_random,
    "best_fit": policy_best_fit,
    "dqn": policy_dqn,
    "dqn_fixed": dqn_from(MODEL_FILES["dqn_fixed"]),
    "dqn_adrs": dqn_from(MODEL_FILES["dqn_adrs"]),
    "dqn_joint": dqn_from(MODEL_FILES["dqn_joint"]),
}


def register_model_files():
    # every other trained dispatcher in the folder runs by its file name, e.g. dqn_adrs_s2.zip -> "dqn_adrs_s2"
    import glob
    for path in sorted(glob.glob("dqn_*.zip")):
        name = path[:-4]
        if name in POLICIES or path == DQN_PATH or "candidate" in name or name.endswith("_last"):
            continue
        MODEL_FILES[name] = path
        POLICIES[name] = dqn_from(path)


register_model_files()


def available_policies():
    # every policy, except the learned ones whose model file does not exist yet
    import os
    return [p for p in POLICIES if p not in MODEL_FILES or os.path.exists(MODEL_FILES[p])]


# ---------- summary numbers ----------
def percentile(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]


DROP_COST_S = 20.0   # a dropped task counts as 20 s of latency in the "cost" column (same as the RL reward)


def summarise(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    lat = [r["latency_s"] for r in ok]
    n = len(rows)
    dropped = sum(r["status"] != "ok" for r in rows)
    return {
        "tasks": n,
        "cost": (sum(lat) + DROP_COST_S * dropped) / n,   # one number that cannot be gamed by dropping
        "drop_%": 100 * sum(r["status"] == "dropped" for r in rows) / n,
        "shed_%": 100 * sum(r["status"] == "shed" for r in rows) / n,      # rejected early (also in the cost)
        "error_%": 100 * sum(r["status"].startswith("error") for r in rows) / n,
        "mean_latency": sum(lat) / len(lat) if lat else float("nan"),
        "p95_latency": percentile(lat, 95),
        "mean_wait": sum(r["wait_s"] for r in ok) / len(ok) if ok else float("nan"),
        "mismatch_%": 100 * sum(r["server_id"] != BEST_SERVER[r["job_kind"]] for r in rows) / n,
        "share": {s: sum(1 for r in rows if r["server_id"] == s) / n for s in SERVER_IDS},
    }


def print_table(results, title=""):
    if title:
        print(f"\n{title}")
    w = max([19] + [len(n) + 2 for n in results])
    print(f"{'policy':<{w}}{'tasks':>6}{'cost':>7}{'drop%':>7}{'err%':>6}{'mean_lat':>10}"
          f"{'p95_lat':>9}{'mean_wait':>11}{'mismatch%':>11}   share cpu/gpu/sto/io")
    for name, s in results.items():
        sh = "/".join(f"{100 * s['share'][x]:.0f}" for x in SERVER_IDS)
        print(f"{name:<{w}}{s['tasks']:>6}{s['cost']:>7.3f}{s['drop_%']:>7.1f}{s['error_%']:>6.1f}"
              f"{s['mean_latency']:>10.3f}{s['p95_latency']:>9.3f}{s['mean_wait']:>11.3f}"
              f"{s['mismatch_%']:>11.1f}   {sh}")
