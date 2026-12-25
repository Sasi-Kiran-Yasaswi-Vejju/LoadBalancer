"""
G064 - Milestone 9: ADRS (Adaptive Dynamic Reward System), exactly as in the paper (Sec. 3, Eq. 9-11).

Every objective i has a goal g_i, and after each episode we measure o_i.

  normalised error   e_i = (o_i - g_i) / g_i        objective to minimise (latency, drops, ...)
                     e_i = (g_i - o_i) / g_i        objective to maximise (throughput, ...)
  violations         v_i = max(e_i, 0)              only missed goals count
  priorities         p_i = v_i / sum_j v_j          the worst miss gets the biggest share
  update             w_i <- w_i + eta * p_i * e_i               if the goal was missed  (e_i > 0)
                     w_i <- w_i - eta * (w_i - w0_i)            if it was met: drift back to the start
  bounds             w_min <= w_i <= w_max

One change from the paper, so that weights of very different sizes (drop weight 20, overload
weight 0.5) can share one learning rate: the increase is measured in units of the weight's own
starting value, i.e.  w_i <- w_i + eta * p_i * e_i * w0_i.  This is the paper's rule with a
per-objective learning rate eta_i = eta * w0_i.

The same functions serve BOTH agents (dispatch and scaling): each just has its own objective table.
"""

# ---------- BLOCK 1: the objective tables ----------
# metric      : the name of the number the environment reports at the end of an episode
# weights are in "task-seconds", the unit of the rest of the reward (a drop costs w seconds, ...)
DISPATCH_OBJECTIVES = {
    "latency":  {"metric": "p95_latency",   "goal": 1.0,   "kind": "min", "w0": 1.0,  "lo": 0.5, "hi": 3.0},
    "drops":    {"metric": "drop_rate",     "goal": 0.005, "kind": "min", "w0": 20.0, "lo": 10.0, "hi": 100.0},
    "overload": {"metric": "overload_rate", "goal": 0.25,  "kind": "min", "w0": 0.5,  "lo": 0.1, "hi": 5.0},
}

# the scaling agent (Milestone 10): the same two service goals, plus the resource cost it must save.
# measured in the harsh scaling simulator: one replica per pool uses 0.21-0.33 CPU-seconds per task,
# all replicas on 0.40-0.63. The goal (0.40) sits at the edge: extra replicas only when they are needed.
SCALER_OBJECTIVES = {
    "latency": {"metric": "p95_latency",  "goal": 1.0,   "kind": "min", "w0": 1.0,  "lo": 0.5,  "hi": 3.0},
    "drops":   {"metric": "drop_rate",    "goal": 0.005, "kind": "min", "w0": 20.0, "lo": 10.0, "hi": 100.0},
    "cpu":     {"metric": "cpu_per_task", "goal": 0.40,  "kind": "min", "w0": 0.5,  "lo": 0.05, "hi": 3.0},
}
ETA = 0.1


# ---------- BLOCK 2: state ----------
def new_adrs(objectives, eta=ETA, adaptive=True):
    # adaptive=False keeps every weight at w0: the "fixed reward" agent we compare against
    return {"objectives": objectives, "eta": eta, "adaptive": adaptive,
            "w": {name: o["w0"] for name, o in objectives.items()}, "log": []}


def weights(adrs):
    return dict(adrs["w"])


# ---------- BLOCK 3: one update after an episode ----------
def normalised_errors(adrs, observed):
    e = {}
    for name, o in adrs["objectives"].items():
        value = observed[o["metric"]]
        if o["kind"] == "min":
            e[name] = (value - o["goal"]) / o["goal"]
        else:
            e[name] = (o["goal"] - value) / o["goal"]
    return e


def update(adrs, observed):
    e = normalised_errors(adrs, observed)
    v = {n: max(x, 0.0) for n, x in e.items()}
    total = sum(v.values())
    p = {n: (v[n] / total if total > 0 else 0.0) for n in v}
    if adrs["adaptive"]:
        for name, o in adrs["objectives"].items():
            w = adrs["w"][name]
            if e[name] > 0:
                w = w + adrs["eta"] * p[name] * e[name] * o["w0"]
            else:
                w = w - adrs["eta"] * (w - o["w0"])
            adrs["w"][name] = max(o["lo"], min(o["hi"], w))
    adrs["log"].append({"errors": e, "weights": weights(adrs)})
    return weights(adrs)


# ---------- BLOCK 3b: live only - back to the start weights after a collapse ----------
# During a collapse the weights run into their ceilings, and Eq. 10's drift (10% of the gap per episode)
# needs several minutes to bring them back, long after the cluster is fine again.
COLLAPSE_P95 = 3.0        # collapse: p95 above 3 x its goal ...
COLLAPSE_UNSERVED = 0.05  # ... or more than 5% of the requests dropped, failed or shed
RECOVERED_AFTER = 3       # healthy live episodes in a row before the reset


def recover(adrs, observed):
    # call after update(). Healthy = the two service goals (p95, drops) met and nearly everything served;
    # the resource goals (cpu, overload) are not needed. No collapse before -> nothing ever happens here.
    # Returns True when the weights were reset in this episode.
    p95_goal = adrs["objectives"]["latency"]["goal"]
    unserved = observed["drop_rate"] + observed.get("shed_rate", 0.0)
    if observed["p95_latency"] > COLLAPSE_P95 * p95_goal or unserved > COLLAPSE_UNSERVED:
        adrs["collapsed"], adrs["healthy"] = True, 0
        return False
    healthy = observed["p95_latency"] <= p95_goal and observed["drop_rate"] <= adrs["objectives"]["drops"]["goal"]
    adrs["healthy"] = adrs.get("healthy", 0) + 1 if healthy else 0
    if not adrs.get("collapsed") or adrs["healthy"] < RECOVERED_AFTER:
        return False
    adrs["w"] = {name: o["w0"] for name, o in adrs["objectives"].items()}
    adrs["collapsed"] = False
    return True


# ---------- BLOCK 4: quick check (python adrs.py) ----------
if __name__ == "__main__":
    a = new_adrs(DISPATCH_OBJECTIVES)
    episodes = [
        {"p95_latency": 0.6, "drop_rate": 0.0,   "overload_rate": 0.20},   # all goals met
        {"p95_latency": 2.5, "drop_rate": 0.02,  "overload_rate": 0.40},   # a slowdown episode
        {"p95_latency": 2.0, "drop_rate": 0.01,  "overload_rate": 0.35},
        {"p95_latency": 0.7, "drop_rate": 0.0,   "overload_rate": 0.22},   # back to normal
        {"p95_latency": 0.6, "drop_rate": 0.0,   "overload_rate": 0.20},
    ]
    print("episode  p95   drop%  over%  ->  w_latency  w_drops  w_overload")
    for i, ep in enumerate(episodes, 1):
        w = update(a, ep)
        print(f"{i:>7}  {ep['p95_latency']:4.1f}  {100*ep['drop_rate']:5.1f}  {100*ep['overload_rate']:5.0f}"
              f"  ->  {w['latency']:9.3f}  {w['drops']:7.2f}  {w['overload']:10.3f}")
