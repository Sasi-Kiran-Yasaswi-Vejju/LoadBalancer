"""
G064 - Milestone 9: does ADRS help? DQN with ADRS vs the same DQN with fixed weights, in the simulator.

    python compare_adrs.py

It finds every trained file (dqn_adrs.zip, dqn_adrs_s2.zip, dqn_fixed*.zip, dqn_fixed2*.zip) and
reports each METHOD as the mean over its seeds, plus every file on its own.

Both agents were trained with the same seed, steps and reward terms; only ADRS differs. They are tested
on day 4 of the Azure trace (never used in training): 6 stretches x 2 loads x (normal, with a slowdown).
Scores use the SAME yardstick for everyone (cost = latency + 20 s per drop), not each agent's own reward.
"""

import glob
import json
import os
import re
import statistics

import workload
import simulator as sim
from scheduling import POLICIES, available_policies, dqn_from, summarise

METHODS = ["best_fit", "dqn", "dqn_fixed", "dqn_fixed2", "dqn_adrs"]


def find_models():
    # method -> list of policy names (one per seed); each file is registered as a policy
    found = {m: [] for m in METHODS}
    for m in ("best_fit", "dqn"):
        if m in available_policies():
            found[m].append(m)
    for path in sorted(glob.glob("dqn_*.zip")):
        hit = re.fullmatch(r"(dqn_(?:adrs|fixed2|fixed))(_s\d+)?\.zip", path)
        if hit:
            name = path[:-4]
            POLICIES[name] = dqn_from(path)
            found[hit.group(1)].append(name)
    return {m: names for m, names in found.items() if names}
STARTS = [900, 940, 980, 1020, 1060, 1100]       # day 4, 40 windows (80 s) each
RATES = [10.0, 14.0]                              # the live rate, and a heavier one
SLOWDOWN = [{"start": 30.0, "end": 42.0, "factor": 5.0}]


# ---------- BLOCK 1: one test ----------
def overload_rate(rows):
    # share of tasks that had to wait for a slot (the same definition ADRS uses in training)
    return sum(1 for r in rows if r["status"] == "ok" and r["wait_s"] > 1e-6) / len(rows)


def score(name, arrivals, calib, events):
    rows = sim.simulate(name, arrivals, calib, events=events)
    s = summarise(rows)
    return {"cost": s["cost"], "p95": s["p95_latency"], "drop_%": s["drop_%"],
            "over_%": 100 * overload_rate(rows), "mismatch_%": s["mismatch_%"]}


# ---------- BLOCK 2: all tests ----------
def run_all():
    windows = workload.load_windows()
    with open(sim.CALIBRATION_PATH) as f:
        calib = json.load(f)
    methods = find_models()
    names = [n for ns in methods.values() for n in ns]
    results = {n: {} for n in names}              # name -> (rate, stress) -> list of scores
    for rate in RATES:
        for start in STARTS:
            arrivals = workload.make_arrivals(windows, **dict(sim.EXPERIMENT, start=start, n_windows=40,
                                                              base_rate=rate))
            for stress, events in (("normal", None), ("slowdown", SLOWDOWN)):
                for n in names:
                    results[n].setdefault((rate, stress), []).append(score(n, arrivals, calib, events))
    return methods, results


# ---------- BLOCK 3: print ----------
def method_mean(results, names, key, col):
    return statistics.mean(r[col] for n in names for r in results[n][key])


def print_results(methods, results):
    cols = ["cost", "p95", "drop_%", "over_%", "mismatch_%"]
    keys = sorted(next(iter(results.values())))
    for key in keys:
        rate, stress = key
        print(f"\nrate {rate:.0f}/s, {stress}  (mean of {len(STARTS)} day-4 stretches and all seeds)")
        print(f"  {'method':<12}{'seeds':>6}" + "".join(f"{c:>11}" for c in cols))
        for m, names in methods.items():
            print(f"  {m:<12}{len(names):>6}" + "".join(f"{method_mean(results, names, key, c):>11.3f}"
                                                     for c in cols))
    print("\nevery trained file on its own (mean cost over all 24 tests):")
    for m, names in methods.items():
        for n in names:
            print(f"  {n:<16}{statistics.mean(r['cost'] for k in keys for r in results[n][k]):.3f}")
    # how often ADRS beats each fixed method, same seed, same test
    for rival in ("dqn_fixed", "dqn_fixed2"):
        if "dqn_adrs" in methods and rival in methods:
            wins = total = 0
            for a_name in methods["dqn_adrs"]:
                f_name = a_name.replace("dqn_adrs", rival)
                if f_name not in results:
                    continue
                for key in keys:
                    for a, f in zip(results[a_name][key], results[f_name][key]):
                        wins += a["cost"] < f["cost"]
                        total += 1
            print(f"dqn_adrs had a lower cost than {rival} (same seed) in {wins} of {total} tests")
    for path in sorted(glob.glob("adrs_log_dqn_adrs*.json")):
        w = [e["weights"] for e in json.load(open(path))]
        print(f"{path}: mean weights over training  latency {statistics.mean(x['latency'] for x in w):.2f}"
              f"  drops {statistics.mean(x['drops'] for x in w):.1f}"
              f"  overload {statistics.mean(x['overload'] for x in w):.2f}   (max drop weight "
              f"{max(x['drops'] for x in w):.1f})")


if __name__ == "__main__":
    print("Testing in the simulator (about 1 minute per trained file) ...")
    methods, results = run_all()
    print_results(methods, results)
