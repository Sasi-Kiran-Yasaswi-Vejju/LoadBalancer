"""
G064 - live stress test: overload the laptop on purpose in the middle of a run, the same way for
every policy, and compare how each one copes.

Timeline of each 120 s run:   0-30 s normal | 30-60 s CPU hogs running | 60-120 s normal (recovery)

Run (cluster must be up):
    python stress_live.py                       # dqn, best_fit and least_connections
    python stress_live.py dqn best_fit          # only these
"""

import sys
import time
import subprocess
import threading

import dispatcher
import workload
from scheduling import summarise, print_table

HOGS = 8                 # containers that each burn one CPU core
HOG_START_S = 30.0
HOG_STOP_S = 60.0
HOG_NAMES = [f"g064-hog{i}" for i in range(1, HOGS + 1)]


# ---------- BLOCK 1: start / stop the CPU hogs ----------
def start_hogs():
    for name in HOG_NAMES:
        subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "python:3.11-slim",
                        "python", "-c", "while True: pass"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def kill_hogs():
    # "kill", not "stop": python inside a container ignores the polite stop signal
    subprocess.run(["docker", "kill"] + HOG_NAMES, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def hog_timer(stop_event):
    t0 = time.time()
    while time.time() - t0 < HOG_START_S:
        if stop_event.wait(0.1):
            return
    print(f"  {HOG_START_S:.0f} s: starting {HOGS} CPU hogs ...", flush=True)
    start_hogs()
    while time.time() - t0 < HOG_STOP_S:
        if stop_event.wait(0.1):
            break
    print(f"  {HOG_STOP_S:.0f} s: killing the hogs ...", flush=True)
    kill_hogs()


# ---------- BLOCK 2: one stressed run ----------
def stressed_run(policy_name, arrivals):
    stop = threading.Event()
    timer = threading.Thread(target=hog_timer, args=(stop,), daemon=True)
    timer.start()          # starts counting at the same moment the dispatcher starts
    try:
        rows = dispatcher.run_policy(policy_name, arrivals, kind="stress")
    finally:
        stop.set()
        timer.join()
        kill_hogs()        # make sure nothing is left running, even after Ctrl+C
    return rows


# ---------- BLOCK 3: split the results into before / during / after ----------
def phase_of(row):
    t = (row["window"] - dispatcher.EXPERIMENT["start"]) * dispatcher.EXPERIMENT["window_seconds"]
    if t < HOG_START_S:
        return "1 before"
    if t < HOG_STOP_S:
        return "2 during"
    return "3 after"


if __name__ == "__main__":
    names = sys.argv[1:] or ["dqn", "best_fit", "least_connections"]
    kill_hogs()   # in case some are left over from earlier
    arrivals = workload.make_arrivals(workload.load_windows(), **dispatcher.EXPERIMENT)

    overall, phases = {}, {}
    for i, name in enumerate(names):
        if i > 0:
            print("  cooling down 10 s ...")
            time.sleep(10)
        rows = stressed_run(name, arrivals)
        overall[name] = summarise(rows)
        for ph in ["1 before", "2 during", "3 after"]:
            part = [r for r in rows if phase_of(r) == ph]
            if part:
                phases[f"{name} | {ph}"] = summarise(part)

    print_table(overall, title="LIVE STRESS TEST - whole run")
    print_table(phases, title="LIVE STRESS TEST - by phase (hogs run during phase 2)")
