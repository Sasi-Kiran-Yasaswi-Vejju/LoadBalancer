"""
G064 - Milestone 2 check: send every job kind to every server and compare how long they take.
Run on your laptop (not inside Docker) after `docker compose up -d --build`:
    python test_cluster.py
"""

import time
import requests
from concurrent.futures import ThreadPoolExecutor

SERVERS = {
    "cpu-1": "http://localhost:8001",
    "gpu-1": "http://localhost:8002",
    "storage-1": "http://localhost:8003",
    "io-1": "http://localhost:8004",
}
JOB_KINDS = ["web", "analytics", "ml", "backup", "stream"]
WORK_UNITS = 100
REPEATS = 3


def send(url, task):
    t0 = time.time()
    r = requests.post(url + "/run", json=task, timeout=120)
    total = time.time() - t0
    if r.status_code != 200:
        return {"ok": False, "status": r.status_code, "total_s": total}
    out = r.json()
    out["ok"] = True
    out["total_s"] = total
    return out


def test_speed_matrix():
    # one task at a time, so we measure pure run time (no queueing)
    print(f"\nRun time in seconds (work_units={WORK_UNITS}, average of {REPEATS}):\n")
    print(f"{'server':<11}" + "".join(f"{k:>11}" for k in JOB_KINDS))
    task_id = 0
    for name, url in SERVERS.items():
        row = []
        for kind in JOB_KINDS:
            times = []
            for _ in range(REPEATS):
                task_id += 1
                res = send(url, {"task_id": task_id, "job_kind": kind, "work_units": WORK_UNITS})
                times.append(res.get("run_s", float("nan")))
            row.append(sum(times) / len(times))
        print(f"{name:<11}" + "".join(f"{t:>11.3f}" for t in row))


def test_queueing(server="cpu-1", n=12):
    # fire n tasks at once at one server: with 2 slots, later tasks must wait
    url = SERVERS[server]
    print(f"\nQueueing test: {n} 'analytics' tasks at once to {server}")
    tasks = [{"task_id": 1000 + i, "job_kind": "analytics", "work_units": WORK_UNITS * 10} for i in range(n)]
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(send, url, t) for t in tasks]
        time.sleep(0.2)   # tasks are 10x bigger here, so the server is still busy when we look
        print("  metrics while busy:", requests.get(url + "/metrics").json())
        results = [f.result() for f in futures]
    waits = sorted(r.get("wait_s", 0) for r in results if r["ok"])
    print(f"  wait times (s): {[round(w, 2) for w in waits]}")


def show_metrics():
    print("\nFinal metrics:")
    for name, url in SERVERS.items():
        m = requests.get(url + "/metrics").json()
        print(f"  {name:<10} completed={m['completed']:<4} dropped={m['dropped']:<3} busy_s={m['busy_seconds']}")


if __name__ == "__main__":
    test_speed_matrix()
    test_queueing()
    show_metrics()
