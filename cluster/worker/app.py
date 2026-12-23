"""
G064 - Milestone 2: one "server" of the mini-cloud.
The same code runs in all four containers; environment variables decide what kind of server it is.

Endpoints
  POST /run      do one task (real work), wait in a queue if all slots are busy, reject if the queue is full
  GET  /metrics  current load of this server (the scheduler reads this before every decision)
"""

import os
import time
import asyncio
import hashlib
import tempfile
from fastapi import FastAPI, HTTPException, Body

# ---------- BLOCK 1: who am I? (set per container in docker-compose.yml) ----------
SERVER_ID = os.environ.get("SERVER_ID", "server-1")
SERVER_TYPE = os.environ.get("SERVER_TYPE", "cpu")       # cpu | gpu | storage | io
SLOTS = int(os.environ.get("SLOTS", "2"))                # tasks that can run at the same time
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "20"))       # waiting tasks allowed before we drop

# ---------- BLOCK 2: the five applications and server strengths ----------
# Which resource each application mostly uses
JOB_RESOURCE = {
    "web": "cpu",          # small, latency-sensitive (Azure "Interactive")
    "analytics": "cpu",    # heavy batch compute (Azure "Delay-insensitive")
    "ml": "gpu",           # model inference / training step
    "backup": "storage",   # large sequential writes
    "stream": "io",        # many small reads/writes
}

# How fast each server type runs each application (1.0 = baseline, 4.0 = four times faster).
# This is how heterogeneity is emulated: same laptop, different strengths per server.
AFFINITY = {
    "cpu":     {"web": 1.0, "analytics": 1.5, "ml": 0.5, "backup": 0.5, "stream": 0.7},
    "gpu":     {"web": 0.8, "analytics": 1.0, "ml": 4.0, "backup": 0.5, "stream": 0.7},  # emulated GPU
    "storage": {"web": 0.6, "analytics": 0.5, "ml": 0.3, "backup": 2.0, "stream": 1.0},
    "io":      {"web": 0.8, "analytics": 0.5, "ml": 0.3, "backup": 1.0, "stream": 2.0},
}

# ---------- BLOCK 3: live counters (a plain dict) ----------
state = {
    "running": 0,
    "waiting": 0,
    "completed": 0,
    "dropped": 0,
    "busy_seconds": 0.0,   # total time slots spent working; the scheduler turns this into utilisation
    "started_at": time.time(),
}
slots = asyncio.Semaphore(SLOTS)   # library object: a counter that lets only SLOTS tasks in at once

BUF = os.urandom(1024 * 1024)      # 1 MB of random bytes used as CPU work material


# ---------- BLOCK 4: the real work ----------
def cpu_work(rounds):
    # hashing 1 MB releases Python's GIL, so several slots really use several cores
    for _ in range(rounds):
        hashlib.sha256(BUF).digest()


def storage_work(rounds):
    # write rounds x 256 KB to disk, force it to disk, read it back
    chunk = BUF[: 256 * 1024]
    with tempfile.NamedTemporaryFile(delete=True) as f:   # system temp folder: /tmp in Docker, %TEMP% on Windows
        for _ in range(rounds):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        while f.read(1024 * 1024):
            pass


def io_work(rounds):
    # many tiny write+read operations, forcing some of them to disk
    small = BUF[:4096]
    with tempfile.NamedTemporaryFile(delete=True) as f:   # system temp folder: /tmp in Docker, %TEMP% on Windows
        for i in range(rounds * 5):
            f.write(small)
            f.flush()
            if i % 10 == 0:
                os.fsync(f.fileno())
            f.seek(0)
            f.read(4096)


def do_work(job_kind, work_units):
    speed = AFFINITY[SERVER_TYPE].get(job_kind, 1.0)
    rounds = max(1, int(work_units / speed))
    resource = JOB_RESOURCE.get(job_kind, "cpu")
    if resource in ("cpu", "gpu"):
        cpu_work(rounds)
    elif resource == "storage":
        storage_work(rounds)
    else:
        io_work(rounds)


# ---------- BLOCK 5: the web server ----------
app = FastAPI()   # library object: holds the routes below


@app.post("/run")
async def run_task(task: dict = Body(...)):
    # task looks like {"task_id": 7, "job_kind": "ml", "work_units": 100}
    if state["waiting"] >= MAX_QUEUE:
        state["dropped"] += 1
        raise HTTPException(status_code=503, detail="queue full")   # the scheduler counts this as a drop

    arrived = time.time()
    state["waiting"] += 1
    async with slots:                      # wait here until a slot is free
        state["waiting"] -= 1
        state["running"] += 1
        start = time.time()
        try:
            # run the blocking work in a thread so the server can still answer /metrics
            await asyncio.to_thread(do_work, task.get("job_kind", "web"), task.get("work_units", 50))
        finally:
            run = time.time() - start
            state["running"] -= 1
            state["completed"] += 1
            state["busy_seconds"] += run

    return {
        "task_id": task.get("task_id"),
        "server_id": SERVER_ID,
        "server_type": SERVER_TYPE,
        "wait_s": round(start - arrived, 4),
        "run_s": round(run, 4),
    }


@app.get("/metrics")
async def metrics():
    return {
        "server_id": SERVER_ID,
        "server_type": SERVER_TYPE,
        "slots": SLOTS,
        "running": state["running"],
        "waiting": state["waiting"],
        "utilisation": round(state["running"] / SLOTS, 3),   # 0..1 right now
        "completed": state["completed"],
        "dropped": state["dropped"],
        "busy_seconds": round(state["busy_seconds"], 3),
        "uptime_s": round(time.time() - state["started_at"], 1),
    }
