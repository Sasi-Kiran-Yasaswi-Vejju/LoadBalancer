"""
G064 - Milestone 14: the NODE AGENT. Runs on each server laptop (laptops 1-3) of the 4-laptop cluster.

    python node_agent.py laptop1          # the name must match a node in nodes.json

What it does
  - starts this laptop's always-on worker(s) and keeps the extra replica stopped
  - lets laptop 4 (the control laptop) start and stop replicas over HTTP, because the scaling agent
    can no longer run `docker` on other laptops itself
  - every 5 s sends this laptop's worker metrics to the log collector on laptop 4 (the mentor's
    "4th laptop for logs")

Two ways to run a worker, set per node in nodes.json ("mode"):
  docker    a container from the image g064-worker, with a CPU limit (cpus). Build the image once:
               docker build -t g064-worker worker
  process   the worker (worker/app.py) as a plain Python process - no Docker needed (any Windows,
            Linux or Mac laptop with `pip install fastapi uvicorn`). No CPU limit: the laptop's own
            speed decides, which is also real heterogeneity.

HTTP API (port agent_port, default 7000)
  GET  /health         this node, its mode, the time on its clock, and which replicas run
  POST /start/<id>     start a replica; answers when it is ready (or after 60 s with ok: false)
  POST /stop/<id>      stop a replica
"""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

from awake import keep_awake
from config import CONFIG

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_DIR = os.path.join(HERE, "worker")
IMAGE = "g064-worker"
MAX_QUEUE = 20
LOG_EVERY_S = CONFIG["live"]["node_log_every_s"]

node = {"name": None, "cfg": None, "control": None, "procs": {}, "lock": threading.Lock(), "log_ok": None}


# ---------- BLOCK 1: start / stop one worker ----------
def container_name(rid):
    return f"g064-{rid}"


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def worker_env(rid, v):
    return {"SERVER_ID": rid, "SERVER_TYPE": v["type"], "SLOTS": str(v["slots"]), "MAX_QUEUE": str(MAX_QUEUE)}


def is_running(rid):
    if node["cfg"]["mode"] == "docker":
        out = docker("inspect", "-f", "{{.State.Running}}", container_name(rid)).stdout.strip()
        return out == "true"
    p = node["procs"].get(rid)
    return p is not None and p.poll() is None


def answers(v, timeout=0.5):
    try:
        return requests.get(f"http://127.0.0.1:{v['port']}/metrics", timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def start(rid):
    v = node["cfg"]["replicas"][rid]
    began = time.time()
    with node["lock"]:
        if not is_running(rid):
            if node["cfg"]["mode"] == "docker":
                exists = docker("inspect", container_name(rid)).returncode == 0
                if exists:
                    docker("start", container_name(rid))
                else:
                    env = [x for k, val in worker_env(rid, v).items() for x in ("-e", f"{k}={val}")]
                    r = docker("run", "-d", "--name", container_name(rid), "-p", f"{v['port']}:8000",
                               "--cpus", str(v["cpus"]), *env, IMAGE)
                    if r.returncode != 0:
                        return {"ok": False, "error": r.stderr.strip()[-300:]}
            else:
                env = dict(os.environ, **worker_env(rid, v))
                node["procs"][rid] = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", str(v["port"]),
                     "--log-level", "warning"], cwd=WORKER_DIR, env=env)
    while time.time() - began < 60:                  # ready = the worker answers /metrics
        if answers(v):
            return {"ok": True, "startup_s": round(time.time() - began, 2)}
        time.sleep(0.2)
    return {"ok": False, "error": "did not answer within 60 s", "startup_s": round(time.time() - began, 2)}


def stop(rid):
    with node["lock"]:
        if node["cfg"]["mode"] == "docker":
            docker("stop", "-t", "2", container_name(rid))
        else:
            p = node["procs"].pop(rid, None)
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
    return {"ok": True}


# ---------- BLOCK 2: logs to laptop 4 ----------
def log_loop():
    url = f"http://{node['control']['host']}:{node['control']['port']}/log"
    while True:
        time.sleep(LOG_EVERY_S)
        workers = {}
        for rid, v in node["cfg"]["replicas"].items():
            if not is_running(rid):
                workers[rid] = {"up": False}
                continue
            try:                                     # the worker's own numbers: tasks running/waiting, completed, ...
                m = requests.get(f"http://127.0.0.1:{v['port']}/metrics", timeout=1).json()
                workers[rid] = dict(m, up=True, answering=True)
            except (requests.RequestException, ValueError):
                workers[rid] = {"up": True, "answering": False}
        try:
            requests.post(url, json={"node": node["name"], "t": time.time(), "mode": node["cfg"]["mode"],
                                     "workers": workers}, timeout=2)
            ok = True
        except requests.RequestException:
            ok = False                               # laptop 4 not up yet: keep going, try again in 5 s
        if ok != node["log_ok"]:
            print(f"  logs to laptop 4 ({url}): {'OK' if ok else 'not reachable (will keep trying)'}", flush=True)
            node["log_ok"] = ok


# ---------- BLOCK 3: the HTTP API for laptop 4 ----------
class Handler(BaseHTTPRequestHandler):           # library class: only the methods below are ours
    def reply(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply({"node": node["name"], "mode": node["cfg"]["mode"], "time": time.time(),
                        "replicas": {r: is_running(r) for r in node["cfg"]["replicas"]}})
        else:
            self.reply({"error": "unknown path"}, 404)

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if len(parts) == 2 and parts[0] in ("start", "stop") and parts[1] in node["cfg"]["replicas"]:
            result = start(parts[1]) if parts[0] == "start" else stop(parts[1])
            print(f"  {parts[0]} {parts[1]}: {result}", flush=True)
            self.reply(result)
        else:
            self.reply({"error": "use /start/<replica> or /stop/<replica> for a replica of this node"}, 404)

    def log_message(self, *args):
        pass


# ---------- BLOCK 4: main ----------
def main():
    keep_awake()
    if len(sys.argv) < 2:
        raise SystemExit("usage: python node_agent.py <node name from nodes.json>, e.g. laptop1")
    with open(os.path.join(HERE, "nodes.json")) as f:
        cfg = json.load(f)
    name = sys.argv[1]
    if name not in cfg["nodes"]:
        raise SystemExit(f"{name!r} is not in nodes.json; nodes: {list(cfg['nodes'])}")
    node.update({"name": name, "cfg": cfg["nodes"][name], "control": cfg["control"]})
    mode = node["cfg"]["mode"]
    if mode == "docker" and docker("image", "inspect", IMAGE).returncode != 0:
        print(f"Building the worker image {IMAGE} (once) ...", flush=True)
        if subprocess.run(["docker", "build", "-t", IMAGE, WORKER_DIR]).returncode != 0:
            raise SystemExit("docker build failed - is Docker Desktop running? Or set \"mode\": \"process\".")
    print(f"Node {name} ({mode} mode): replicas {list(node['cfg']['replicas'])}")
    for rid, v in node["cfg"]["replicas"].items():
        if v["always_on"]:
            print(f"  starting {rid} on port {v['port']}: {start(rid)}", flush=True)
        else:
            stop(rid)
    threading.Thread(target=log_loop, daemon=True).start()
    port = node["cfg"].get("agent_port", CONFIG["ports"]["node_agent"])
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Node agent listening on port {port}. Laptop 4 can now control this node.  Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping this node's workers ...")
        for rid in node["cfg"]["replicas"]:
            stop(rid)


if __name__ == "__main__":
    main()
