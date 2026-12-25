"""
G064 - Milestone 14: check the 4-laptop cluster BEFORE a run. Run it on laptop 4 (control + logs):

    python network_check.py

For every server laptop in nodes.json it checks:
  1. the node agent answers (port agent_port, default 7000), its mode, and which replicas run
  2. its clock: the difference from this laptop's clock (big gaps only matter for reading the logs)
  3. every always-on worker answers /metrics from HERE, and how long a round trip takes
  4. one real task on every always-on worker, end to end
Each failure is printed with the usual fix.
"""

import json
import statistics
import sys
import time

import requests

from config import CONFIG

AGENT_PORT = CONFIG["ports"]["node_agent"]     # used when nodes.json gives no agent_port
TRIES = 10


def rtt_ms(url):
    times = []
    for _ in range(TRIES):
        t = time.time()
        requests.get(url, timeout=2)
        times.append(1000 * (time.time() - t))
    return statistics.median(times), max(times)


def main():
    try:
        with open("nodes.json") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        raise SystemExit("No nodes.json here. Copy nodes.example.json to nodes.json and put in the laptops' IPs.")
    problems = 0
    print(f"Control laptop (this one) should be {cfg['control']['host']}; logs go to port {cfg['control']['port']}\n")
    for name, n in cfg["nodes"].items():
        agent = f"http://{n['host']}:{n.get('agent_port', AGENT_PORT)}"
        print(f"{name}  ({n['host']}, {n.get('mode', 'docker')} mode)")
        # 1-2. node agent and clock
        try:
            t0 = time.time()
            h = requests.get(agent + "/health", timeout=3).json()
            t1 = time.time()
            skew = h["time"] - (t0 + t1) / 2
            running = [r for r, up in h["replicas"].items() if up]
            print(f"  node agent      OK   running: {running or 'nothing'}   clock difference {skew:+.2f} s"
                  + ("   <- sync the clocks (Windows: Settings > Time > Sync now)" if abs(skew) > 2 else ""))
        except requests.RequestException:
            problems += 1
            print(f"  node agent      FAIL  {agent} does not answer. On {name}: is `python node_agent.py {name}` "
                  f"running? Is port {n.get('agent_port', AGENT_PORT)} open in its firewall? Is the IP right "
                  f"(ipconfig)? Same Wi-Fi as this laptop?")
            continue
        # 3-4. workers
        for rid, v in n["replicas"].items():
            if not v["always_on"]:
                continue
            url = f"http://{n['host']}:{v['port']}"
            try:
                med, worst = rtt_ms(url + "/metrics")
                t = time.time()
                r = requests.post(url + "/run", json={"task_id": "check", "job_kind": "web", "work_units": 20},
                                  timeout=10).json()
                total = 1000 * (time.time() - t)
                net = total - 1000 * (r["wait_s"] + r["run_s"])
                print(f"  {rid:<14}  OK   round trip {med:.1f} ms (worst {worst:.1f})   test task {total:.0f} ms, "
                      f"of which network + overhead {net:.0f} ms")
                if med > 20:
                    print(f"  {'':<14}       slow network: use a cable or a closer Wi-Fi access point if you can")
            except requests.RequestException:
                problems += 1
                print(f"  {rid:<14}  FAIL  {url} does not answer from here. Port {v['port']} open in {name}'s "
                      f"firewall? Did the node agent say the worker started?")
        print()
    print("All good - start the run with:  python live_system.py cluster rate=12" if problems == 0
          else f"{problems} problem(s) - fix them and run this check again.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
