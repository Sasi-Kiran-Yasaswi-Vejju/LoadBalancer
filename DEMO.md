# G064 demo – 2-minute talking points

**Start:** `powershell -ExecutionPolicy Bypass -File demo.ps1`  **Stop:** `powershell -ExecutionPolicy Bypass -File stop_demo.ps1`

Start it 3 minutes before you speak, so the charts have some history. Keep the laptop plugged in and the lid open.
Three windows play laptops 1–3 (the servers), a fourth plays laptop 4 (both agents and the logs). Today all four
run on one machine; on real laptops only the IP addresses in `nodes.json` change.

## What to say, panel by panel

| Time | Panel | Say |
|---|---|---|
| 0:00 | **Top row** | "This is a small cloud running live. The requests follow a real Microsoft Azure trace, sped up: 5 minutes of Azure is 2 seconds here. Our goal is that 95 % of requests finish within 1 second." |
| 0:15 | **Laptops** | "Three server laptops: CPU, GPU-type, and storage plus I/O. Each sends its logs to the fourth laptop every 5 seconds. Green means the log is fresh." |
| 0:30 | **Cluster: replicas per pool** | "Each pool can run one or two copies of its server. Green is running, dashed is switched off to save CPU." |
| 0:40 | **Request rate, p95 latency, replicas** | "Blue is the real load, the dashed line is our Auto-SARIMA forecast. In the middle is latency against the 1-second goal." |
| 0:55 | **Agent 1 · dispatch** | "The first agent, a DQN, picks a server pool for every single request. 'No' under *best server* is not a mistake: web jobs often go to the GPU server because it runs them nearly as fast and has room." |
| 1:15 | **Agent 2 · scaling** | "The second agent, a PPO, looks at load and forecast every 5 seconds and decides how many replicas each pool gets. A green arrow adds one, a red arrow removes one." |
| 1:30 | **ADRS** (both panels) | "This is the idea of our paper. Every 15 seconds each goal is checked. Miss a goal and its weight in the reward goes up; meet it and the weight drifts back. So nobody has to tune the reward by hand." |
| 1:50 | **Continual learning** | "The system can also retrain itself from its own logs and swap in a better agent without stopping. The table shows earlier cycles; for this demo it is switched off." |

## If something catches the eye

- **p95 turns red for about 10 seconds.** "The disk of this one laptop stalls for 2–3 seconds now and then. Watch it recover." It comes back by itself.
- **"Shed early" goes up.** "When a queue gets too long we refuse new requests at once instead of letting everything slow down. They are counted separately from drops."
- **The CPU goal shows "missed" and its weight climbs.** "The goal of 0.40 was set for our smaller test cluster; this one has twice the CPU. It shows ADRS reacting to a goal it keeps missing."

## Likely questions

- **Is it better than simple rules?** Live, on a fixed cluster at normal load, it ties with our best hand-written rule: 0.147 against 0.145 s, 3 runs each. In the simulator it was faster (0.155 against 0.205 s, 3 seeds). The gain showed when the cluster changed: after we cut one server's CPU to a quarter, a retrained DQN reached 0.173 s and the rule 0.214 s.
- **What if there is too much load?** Tested live: 2 minutes at 90 requests/s, about a third refused, none failed, and latency was back under the goal 13 seconds after the load dropped.
- **Is there a real GPU?** No. The "GPU" server is emulated: more CPU and a 4× speed factor on ML jobs.
- **Is this really four laptops?** Not yet: it is the same software and the same network calls, rehearsed on one machine.
