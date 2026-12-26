"""
G064 - Milestone 11: run a trained agent as plain numpy, about 30x faster than SB3's predict().

Why: in joint training one agent learns while the OTHER agent (frozen) acts inside the simulator.
The frozen dispatcher decides for every task (~2,000 per episode, ~3,000 episodes), so the
~0.3 ms that model.predict() needs per call would add half an hour. A trained network is just a
few matrix multiplications, so we copy its weights into numpy arrays once and multiply ourselves.

  DQN  (dispatch):  obs -> Linear -> ReLU -> Linear -> ReLU -> Linear -> 4 Q-values -> argmax
  PPO  (scaling):   obs -> Linear -> Tanh -> Linear -> Tanh -> Linear -> 12 logits
                    -> 4 groups of 3 (one group per pool) -> argmax in each group

export_* checks itself against SB3 on 500 random inputs and stops if any answer differs.
"""

import json
import numpy as np

import scaling
from scheduling import SERVER_IDS, make_obs, shield


# ---------- BLOCK 0: which model files are live (live_models.json) ----------
def read_models(path):
    # paths are written with forward slashes, which work on Windows, Linux and Mac; files written by
    # older versions on Windows have backslashes, so both are accepted
    with open(path) as f:
        models = json.load(f)
    return {k: v.replace("\\", "/") if isinstance(v, str) else v for k, v in models.items()}


# ---------- BLOCK 1: copy the layers of a network into numpy ----------
def layers_of(modules):
    # modules: torch layers in order. Returns [[W, b, activation], ...] as numpy
    import torch
    layers = []
    for m in modules:
        if isinstance(m, torch.nn.Linear):
            # .copy(): without it the numpy array shares memory with the network, and a model that
            # keeps training would silently change the "frozen" copy too
            layers.append([m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy(), None])
        elif isinstance(m, torch.nn.ReLU):
            layers[-1][2] = "relu"
        elif isinstance(m, torch.nn.Tanh):
            layers[-1][2] = "tanh"
    return layers


def forward(layers, x):
    for W, b, act in layers:
        x = W @ x + b
        if act == "relu":
            x = np.maximum(x, 0.0)
        elif act == "tanh":
            x = np.tanh(x)
    return x


# ---------- BLOCK 2: DQN dispatcher ----------
def dqn_layers(model):
    # from a DQN model in memory (e.g. one that is training right now)
    return layers_of(list(model.q_net.q_net))


def export_dqn(path):
    from stable_baselines3 import DQN
    model = DQN.load(path, device="cpu")
    layers = dqn_layers(model)
    rng = np.random.default_rng(0)
    for _ in range(500):                                       # self-check against SB3
        x = rng.uniform(0, 1, size=model.observation_space.shape).astype(np.float32)
        if int(np.argmax(forward(layers, x))) != int(model.predict(x, deterministic=True)[0]):
            raise RuntimeError(f"numpy copy of {path} does not match SB3")
    return layers


def export_ppo_dispatch(path):
    # a dispatcher trained with PPO: 4 scores instead of 4 Q-values, used in exactly the same way
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")
    layers = ppo_layers(model)
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.uniform(0, 1, size=model.observation_space.shape).astype(np.float32)
        if int(np.argmax(forward(layers, x))) != int(model.predict(x, deterministic=True)[0]):
            raise RuntimeError(f"numpy copy of {path} does not match SB3")
    return layers


def is_ppo_dispatcher(path):
    return path.split("/")[-1].startswith("ppo_dispatch")


def export_dispatcher(path):
    # a dispatcher file of either kind: ppo_dispatch*.zip is PPO, everything else is a DQN
    return export_ppo_dispatch(path) if is_ppo_dispatcher(path) else export_dqn(path)


def dispatch_policy(layers):
    # the same steps as scheduling.policy_dqn: observation -> best Q-value -> safety shield
    def policy(task, view, memory):
        q = forward(layers, make_obs(task, view))
        return shield(task, view, SERVER_IDS[int(np.argmax(q))], memory)
    return policy


# ---------- BLOCK 3: PPO scaler ----------
def ppo_layers(model):
    p = model.policy
    return layers_of(list(p.mlp_extractor.policy_net) + [p.action_net])


def export_ppo(path):
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")
    layers = ppo_layers(model)
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.uniform(-1, 1, size=model.observation_space.shape).astype(np.float32)
        if list(ppo_action(layers, x)) != [int(a) for a in model.predict(x, deterministic=True)[0]]:
            raise RuntimeError(f"numpy copy of {path} does not match SB3")
    return layers


def ppo_action(layers, x):
    logits = forward(layers, x)
    return [int(np.argmax(logits[3 * i:3 * i + 3])) for i in range(len(scaling.POOLS))]


def scaler_policy(layers):
    # the same steps as scaling.scaler_rl: features -> action per pool -> replicas wanted
    def scaler(obs, memory):
        return scaling.action_to_want(obs, ppo_action(layers, scaling.scaler_features(obs, memory)))
    return scaler
