# ============================================================
#  algorithms.py  –  Q-Learning & DQN Agents
# ============================================================
"""
Two agents:
  1. QLearningAgent  – tabular Q-learning over discretised state
  2. DQNAgent        – Duelling Double DQN with experience replay,
                       soft-update target net, Huber loss
"""

import os
import pickle
import random
import collections
from typing import Deque

import numpy as np

# ── Torch import with clear error message ─────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import *


# ══════════════════════════════════════════════════════════════
#  1. TABULAR Q-LEARNING
# ══════════════════════════════════════════════════════════════

class QLearningAgent:
    _BINS = [12, 16, 2, 12, 16, 12, 16, 2, 2, 2, 2, 5]

    def __init__(self):
        self.q_table   = {}
        self.epsilon   = QL_EPSILON_START
        self.alpha     = QL_ALPHA
        self.gamma     = QL_GAMMA
        self.n_updates = 0

    def _discretise(self, state):
        disc = []
        for i, val in enumerate(state):
            b   = self._BINS[i]
            idx = int(np.clip(val * b, 0, b - 1))
            disc.append(idx)
        return tuple(disc)

    def _get_q(self, s):
        if s not in self.q_table:
            self.q_table[s] = np.zeros(NUM_ACTIONS, dtype=np.float32)
        return self.q_table[s]

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, NUM_ACTIONS - 1)
        s = self._discretise(state)
        return int(np.argmax(self._get_q(s)))

    def update(self, state, action, reward, next_state, done):
        s  = self._discretise(state)
        ns = self._discretise(next_state)
        q_s  = self._get_q(s)
        q_ns = self._get_q(ns)
        target = reward + (0.0 if done else self.gamma * np.max(q_ns))
        q_s[action] += self.alpha * (target - q_s[action])
        self.n_updates += 1

    def decay_epsilon(self):
        self.epsilon = max(QL_EPSILON_MIN, self.epsilon * QL_EPSILON_DECAY)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)
        print(f"[QL] Saved Q-table ({len(self.q_table)} states) → {path}")

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data["epsilon"]
        print(f"[QL] Loaded Q-table ({len(self.q_table)} states) ← {path}")

    def get_info(self):
        return {
            "type":      "Q-Learning",
            "epsilon":   round(self.epsilon, 4),
            "q_states":  len(self.q_table),
            "n_updates": self.n_updates,
        }


# ══════════════════════════════════════════════════════════════
#  2. DQN  –  Neural Network
# ══════════════════════════════════════════════════════════════

def _require_torch():
    if not TORCH_AVAILABLE:
        print("\n" + "="*60)
        print("  ERROR: PyTorch is not installed!")
        print("  Install it with:")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("="*60 + "\n")
        raise ImportError("torch not installed")


class DQNetwork(nn.Module if TORCH_AVAILABLE else object):
    """Duelling DQN: shared backbone → Value stream + Advantage stream."""

    def __init__(self, state_size, action_size, hidden=None):
        if not TORCH_AVAILABLE:
            _require_torch()
        super().__init__()
        hidden = hidden or DQN_HIDDEN_LAYERS

        layers = []
        in_dim = state_size
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.backbone = nn.Sequential(*layers)

        self.value_head     = nn.Linear(in_dim, 1)
        self.advantage_head = nn.Linear(in_dim, action_size)

    def forward(self, x):
        feat = self.backbone(x)
        V    = self.value_head(feat)
        A    = self.advantage_head(feat)
        return V + A - A.mean(dim=1, keepdim=True)


# ── Replay Buffer ──────────────────────────────────────────────
Transition = collections.namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"])


class ReplayBuffer:
    def __init__(self, capacity=DQN_REPLAY_BUFFER):
        self.buffer: Deque = collections.deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (np.array(s,  dtype=np.float32),
                np.array(a,  dtype=np.int64),
                np.array(r,  dtype=np.float32),
                np.array(ns, dtype=np.float32),
                np.array(d,  dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


# ══════════════════════════════════════════════════════════════
#  3. DQN AGENT
# ══════════════════════════════════════════════════════════════

class DQNAgent:
    """
    Duelling Double DQN with:
      • Experience replay (30k buffer)
      • Soft-update target network (Polyak τ=0.005)
      • ε-greedy exploration with exponential decay
      • Huber loss (smooth L1)
      • Gradient clipping (norm ≤ 10)
    """

    def __init__(self, state_size=STATE_SIZE, action_size=NUM_ACTIONS):
        _require_torch()
        self.state_size  = state_size
        self.action_size = action_size
        self.epsilon     = DQN_EPSILON_START
        self.gamma       = DQN_GAMMA
        self.batch_size  = DQN_BATCH_SIZE
        self.n_updates   = 0

        self.device = torch.device("cpu")   # CPU always works; GPU auto if available
        if torch.cuda.is_available():
            self.device = torch.device("cuda")

        self.policy_net = DQNetwork(state_size, action_size).to(self.device)
        self.target_net = DQNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=DQN_LR)
        self.replay    = ReplayBuffer()
        self.losses    = []

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        with torch.no_grad():
            t = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            q = self.policy_net(t)
        return int(q.argmax(dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def update(self):
        if len(self.replay) < DQN_MIN_REPLAY:
            return None

        s, a, r, ns, d = self.replay.sample(self.batch_size)
        s  = torch.tensor(s,  device=self.device)
        a  = torch.tensor(a,  device=self.device)
        r  = torch.tensor(r,  device=self.device)
        ns = torch.tensor(ns, device=self.device)
        d  = torch.tensor(d,  device=self.device)

        q_values = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(ns).argmax(1)
            q_next       = self.target_net(ns).gather(
                               1, next_actions.unsqueeze(1)).squeeze(1)
            target       = r + self.gamma * q_next * (1 - d)

        loss = F.smooth_l1_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # Soft-update target network
        tau = DQN_TAU
        for p, tp in zip(self.policy_net.parameters(),
                         self.target_net.parameters()):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

        self.n_updates += 1
        loss_val = loss.item()
        self.losses.append(loss_val)
        return loss_val

    def decay_epsilon(self):
        self.epsilon = max(DQN_EPSILON_MIN, self.epsilon * DQN_EPSILON_DECAY)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state":   self.optimizer.state_dict(),
            "epsilon":           self.epsilon,
            "n_updates":         self.n_updates,
        }, path)
        print(f"[DQN] Model saved → {path}")

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.epsilon   = ckpt["epsilon"]
        self.n_updates = ckpt["n_updates"]
        print(f"[DQN] Model loaded ← {path}  (ε={self.epsilon:.3f})")

    def get_info(self):
        avg_loss = float(np.mean(self.losses[-100:])) if self.losses else 0.0
        return {
            "type":      "DQN",
            "epsilon":   round(self.epsilon, 4),
            "replay":    len(self.replay),
            "n_updates": self.n_updates,
            "avg_loss":  round(avg_loss, 5),
            "device":    str(self.device),
        }
