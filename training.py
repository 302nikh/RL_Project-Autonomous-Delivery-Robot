# ============================================================
#  training.py  –  Training Loop, Evaluation & Metrics Logger
# ============================================================
"""
Usage:
  python training.py --agent qlearning --episodes 2000
  python training.py --agent dqn       --episodes 3000
  python training.py --agent dqn       --episodes 3000 --resume models/dqn_ep1000.pt
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from collections import deque

from config import *
from environment import GridWarehouse
from algorithms import QLearningAgent, DQNAgent


# ──────────────────────────────────────────────
#  Metric Logger
# ──────────────────────────────────────────────
class MetricsLogger:
    def __init__(self, agent_type: str):
        self.agent_type   = agent_type
        self.episodes     = []
        self.rewards      = []
        self.deliveries   = []
        self.collisions   = []
        self.steps        = []
        self.epsilons     = []
        self.eval_ep      = []
        self.eval_reward  = []
        self.eval_deliv   = []
        self.losses       = []
        self._t_start     = time.time()

    def log_episode(self, ep, reward, deliveries, collisions, steps, epsilon):
        self.episodes.append(ep)
        self.rewards.append(reward)
        self.deliveries.append(deliveries)
        self.collisions.append(collisions)
        self.steps.append(steps)
        self.epsilons.append(epsilon)

    def log_eval(self, ep, avg_reward, avg_deliveries):
        self.eval_ep.append(ep)
        self.eval_reward.append(avg_reward)
        self.eval_deliv.append(avg_deliveries)

    def log_loss(self, loss):
        if loss is not None:
            self.losses.append(float(loss))

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "agent_type": self.agent_type,
            "elapsed_s":  round(time.time() - self._t_start, 1),
            "train": {
                "episodes":   self.episodes,
                "rewards":    [round(r, 2) for r in self.rewards],
                "deliveries": self.deliveries,
                "collisions": self.collisions,
                "steps":      self.steps,
                "epsilons":   [round(e, 4) for e in self.epsilons],
                "losses":     [round(l, 6) for l in self.losses],
            },
            "eval": {
                "episodes":   self.eval_ep,
                "rewards":    [round(r, 2) for r in self.eval_reward],
                "deliveries": [round(d, 2) for d in self.eval_deliv],
            },
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n[Logger] Metrics saved → {path}")

    def rolling_avg(self, values, n=50):
        if not values:
            return 0.0
        return float(np.mean(values[-n:]))


# ──────────────────────────────────────────────
#  Evaluate (greedy, no exploration)
# ──────────────────────────────────────────────
def evaluate(agent, env, n_episodes=EVAL_EPISODES):
    total_rewards    = []
    total_deliveries = []
    for _ in range(n_episodes):
        state = env.reset()
        done  = False
        ep_r  = 0.0
        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            ep_r += reward
        total_rewards.append(ep_r)
        total_deliveries.append(info["deliveries"])
    return float(np.mean(total_rewards)), float(np.mean(total_deliveries))


# ──────────────────────────────────────────────
#  Training Loop
# ──────────────────────────────────────────────
def train(agent_type="dqn", n_episodes=TRAIN_EPISODES, resume=None):
    print("=" * 60)
    print(f"  Autonomous Delivery Robot — RL Training")
    print(f"  Agent   : {agent_type.upper()}")
    print(f"  Episodes: {n_episodes}")
    print("=" * 60)

    env    = GridWarehouse(seed=SEED)
    logger = MetricsLogger(agent_type)

    if agent_type == "qlearning":
        agent = QLearningAgent()
        if resume and os.path.exists(resume):
            agent.load(resume)
    else:
        agent = DQNAgent(env.get_state_size(), env.get_num_actions())
        if resume and os.path.exists(resume):
            agent.load(resume)

    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    recent_rewards    = deque(maxlen=100)
    recent_deliveries = deque(maxlen=100)
    best_eval_reward  = -float("inf")

    for ep in range(1, n_episodes + 1):
        state     = env.reset()
        done      = False
        ep_reward = 0.0

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            ep_reward += reward

            if agent_type == "qlearning":
                agent.update(state, action, reward, next_state, done)
            else:
                agent.store(state, action, reward, next_state, done)
                loss = agent.update()
                logger.log_loss(loss)

            state = next_state

        agent.decay_epsilon()
        recent_rewards.append(ep_reward)
        recent_deliveries.append(info["deliveries"])

        eps = agent.epsilon
        logger.log_episode(ep, ep_reward, info["deliveries"],
                           info["collisions"], info["steps"], eps)

        if ep % 50 == 0 or ep == 1:
            avg_r = np.mean(recent_rewards)
            avg_d = np.mean(recent_deliveries)
            agent_info = agent.get_info()
            extra = ""
            if agent_type == "dqn":
                extra = f"  loss={agent_info['avg_loss']:.4f}  replay={agent_info['replay']}"
            print(f"  Ep {ep:4d}/{n_episodes}  "
                  f"r={ep_reward:8.1f}  avg100={avg_r:8.1f}  "
                  f"deliv={avg_d:.2f}  ε={eps:.3f}{extra}")
            sys.stdout.flush()

        # ── Evaluation ───────────────────────────────────
        if ep % EVAL_INTERVAL == 0:
            eval_r, eval_d = evaluate(agent, env)
            logger.log_eval(ep, eval_r, eval_d)
            marker = ""
            if eval_r > best_eval_reward:
                best_eval_reward = eval_r
                ext = "pkl" if agent_type == "qlearning" else "pt"
                p   = os.path.join(MODEL_DIR, f"{agent_type}_best.{ext}")
                agent.save(p)
                marker = "  ★ NEW BEST"
            print(f"\n  ── Eval @ ep {ep} ──  "
                  f"avg_reward={eval_r:.1f}  avg_deliveries={eval_d:.2f}{marker}\n")
            sys.stdout.flush()

        # ── Checkpoint ───────────────────────────────────
        if ep % SAVE_INTERVAL == 0:
            ext = "pkl" if agent_type == "qlearning" else "pt"
            p   = os.path.join(MODEL_DIR, f"{agent_type}_ep{ep}.{ext}")
            agent.save(p)

    ext = "pkl" if agent_type == "qlearning" else "pt"
    agent.save(os.path.join(MODEL_DIR, f"{agent_type}_final.{ext}"))
    metrics_path = os.path.join(RESULTS_DIR, f"{agent_type}_metrics.json")
    logger.save(metrics_path)

    try:
        _plot_training(logger, agent_type)
    except Exception as e:
        print(f"[Plot] Skipped: {e}")

    print("\n  Training complete.")
    return agent, logger


# ──────────────────────────────────────────────
#  Training Curve Plot
# ──────────────────────────────────────────────
def _rolling(arr, n=50):
    out = []
    for i in range(len(arr)):
        out.append(float(np.mean(arr[max(0, i-n+1):i+1])))
    return out


def _plot_training(logger, agent_type):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Training Metrics — {agent_type.upper()}", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(logger.episodes, logger.rewards, alpha=0.3, color="steelblue", label="Episode")
    ax.plot(logger.episodes, _rolling(logger.rewards), color="steelblue", linewidth=2, label="Rolling 50")
    if logger.eval_ep:
        ax.plot(logger.eval_ep, logger.eval_reward, "o-", color="darkorange", label="Eval avg")
    ax.set_xlabel("Episode"); ax.set_ylabel("Total Reward")
    ax.set_title("Episode Reward"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(logger.episodes, logger.deliveries, alpha=0.3, color="green")
    ax.plot(logger.episodes, _rolling(logger.deliveries), color="green", linewidth=2)
    ax.set_xlabel("Episode"); ax.set_ylabel("Deliveries")
    ax.set_title("Deliveries per Episode"); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(logger.episodes, logger.epsilons, color="purple")
    ax.set_xlabel("Episode"); ax.set_ylabel("ε (Epsilon)")
    ax.set_title("Exploration Rate"); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    if agent_type == "dqn" and logger.losses:
        steps = list(range(len(logger.losses)))
        ax.plot(steps, logger.losses, alpha=0.2, color="red")
        ax.plot(steps, _rolling(logger.losses, 200), color="red", linewidth=2)
        ax.set_xlabel("Update Step"); ax.set_ylabel("Loss")
        ax.set_title("DQN Training Loss")
    else:
        ax.plot(logger.episodes, logger.collisions, alpha=0.4, color="red")
        ax.plot(logger.episodes, _rolling(logger.collisions), color="red", linewidth=2)
        ax.set_xlabel("Episode"); ax.set_ylabel("Collisions")
        ax.set_title("Collisions per Episode")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"{agent_type}_training_curves.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved → {out_path}")


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent",    type=str, default="dqn",
                        choices=["qlearning", "dqn"])
    parser.add_argument("--episodes", type=int, default=TRAIN_EPISODES)
    parser.add_argument("--resume",   type=str, default=None)
    args = parser.parse_args()
    train(agent_type=args.agent, n_episodes=args.episodes, resume=args.resume)
