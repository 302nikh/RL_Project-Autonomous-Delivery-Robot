# ============================================================
#  analysis.py  –  Post-Training Analysis & Comparison Plots
# ============================================================
"""
Generates publication-quality figures from saved training metrics.

Usage:
  python analysis.py                      # loads both agents if available
  python analysis.py --agent dqn
  python analysis.py --agent qlearning

Output PNGs are saved to  results/
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import RESULTS_DIR


# ──────────────────────────────────────────────
#  Utility
# ──────────────────────────────────────────────
def rolling(arr, n=50):
    out = []
    for i in range(len(arr)):
        out.append(float(np.mean(arr[max(0, i-n+1):i+1])))
    return out


def load_metrics(agent_type):
    path = os.path.join(RESULTS_DIR, f"{agent_type}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


COLORS = {
    "dqn":       "#1f77b4",
    "qlearning": "#ff7f0e",
}


# ──────────────────────────────────────────────
#  Single-agent detailed report
# ──────────────────────────────────────────────
def plot_single(data: dict, agent_type: str):
    train = data["train"]
    eval_ = data["eval"]
    color = COLORS.get(agent_type, "steelblue")
    label = "DQN" if agent_type == "dqn" else "Q-Learning (Tabular)"

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#1a1a2e")
    gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    def ax_style(ax, title, xlabel, ylabel):
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=9)
        ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=9)
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(True, color="#333355", alpha=0.5)

    eps = train["episodes"]

    # ── 1. Reward ───────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(eps, train["rewards"], alpha=0.15, color=color)
    ax1.plot(eps, rolling(train["rewards"], 50), color=color,
             linewidth=2, label="Rolling-50 avg")
    if eval_["episodes"]:
        ax1.plot(eval_["episodes"], eval_["rewards"], "o-",
                 color="#f39c12", linewidth=1.8, markersize=5, label="Eval avg")
    ax_style(ax1, f"Episode Reward — {label}", "Episode", "Reward")
    ax1.legend(facecolor="#16213e", labelcolor="white", fontsize=8)

    # ── 2. Deliveries ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(eps, rolling(train["deliveries"], 50),
             color="#2ecc71", linewidth=2)
    ax_style(ax2, "Deliveries (rolling-50)", "Episode", "Deliveries / ep")

    # ── 3. Epsilon ──────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(eps, train["epsilons"], color="#9b59b6", linewidth=1.5)
    ax_style(ax3, "Exploration Rate (ε)", "Episode", "ε")

    # ── 4. Collisions ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(eps, rolling(train["collisions"], 50),
             color="#e74c3c", linewidth=2)
    ax_style(ax4, "Collisions (rolling-50)", "Episode", "Collisions / ep")

    # ── 5. Steps ────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(eps, rolling(train["steps"], 50),
             color="#3498db", linewidth=2)
    ax_style(ax5, "Steps per Episode (rolling-50)", "Episode", "Steps")

    # ── 6. Loss (DQN) / Q-table size (QL) ──────────────
    ax6 = fig.add_subplot(gs[2, :2])
    if agent_type == "dqn" and train.get("losses"):
        steps = list(range(len(train["losses"])))
        ax6.plot(steps, train["losses"], alpha=0.15, color="#e67e22")
        ax6.plot(steps, rolling(train["losses"], 200),
                 color="#e67e22", linewidth=2)
        ax_style(ax6, "DQN Training Loss (Huber)", "Update Step", "Loss")
    else:
        ax6.text(0.5, 0.5, "Loss data not available\n(Q-Learning uses tabular updates)",
                 ha="center", va="center", color="white", transform=ax6.transAxes, fontsize=10)
        ax_style(ax6, "Loss / Training Info", "", "")

    # ── 7. Summary Stats ────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.set_facecolor("#16213e")
    ax7.axis("off")
    stats = [
        ("Agent",          label),
        ("Episodes",       str(len(eps))),
        ("Elapsed",        f"{data.get('elapsed_s', '?')}s"),
        ("Final ε",        f"{train['epsilons'][-1]:.4f}"),
        ("Avg Reward",     f"{np.mean(train['rewards'][-100:]):.1f}"),
        ("Avg Deliveries", f"{np.mean(train['deliveries'][-100:]):.2f}"),
        ("Avg Collisions", f"{np.mean(train['collisions'][-100:]):.2f}"),
        ("Avg Steps",      f"{np.mean(train['steps'][-100:]):.1f}"),
    ]
    for i, (k, v) in enumerate(stats):
        ax7.text(0.05, 0.92 - i * 0.11, f"{k}:", color="#aaaaaa",
                 transform=ax7.transAxes, fontsize=9, va="top")
        ax7.text(0.55, 0.92 - i * 0.11, v, color="white",
                 transform=ax7.transAxes, fontsize=9, va="top", fontweight="bold")
    ax7.set_title("Summary (last 100 eps)", color="white",
                  fontsize=10, fontweight="bold", pad=8)

    fig.suptitle(f"Training Analysis  ·  {label}",
                 color="white", fontsize=14, fontweight="bold", y=0.99)

    out = os.path.join(RESULTS_DIR, f"{agent_type}_analysis.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Analysis] Saved → {out}")


# ──────────────────────────────────────────────
#  Two-agent comparison
# ──────────────────────────────────────────────
def plot_comparison(ql_data: dict, dqn_data: dict):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.patch.set_facecolor("#1a1a2e")

    agents = [("qlearning", ql_data, "#ff7f0e", "Q-Learning"),
              ("dqn",       dqn_data, "#1f77b4", "DQN")]

    def ax_style(ax, title, xlabel, ylabel):
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=9)
        ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=9)
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(True, color="#333355", alpha=0.5)

    titles = [
        ("Rolling Reward", "Episode", "Reward"),
        ("Rolling Deliveries", "Episode", "Deliveries"),
        ("Rolling Collisions", "Episode", "Collisions"),
        ("Exploration Rate ε", "Episode", "ε"),
        ("Eval Reward", "Episode", "Avg Reward"),
        ("Eval Deliveries", "Episode", "Avg Deliveries"),
    ]

    metrics_map = [
        ("rewards",     True),
        ("deliveries",  True),
        ("collisions",  True),
        ("epsilons",    False),
        None,           # eval reward
        None,           # eval deliveries
    ]

    patches = [mpatches.Patch(color=c, label=l) for _, _, c, l in agents]

    for idx, (ax_row, ax_col) in enumerate([(0,0),(0,1),(0,2),(1,0),(1,1),(1,2)]):
        ax = axes[ax_row][ax_col]
        t, xl, yl = titles[idx]
        ax_style(ax, t, xl, yl)

        for at, data, color, label in agents:
            if data is None:
                continue
            tr  = data["train"]
            ev  = data["eval"]
            eps = tr["episodes"]
            if idx < 4:
                key, smooth = metrics_map[idx]
                vals = tr[key]
                ax.plot(eps, rolling(vals, 50) if smooth else vals,
                        color=color, linewidth=2, label=label)
            elif idx == 4:
                if ev["episodes"]:
                    ax.plot(ev["episodes"], ev["rewards"],
                            "o-", color=color, linewidth=2, markersize=5, label=label)
            else:
                if ev["episodes"]:
                    ax.plot(ev["episodes"], ev["deliveries"],
                            "o-", color=color, linewidth=2, markersize=5, label=label)

        ax.legend(handles=patches, facecolor="#16213e", labelcolor="white", fontsize=8)

    fig.suptitle("Q-Learning  vs  DQN — Head-to-Head Comparison",
                 color="white", fontsize=14, fontweight="bold")
    out = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Analysis] Comparison saved → {out}")


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-training analysis plots")
    parser.add_argument("--agent", type=str, default="both",
                        choices=["qlearning", "dqn", "both"])
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.agent in ("qlearning", "both"):
        d = load_metrics("qlearning")
        if d:
            plot_single(d, "qlearning")
        else:
            print("[Analysis] No Q-Learning metrics found. Train first.")

    if args.agent in ("dqn", "both"):
        d = load_metrics("dqn")
        if d:
            plot_single(d, "dqn")
        else:
            print("[Analysis] No DQN metrics found. Train first.")

    if args.agent == "both":
        ql  = load_metrics("qlearning")
        dqn = load_metrics("dqn")
        if ql and dqn:
            plot_comparison(ql, dqn)
        else:
            print("[Analysis] Need both agents trained for comparison plot.")
