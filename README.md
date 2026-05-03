# 🤖 Autonomous Delivery Robot — Warehouse Navigation
### Reinforcement Learning Project Assessment

---

## 📌 Problem Statement

A delivery robot operates inside a grid-based warehouse, picking up packages and
delivering them to the correct drop-off zone while avoiding static shelves and
dynamic obstacles (other robots / workers).  
This is directly relevant to **e-commerce logistics** and **last-mile delivery automation**.

---

## 🏗️ Project Structure

```
autonomous_delivery_robot/
├── main.py             ← Entry point (train / demo / benchmark / plot)
├── config.py           ← All hyperparameters, colours, reward values
├── environment.py      ← GridWarehouse environment (state, actions, rewards)
├── algorithms.py       ← Q-Learning + Duelling Double DQN agents
├── training.py         ← Training loop, evaluation, metric logger
├── visualization.py    ← Pygame renderer (robot, shelves, HUD, particles)
├── analysis.py         ← Post-training matplotlib analysis plots
├── requirements.txt
├── models/             ← Saved checkpoints (created at runtime)
├── logs/               ← Training logs (created at runtime)
└── results/            ← Metrics JSON + PNG plots (created at runtime)
```

---

## ⚙️ Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

> **Python 3.10+** required.  
> GPU support is automatic if CUDA is available (DQN trains faster).

---

## 🚀 Quick Start

### Watch a random agent (no training needed)
```bash
python main.py --mode random
```

### Train DQN (recommended)
```bash
python main.py --mode train --agent dqn --episodes 3000
```

### Train Q-Learning
```bash
python main.py --mode train --agent qlearning --episodes 2000
```

### Watch trained agent (demo)
```bash
python main.py --mode demo --agent dqn --speed 6
```

### Generate analysis plots
```bash
python analysis.py                   # both agents
python analysis.py --agent dqn
```

### Benchmark both agents headlessly
```bash
python main.py --mode benchmark
```

### Resume training from checkpoint
```bash
python main.py --mode train --agent dqn --episodes 3000 --resume models/dqn_ep1000.pt
```

---

## 🌐 Environment

| Property | Value |
|---|---|
| Grid size | 12 × 16 cells |
| Cell size (pixels) | 60 |
| Static shelves | 18 tiles in two aisle banks |
| Delivery zones | 4 (A–D, in the four warehouse corners) |
| Packages alive | 3 (respawn after delivery) |
| Dynamic obstacles | 4 (bounce around, blocked by walls/shelves) |
| Max steps / episode | 300 |

### State Space (12-dimensional, normalised)
| Index | Feature |
|---|---|
| 0–1 | Robot (row, col) |
| 2 | Carrying flag (0/1) |
| 3–4 | Nearest package or assigned zone centre |
| 5–6 | Goal delivery zone centre |
| 7–10 | Obstacle sensors N/S/E/W (0/1) |
| 11 | Steps remaining (time pressure) |

### Action Space (6 discrete)
| ID | Action |
|---|---|
| 0 | Move Up |
| 1 | Move Down |
| 2 | Move Left |
| 3 | Move Right |
| 4 | Pick up package |
| 5 | Drop package |

### Reward Structure
| Event | Reward |
|---|---|
| Successful delivery | **+20** |
| Efficient delivery bonus (< 60 steps) | **+5** |
| Package pickup | **+5** |
| Per step | **−0.5** |
| Collision (wall / shelf / obstacle) | **−10** |
| Wrong drop (bad zone / open floor) | **−10** |
| Idle pickup/drop (nothing there) | **−2** |

---

## 🧠 Algorithms

### 1. Tabular Q-Learning
- Dictionary-based Q-table over discretised state
- ε-greedy exploration with exponential decay
- Configurable learning rate α, discount γ, bin resolution

### 2. Duelling Double DQN
- **Duelling architecture**: shared backbone → Value stream + Advantage stream
- **Double DQN**: action selected by policy net, evaluated by target net (reduces overestimation)
- **Experience Replay**: circular buffer of 20 000 transitions
- **Soft-update target network** (Polyak averaging, τ = 0.005)
- **Gradient clipping** (norm ≤ 10) for stability
- **Huber loss** (smooth L1) for robustness to outliers

---

## 🎮 Pygame Controls

| Key | Action |
|---|---|
| `ESC` or close window | Quit |

Speed during demo: `--speed 1` (very slow) → `--speed 10` (full speed)

---

## 📊 Output Files

After training:

```
models/
  dqn_best.pt             ← Best checkpoint (by eval reward)
  dqn_final.pt            ← Final checkpoint
  dqn_ep500.pt  ...       ← Periodic checkpoints

results/
  dqn_metrics.json        ← All episode/eval metrics
  dqn_analysis.png        ← Detailed 6-panel training plot
  comparison.png          ← Side-by-side QL vs DQN comparison
```

---

## 🔧 Hyperparameter Tuning

All parameters live in **`config.py`**. Key ones to experiment with:

```python
# DQN
DQN_LR            = 1e-3      # try 5e-4 for larger grids
DQN_HIDDEN_LAYERS = [128,128] # try [256,256] for harder maps
DQN_GAMMA         = 0.95      # try 0.99 for longer horizons
DQN_BATCH_SIZE    = 64        # try 128 for more stable gradients

# Exploration
DQN_EPSILON_DECAY = 0.997     # slower decay → more exploration
```

---

## 📈 Expected Performance

| Agent | Episodes | Avg Deliveries | Avg Reward |
|---|---|---|---|
| Random | — | ~0.1 | ~−80 |
| Q-Learning | 2 000 | ~0.8 | ~−10 |
| DQN | 3 000 | ~1.5–2.0 | ~10–25 |

---

## 🏆 Assessment Highlights

- ✅ Real-world motivated problem (warehouse logistics)
- ✅ Two RL algorithms implemented from scratch (no RL library)
- ✅ Duelling + Double DQN (state-of-the-art enhancements)
- ✅ Clean modular codebase (config / env / algo / train / vis / analysis)
- ✅ Full Pygame visualisation with HUD, glow effects, particle bursts
- ✅ Persistent training metrics + matplotlib analysis plots
- ✅ Dynamic obstacles for non-stationary environment complexity

---

*Built for RL Project Assessment — all algorithms implemented from first principles.*
