# ============================================================
#  main.py  –  Entry Point for Autonomous Delivery Robot
# ============================================================
"""
Modes:
  python main.py --mode train   --agent dqn       --episodes 3000
  python main.py --mode train   --agent qlearning  --episodes 2000
  python main.py --mode demo    --agent dqn        --model models/dqn_best.pt
  python main.py --mode demo    --agent qlearning  --model models/qlearning_best.pkl
  python main.py --mode random
  python main.py --mode plot    --agent dqn
  python main.py --mode benchmark

Options:
  --speed 1-10   demo playback speed (1=slow, 10=fast)  default=5
  --no-render    headless training (no Pygame window)
"""

import os
import sys
import time
import argparse
import numpy as np

from config import *
from environment import GridWarehouse


# ──────────────────────────────────────────────────────────────
#  Check torch before DQN is used
# ──────────────────────────────────────────────────────────────
def _check_torch():
    try:
        import torch
        return True
    except ImportError:
        print("\n" + "="*60)
        print("  PyTorch is NOT installed.")
        print("  Install it first:")
        print()
        print("    pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print()
        print("  Then re-run your command.")
        print("="*60 + "\n")
        return False


# ──────────────────────────────────────────────────────────────
#  Demo
# ──────────────────────────────────────────────────────────────
def run_demo(agent_type, model_path, speed=5):
    try:
        import pygame
        from visualization import Renderer
    except ImportError:
        print("[Error] pygame not installed. Run:  pip install pygame")
        sys.exit(1)

    from algorithms import QLearningAgent, DQNAgent

    env = GridWarehouse(seed=SEED)
    if agent_type == "qlearning":
        agent = QLearningAgent()
    else:
        if not _check_torch():
            sys.exit(1)
        agent = DQNAgent(env.get_state_size(), env.get_num_actions())

    if model_path and os.path.exists(model_path):
        agent.load(model_path)
        agent.epsilon = 0.02
        print(f"[Demo] Loaded model from {model_path}")
    else:
        print(f"[Demo] ⚠  No model found at '{model_path}'.")
        print(f"[Demo]    Train first:  python main.py --mode train --agent {agent_type}")
        print(f"[Demo]    Running with untrained agent for now…\n")

    renderer  = Renderer(env, agent)
    delay_ms  = max(0, int((11 - speed) * 30))
    episode   = 0

    while True:
        state   = env.reset()
        done    = False
        episode += 1
        print(f"\n── Demo Episode {episode} ──")

        while not done:
            if not renderer.handle_events():
                renderer.quit()
                return

            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)

            if env.anim_event:
                renderer.trigger_animation(env.anim_event[0])

            renderer.render()

            if delay_ms > 0:
                pygame.time.delay(delay_ms)

        print(f"   Reward={env.total_reward:.1f}  "
              f"Deliveries={info['deliveries']}  "
              f"Collisions={info['collisions']}  "
              f"Steps={info['steps']}")


# ──────────────────────────────────────────────────────────────
#  Random agent
# ──────────────────────────────────────────────────────────────
def run_random(n_episodes=999):
    try:
        import pygame
        from visualization import Renderer
    except ImportError:
        print("[Error] pygame not installed.")
        sys.exit(1)

    class RandomAgent:
        epsilon = 1.0
        def select_action(self, state, training=True):
            return np.random.randint(0, NUM_ACTIONS)
        def get_info(self):
            return {"type": "Random", "epsilon": 1.0}

    env      = GridWarehouse(seed=SEED)
    agent    = RandomAgent()
    renderer = Renderer(env, agent)

    for ep in range(1, n_episodes + 1):
        state = env.reset()
        done  = False
        while not done:
            if not renderer.handle_events():
                renderer.quit()
                return
            action = agent.select_action(state)
            state, _, done, _ = env.step(action)
            if env.anim_event:
                renderer.trigger_animation(env.anim_event[0])
            renderer.render()
        print(f"Ep {ep}: reward={env.total_reward:.1f}  deliveries={env.deliveries}")

    renderer.quit()


# ──────────────────────────────────────────────────────────────
#  Training
# ──────────────────────────────────────────────────────────────
def run_training(agent_type, n_episodes, resume, render):
    if agent_type == "dqn" and not _check_torch():
        sys.exit(1)

    if render:
        _train_with_render(agent_type, n_episodes, resume)
    else:
        from training import train
        train(agent_type=agent_type, n_episodes=n_episodes, resume=resume)


def _train_with_render(agent_type, n_episodes, resume):
    try:
        import pygame
        from visualization import Renderer
    except ImportError:
        print("[Warning] pygame not found; using headless training.")
        from training import train
        train(agent_type=agent_type, n_episodes=n_episodes, resume=resume)
        return

    from training import MetricsLogger, evaluate
    from algorithms import QLearningAgent, DQNAgent

    env    = GridWarehouse(seed=SEED)
    logger = MetricsLogger(agent_type)
    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(LOG_DIR,     exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if agent_type == "qlearning":
        agent = QLearningAgent()
    else:
        agent = DQNAgent(env.get_state_size(), env.get_num_actions())

    if resume and os.path.exists(resume):
        agent.load(resume)

    renderer     = Renderer(env, agent)
    RENDER_EVERY = 10      # show live window every 10 episodes
    best_eval    = -float("inf")

    for ep in range(1, n_episodes + 1):
        state     = env.reset()
        done      = False
        do_render = (ep % RENDER_EVERY == 0)
        ep_reward = 0.0

        while not done:
            if do_render:
                if not renderer.handle_events():
                    renderer.quit()
                    return
                if env.anim_event:
                    renderer.trigger_animation(env.anim_event[0])
                renderer.render()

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
        eps = agent.epsilon
        logger.log_episode(ep, ep_reward, info["deliveries"],
                           info["collisions"], info["steps"], eps)

        if ep % 100 == 0:
            print(f"  Ep {ep}/{n_episodes}  r={ep_reward:.1f}  "
                  f"deliv={info['deliveries']}  ε={eps:.3f}")
            sys.stdout.flush()

        if ep % EVAL_INTERVAL == 0:
            eval_r, eval_d = evaluate(agent, env)
            logger.log_eval(ep, eval_r, eval_d)
            if eval_r > best_eval:
                best_eval = eval_r
                ext = "pkl" if agent_type == "qlearning" else "pt"
                agent.save(os.path.join(MODEL_DIR, f"{agent_type}_best.{ext}"))
                print(f"  ★ New best eval reward: {eval_r:.1f}  deliveries={eval_d:.2f}")

        if ep % SAVE_INTERVAL == 0:
            ext = "pkl" if agent_type == "qlearning" else "pt"
            agent.save(os.path.join(MODEL_DIR, f"{agent_type}_ep{ep}.{ext}"))

    renderer.quit()
    ext = "pkl" if agent_type == "qlearning" else "pt"
    agent.save(os.path.join(MODEL_DIR, f"{agent_type}_final.{ext}"))
    logger.save(os.path.join(RESULTS_DIR, f"{agent_type}_metrics.json"))
    print("\n  Training complete.")


# ──────────────────────────────────────────────────────────────
#  Plot
# ──────────────────────────────────────────────────────────────
def run_plot(agent_type):
    import json
    from training import _plot_training, MetricsLogger
    path = os.path.join(RESULTS_DIR, f"{agent_type}_metrics.json")
    if not os.path.exists(path):
        print(f"[Error] No metrics at {path}. Train first.")
        return
    with open(path) as f:
        data = json.load(f)
    logger             = MetricsLogger(agent_type)
    logger.episodes    = data["train"]["episodes"]
    logger.rewards     = data["train"]["rewards"]
    logger.deliveries  = data["train"]["deliveries"]
    logger.collisions  = data["train"]["collisions"]
    logger.steps       = data["train"]["steps"]
    logger.epsilons    = data["train"]["epsilons"]
    logger.losses      = data["train"].get("losses", [])
    logger.eval_ep     = data["eval"]["episodes"]
    logger.eval_reward = data["eval"]["rewards"]
    logger.eval_deliv  = data["eval"]["deliveries"]
    _plot_training(logger, agent_type)


# ──────────────────────────────────────────────────────────────
#  Benchmark
# ──────────────────────────────────────────────────────────────
def run_benchmark():
    if not _check_torch():
        print("[Benchmark] Skipping DQN (torch not available). Running Q-Learning only.")
        agents_to_run = ["qlearning"]
    else:
        agents_to_run = ["qlearning", "dqn"]

    print("=" * 55)
    print("  BENCHMARK: Q-Learning  vs  DQN")
    print("=" * 55)
    BENCH_EP = 500
    from training import train, evaluate
    results  = {}

    for agent_type in agents_to_run:
        print(f"\n  Training {agent_type.upper()} for {BENCH_EP} episodes …")
        t0 = time.time()
        agent, _ = train(agent_type=agent_type, n_episodes=BENCH_EP)
        elapsed  = time.time() - t0
        env      = GridWarehouse(seed=SEED + 1)
        eval_r, eval_d = evaluate(agent, env, n_episodes=20)
        results[agent_type] = {
            "eval_reward":     round(eval_r, 2),
            "eval_deliveries": round(eval_d, 2),
            "train_time_s":    round(elapsed, 1),
        }

    print("\n  ── Benchmark Results ──")
    for at, res in results.items():
        print(f"  {at.upper():12s}  "
              f"reward={res['eval_reward']:7.2f}  "
              f"deliveries={res['eval_deliveries']:.2f}  "
              f"time={res['train_time_s']}s")


# ──────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Delivery Robot — RL",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train  --agent dqn  --episodes 3000
  python main.py --mode demo   --agent dqn  --model models/dqn_best.pt
  python main.py --mode random
  python main.py --mode plot   --agent dqn
  python main.py --mode benchmark
""")
    parser.add_argument("--mode",      type=str, default="demo",
        choices=["train","demo","random","plot","benchmark"])
    parser.add_argument("--agent",     type=str, default="dqn",
        choices=["qlearning","dqn"])
    parser.add_argument("--episodes",  type=int, default=TRAIN_EPISODES)
    parser.add_argument("--model",     type=str, default=None)
    parser.add_argument("--resume",    type=str, default=None)
    parser.add_argument("--speed",     type=int, default=5,
        choices=range(1,11))
    parser.add_argument("--no-render", action="store_true")

    args = parser.parse_args()

    if args.mode == "train":
        run_training(args.agent, args.episodes, args.resume,
                     render=not args.no_render)

    elif args.mode == "demo":
        model = args.model
        if model is None:
            ext   = "pkl" if args.agent == "qlearning" else "pt"
            model = os.path.join(MODEL_DIR, f"{args.agent}_best.{ext}")
        run_demo(args.agent, model, speed=args.speed)

    elif args.mode == "random":
        run_random()

    elif args.mode == "plot":
        run_plot(args.agent)

    elif args.mode == "benchmark":
        run_benchmark()


if __name__ == "__main__":
    main()
