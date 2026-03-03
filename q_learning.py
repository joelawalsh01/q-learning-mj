"""Tabular Q-learning agent for Gymnasium's Taxi-v3."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np


@dataclass
class HyperParams:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.9995
    epsilon_min: float = 0.01
    n_episodes: int = 10_000
    eval_episodes: int = 100
    seed: int = 42


def train(hp: HyperParams) -> tuple[np.ndarray, dict]:
    """Train a tabular Q-learning agent on Taxi-v3.

    Returns the Q-table and a training log dict with per-episode
    rewards, steps, and epsilon values.
    """
    env = gym.make("Taxi-v3")
    rng = np.random.default_rng(hp.seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    rewards_log: list[float] = []
    steps_log: list[int] = []
    epsilon_log: list[float] = []
    epsilon = hp.epsilon

    for episode in range(hp.n_episodes):
        state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        total_reward = 0.0
        steps = 0

        while True:
            # Epsilon-greedy action selection
            if rng.random() < epsilon:
                action = int(rng.integers(0, n_actions))
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)

            # TD target: 0 future value if episode ended via termination
            td_target = reward + hp.gamma * np.max(q_table[next_state]) * (
                not terminated
            )
            q_table[state, action] += hp.alpha * (td_target - q_table[state, action])

            state = next_state
            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        # Multiplicative epsilon decay
        epsilon = max(hp.epsilon_min, epsilon * hp.epsilon_decay)

        rewards_log.append(total_reward)
        steps_log.append(steps)
        epsilon_log.append(epsilon)

    env.close()

    training_log = {
        "rewards": np.array(rewards_log),
        "steps": np.array(steps_log),
        "epsilons": np.array(epsilon_log),
    }
    return q_table, training_log


def evaluate(
    q_table: np.ndarray, hp: HyperParams
) -> dict[str, float]:
    """Evaluate the greedy policy over multiple episodes."""
    env = gym.make("Taxi-v3")
    rng = np.random.default_rng(hp.seed + 1000)

    rewards: list[float] = []
    steps: list[int] = []
    successes: list[bool] = []

    for _ in range(hp.eval_episodes):
        state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        total_reward = 0.0
        ep_steps = 0

        while True:
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            ep_steps += 1
            if terminated or truncated:
                successes.append(terminated and reward >= 0)
                break

        rewards.append(total_reward)
        steps.append(ep_steps)

    env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps)),
        "std_steps": float(np.std(steps)),
        "success_rate": float(np.mean(successes)),
        "eval_episodes": hp.eval_episodes,
    }


def save_results(
    q_table: np.ndarray,
    training_log: dict,
    eval_stats: dict,
    hp: HyperParams,
    results_dir: Path = Path("results"),
) -> None:
    """Persist Q-table, training log, and evaluation stats to disk."""
    results_dir.mkdir(parents=True, exist_ok=True)

    np.save(results_dir / "q_table.npy", q_table)
    np.savez(
        results_dir / "training_log.npz",
        rewards=training_log["rewards"],
        steps=training_log["steps"],
        epsilons=training_log["epsilons"],
    )

    eval_stats["hyperparams"] = asdict(hp)
    with open(results_dir / "eval_stats.json", "w") as f:
        json.dump(eval_stats, f, indent=2)


if __name__ == "__main__":
    hp = HyperParams()
    print(f"Training Q-learning on Taxi-v3 for {hp.n_episodes} episodes...")
    q_table, log = train(hp)
    print("Evaluating greedy policy...")
    stats = evaluate(q_table, hp)
    save_results(q_table, log, stats, hp)
    print(f"Mean reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"Mean steps:  {stats['mean_steps']:.1f} ± {stats['std_steps']:.1f}")
    print(f"Success rate: {stats['success_rate']:.1%}")
