"""Generate figures and LaTeX stats table from Q-learning results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

RESULTS_DIR = Path("results")


def _smooth(values: np.ndarray, window: int = 100) -> np.ndarray:
    """Simple moving average."""
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_reward_curve(rewards: np.ndarray, out: Path) -> None:
    """Smoothed training reward per episode."""
    fig, ax = plt.subplots(figsize=(8, 4))
    smoothed = _smooth(rewards, window=100)
    ax.plot(smoothed, linewidth=0.8, color="steelblue")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (100-ep moving avg)")
    ax.set_title("Training Reward Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_steps_curve(steps: np.ndarray, out: Path) -> None:
    """Smoothed steps per episode."""
    fig, ax = plt.subplots(figsize=(8, 4))
    smoothed = _smooth(steps.astype(float), window=100)
    ax.plot(smoothed, linewidth=0.8, color="coral")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps (100-ep moving avg)")
    ax.set_title("Steps per Episode")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_epsilon_curve(epsilons: np.ndarray, out: Path) -> None:
    """Epsilon decay on log scale."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epsilons, linewidth=0.8, color="seagreen")
    ax.set_yscale("log")
    ax.set_xlabel("Episode")
    ax.set_ylabel(r"$\epsilon$ (log scale)")
    ax.set_title("Epsilon Decay Schedule")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_convergence(rewards: np.ndarray, out: Path) -> None:
    """Cumulative average and rolling mean."""
    fig, ax = plt.subplots(figsize=(8, 4))
    cumulative_avg = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
    rolling_mean = _smooth(rewards, window=500)
    ax.plot(cumulative_avg, linewidth=0.8, label="Cumulative average", color="steelblue")
    ax.plot(
        np.arange(499, len(rewards)),
        rolling_mean,
        linewidth=0.8,
        label="500-ep rolling mean",
        color="coral",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Reward")
    ax.set_title("Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_policy_heatmap(q_table: np.ndarray, out: Path) -> None:
    """5x5 grid showing greedy action and state value for passenger=4 (in taxi), dest=0.

    Taxi-v3 state encoding: (row, col, passenger, destination).
    Passenger=4 means passenger is in the taxi.
    Actions: 0=south, 1=north, 2=east, 3=west, 4=pickup, 5=dropoff.
    """
    action_arrows = {0: r"$\downarrow$", 1: r"$\uparrow$", 2: r"$\rightarrow$",
                     3: r"$\leftarrow$", 4: "P", 5: "D"}
    passenger, dest = 4, 0  # passenger in taxi, destination R(ed)

    values = np.zeros((5, 5))
    actions = np.empty((5, 5), dtype=object)

    env = __import__("gymnasium").make("Taxi-v3")
    for row in range(5):
        for col in range(5):
            state = env.unwrapped.encode(row, col, passenger, dest)
            values[row, col] = np.max(q_table[state])
            actions[row, col] = action_arrows[int(np.argmax(q_table[state]))]
    env.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        values, annot=actions, fmt="", cmap="YlOrRd",
        linewidths=1, linecolor="black", cbar_kws={"label": "State Value"},
        ax=ax,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Greedy Policy (passenger in taxi, dest=R)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def generate_stats_table(eval_stats: dict, out: Path) -> None:
    """Write a LaTeX tabular fragment for \\input inclusion."""
    hp = eval_stats.get("hyperparams", {})
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Value} \\",
        r"\midrule",
        rf"Mean Eval Reward & {eval_stats['mean_reward']:.2f} $\pm$ {eval_stats['std_reward']:.2f} \\",
        rf"Mean Steps & {eval_stats['mean_steps']:.1f} $\pm$ {eval_stats['std_steps']:.1f} \\",
        rf"Success Rate & {eval_stats['success_rate']:.1%} \\",
        rf"Eval Episodes & {eval_stats['eval_episodes']} \\",
        r"\midrule",
        rf"Training Episodes & {hp.get('n_episodes', 'N/A')} \\",
        rf"Learning Rate ($\alpha$) & {hp.get('alpha', 'N/A')} \\",
        rf"Discount ($\gamma$) & {hp.get('gamma', 'N/A')} \\",
        rf"$\epsilon$ Decay & {hp.get('epsilon_decay', 'N/A')} \\",
        rf"$\epsilon_{{min}}$ & {hp.get('epsilon_min', 'N/A')} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out.write_text("\n".join(lines))


def generate_all(results_dir: Path = RESULTS_DIR) -> None:
    """Generate all figures and the stats table."""
    log = np.load(results_dir / "training_log.npz")
    q_table = np.load(results_dir / "q_table.npy")
    with open(results_dir / "eval_stats.json") as f:
        eval_stats = json.load(f)

    sns.set_theme(style="whitegrid", font_scale=1.1)

    plot_reward_curve(log["rewards"], results_dir / "reward_curve.pdf")
    plot_steps_curve(log["steps"], results_dir / "steps_curve.pdf")
    plot_epsilon_curve(log["epsilons"], results_dir / "epsilon_curve.pdf")
    plot_convergence(log["rewards"], results_dir / "convergence.pdf")
    plot_policy_heatmap(q_table, results_dir / "policy_heatmap.pdf")
    generate_stats_table(eval_stats, results_dir / "stats_table.tex")

    print(f"Generated 5 figures and stats_table.tex in {results_dir}/")


if __name__ == "__main__":
    generate_all()
