"""Animate the Q-learning process: render episodes at training checkpoints → MP4."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from q_learning import HyperParams

RESULTS_DIR = Path("results")

# ── Training with snapshots ──────────────────────────────────────────────────

def train_with_snapshots(
    hp: HyperParams,
    snapshot_interval: int = 250,
) -> tuple[list[tuple[int, np.ndarray]], list[float], list[float]]:
    """Train and return (episode, q_table) snapshots plus full reward/epsilon logs."""
    env = gym.make("Taxi-v3")
    rng = np.random.default_rng(hp.seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    snapshots: list[tuple[int, np.ndarray]] = []
    rewards_log: list[float] = []
    epsilons_log: list[float] = []
    epsilon = hp.epsilon

    # Always snapshot at episode 0 (untrained)
    snapshots.append((0, q_table.copy()))

    for episode in range(hp.n_episodes):
        state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        total_reward = 0.0

        while True:
            if rng.random() < epsilon:
                action = int(rng.integers(0, n_actions))
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            td_target = reward + hp.gamma * np.max(q_table[next_state]) * (not terminated)
            q_table[state, action] += hp.alpha * (td_target - q_table[state, action])
            state = next_state
            total_reward += reward
            if terminated or truncated:
                break

        epsilon = max(hp.epsilon_min, epsilon * hp.epsilon_decay)
        rewards_log.append(total_reward)
        epsilons_log.append(epsilon)

        ep_num = episode + 1
        if ep_num % snapshot_interval == 0:
            snapshots.append((ep_num, q_table.copy()))

    # Ensure final snapshot exists
    if snapshots[-1][0] != hp.n_episodes:
        snapshots.append((hp.n_episodes, q_table.copy()))

    env.close()
    return snapshots, rewards_log, epsilons_log


# ── Render one episode ───────────────────────────────────────────────────────

def render_episode(
    q_table: np.ndarray, seed: int = 99, max_steps: int = 50
) -> tuple[list[np.ndarray], float, int]:
    """Play one greedy episode and return (frames, total_reward, steps)."""
    env = gym.make("Taxi-v3", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames = [env.render()]
    total_reward = 0.0
    steps = 0

    for _ in range(max_steps):
        action = int(np.argmax(q_table[state]))
        state, reward, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    env.close()
    return frames, total_reward, steps


# ── Composite frame builder ──────────────────────────────────────────────────

def make_composite_frame(
    env_frame: np.ndarray,
    episode_num: int,
    step_num: int,
    ep_reward: float,
    rewards_log: list[float],
    epsilons_log: list[float],
    current_ep: int,
    total_episodes: int,
    dpi: int = 100,
) -> np.ndarray:
    """Build a composite frame: env render on left, reward curve on right."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 4.5), dpi=dpi, facecolor="black")
    FigureCanvasAgg(fig)

    # Left panel: environment
    ax_env = fig.add_axes([0.02, 0.05, 0.42, 0.85])
    ax_env.imshow(env_frame)
    ax_env.set_xticks([])
    ax_env.set_yticks([])
    ax_env.set_title(
        f"Episode {episode_num:,} / {total_episodes:,}   |   "
        f"Step {step_num}   |   Reward: {ep_reward:.0f}",
        color="white", fontsize=11, pad=8,
    )

    # Right panel: training reward curve
    ax_curve = fig.add_axes([0.52, 0.15, 0.44, 0.72])
    if len(rewards_log) > 0:
        n = min(current_ep, len(rewards_log))
        if n > 0:
            r = np.array(rewards_log[:n])
            window = min(100, max(1, n))
            smoothed = np.convolve(r, np.ones(window) / window, mode="valid")
            ax_curve.plot(smoothed, color="cyan", linewidth=1.0, alpha=0.9)
            # Mark current position
            ax_curve.axvline(x=len(smoothed) - 1, color="yellow", linewidth=0.8,
                             alpha=0.6, linestyle="--")

    ax_curve.set_xlim(0, max(total_episodes - 100, 1))
    ax_curve.set_ylim(-200, 15)
    ax_curve.set_xlabel("Episode", color="white", fontsize=10)
    ax_curve.set_ylabel("Reward (smoothed)", color="white", fontsize=10)
    ax_curve.set_title("Training Progress", color="white", fontsize=11, pad=8)
    ax_curve.set_facecolor("#1a1a2e")
    ax_curve.tick_params(colors="white", labelsize=8)
    ax_curve.spines["bottom"].set_color("white")
    ax_curve.spines["left"].set_color("white")
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.grid(True, alpha=0.15, color="white")

    # Epsilon annotation
    if current_ep > 0 and current_ep <= len(epsilons_log):
        eps_val = epsilons_log[current_ep - 1]
    else:
        eps_val = 1.0
    ax_curve.text(
        0.98, 0.95, f"ε = {eps_val:.4f}",
        transform=ax_curve.transAxes, color="yellow",
        fontsize=10, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7),
    )

    # Render figure to numpy array
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    frame = buf[:, :, :3].copy()  # drop alpha
    plt.close(fig)
    return frame


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    hp = HyperParams()
    snapshot_interval = 250
    fps = 8
    hold_frames = 4  # pause frames between episodes

    print(f"Training with snapshots every {snapshot_interval} episodes...")
    snapshots, rewards_log, epsilons_log = train_with_snapshots(hp, snapshot_interval)
    print(f"Collected {len(snapshots)} snapshots")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Write frames to a temp directory, then encode with ffmpeg
    with tempfile.TemporaryDirectory() as tmpdir:
        frame_idx = 0

        for snap_i, (ep_num, q_table) in enumerate(snapshots):
            print(f"  Rendering checkpoint {snap_i + 1}/{len(snapshots)} "
                  f"(episode {ep_num})...")

            frames, ep_reward, steps = render_episode(q_table, seed=99)

            for step_i, env_frame in enumerate(frames):
                composite = make_composite_frame(
                    env_frame=env_frame,
                    episode_num=ep_num,
                    step_num=step_i,
                    ep_reward=ep_reward if step_i == len(frames) - 1 else 0,
                    rewards_log=rewards_log,
                    epsilons_log=epsilons_log,
                    current_ep=ep_num,
                    total_episodes=hp.n_episodes,
                )
                path = os.path.join(tmpdir, f"frame_{frame_idx:06d}.png")
                plt.imsave(path, composite)
                frame_idx += 1

            # Hold last frame briefly between checkpoints
            for _ in range(hold_frames):
                path = os.path.join(tmpdir, f"frame_{frame_idx:06d}.png")
                plt.imsave(path, composite)
                frame_idx += 1

        print(f"Encoding {frame_idx} frames to MP4...")
        out_path = RESULTS_DIR / "learning_animation.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-i", os.path.join(tmpdir, "frame_%06d.png"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "20",
                "-preset", "medium",
                str(out_path),
            ],
            check=True,
            capture_output=True,
        )

    print(f"Done! Animation saved to {out_path}")


if __name__ == "__main__":
    main()
