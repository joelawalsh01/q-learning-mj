# Q-Learning on Taxi-v3

Tabular Q-learning agent trained on Gymnasium's Taxi-v3 environment with visualizations and an academic LaTeX report.

## Project Structure

- `q_learning.py` — Core agent: `HyperParams` dataclass, `train()`, `evaluate()`, `save_results()`
- `visualize.py` — Generates 5 PDF figures + LaTeX stats table into `results/`
- `animate.py` — Renders learning animation (episodes at training checkpoints) → MP4
- `run_all.py` — End-to-end orchestrator: train → eval → figures → pdflatex
- `Makefile` — Incremental build targets: `train`, `figures`, `report`, `clean`, `all`
- `report/report.tex` — Full academic LaTeX report (compiled to `report/report.pdf`)
- `results/` — Generated at runtime (not committed): Q-table, logs, figures, stats, animation

## Commands

```bash
uv run python run_all.py      # Full pipeline: train + eval + figures + PDF report
uv run python animate.py      # Generate learning animation MP4
uv run python q_learning.py   # Train + evaluate only
uv run python visualize.py    # Regenerate figures from saved results
make all                       # Makefile equivalent of run_all.py
make clean                     # Remove all generated outputs
```

## Dependencies

Managed with `uv`. Key packages: `gymnasium`, `numpy`, `matplotlib`, `seaborn`, `pygame`.

LaTeX compilation requires `pdflatex`. Animation requires `ffmpeg`.

## Key Details

- 500 discrete states, 6 actions, tabular Q-table as `np.ndarray(500, 6)`
- Epsilon-greedy with multiplicative decay (0.9995 per episode)
- Seed 42 for reproducibility; expected eval: ~8.0 mean reward, 100% success, ~13 steps
- Figures output as PDF for LaTeX inclusion; `\graphicspath{{../results/}}` in report.tex
