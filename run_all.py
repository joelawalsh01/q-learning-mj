"""End-to-end orchestrator: train → evaluate → save → figures → PDF."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from q_learning import HyperParams, evaluate, save_results, train
from visualize import generate_all

RESULTS_DIR = Path("results")
REPORT_DIR = Path("report")


def compile_report() -> bool:
    """Run pdflatex twice from the report/ directory for cross-references."""
    tex_file = REPORT_DIR / "report.tex"
    if not tex_file.exists():
        print(f"ERROR: {tex_file} not found")
        return False

    pdf_path = REPORT_DIR / "report.pdf"

    for pass_num in (1, 2):
        print(f"  pdflatex pass {pass_num}/2 ...")
        result = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-output-directory", str(REPORT_DIR),
                str(tex_file),
            ],
            capture_output=True,
            text=True,
        )
        # pdflatex may return non-zero for warnings; check PDF exists after final pass
        if result.returncode != 0 and pass_num == 2 and not pdf_path.exists():
            print(f"pdflatex pass {pass_num} failed:")
            lines = result.stdout.strip().split("\n")
            for line in lines[-30:]:
                print(f"  {line}")
            return False

    return pdf_path.exists()


def main() -> None:
    hp = HyperParams()

    # --- Train ---
    print(f"[1/4] Training Q-learning on Taxi-v3 ({hp.n_episodes} episodes)...")
    q_table, training_log = train(hp)

    # --- Evaluate ---
    print("[2/4] Evaluating greedy policy...")
    eval_stats = evaluate(q_table, hp)
    save_results(q_table, training_log, eval_stats, hp, RESULTS_DIR)

    print(f"  Mean reward: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
    print(f"  Mean steps:  {eval_stats['mean_steps']:.1f} ± {eval_stats['std_steps']:.1f}")
    print(f"  Success rate: {eval_stats['success_rate']:.1%}")

    # --- Figures ---
    print("[3/4] Generating figures...")
    generate_all(RESULTS_DIR)

    # --- PDF ---
    print("[4/4] Compiling LaTeX report...")
    if compile_report():
        pdf_path = REPORT_DIR / "report.pdf"
        print(f"\nDone! Report at: {pdf_path}")
    else:
        print("\nWARNING: PDF compilation failed (is pdflatex installed?)")
        print("All other outputs are in results/")
        sys.exit(1)


if __name__ == "__main__":
    main()
