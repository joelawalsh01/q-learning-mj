.PHONY: all train figures report clean

all: report

train: results/q_table.npy

results/q_table.npy results/training_log.npz results/eval_stats.json: q_learning.py
	uv run python q_learning.py

figures: results/reward_curve.pdf

results/reward_curve.pdf results/steps_curve.pdf results/epsilon_curve.pdf results/convergence.pdf results/policy_heatmap.pdf results/stats_table.tex: visualize.py results/q_table.npy results/training_log.npz results/eval_stats.json
	uv run python visualize.py

report: report/report.pdf

report/report.pdf: report/report.tex results/reward_curve.pdf results/stats_table.tex
	cd report && pdflatex -interaction=nonstopmode report.tex
	cd report && pdflatex -interaction=nonstopmode report.tex

clean:
	rm -rf results/
	rm -f report/report.pdf report/report.aux report/report.log report/report.out report/report.toc
