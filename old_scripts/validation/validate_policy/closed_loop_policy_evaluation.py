from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from perla.utils import path_from_root

FIG_PATH = path_from_root("plots_local/closed_loop_evaluation.pdf")
TRAJ_PATH = path_from_root("trajectories_closed_loop")

from pathlib import Path
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_closed_loop_metrics(
	df: pd.DataFrame, N: int = 5, seed: int = 42
):
	"""Loads closed-loop trajectories, samples N conditions (Run_ID + Ablation_mode),

	aggregates metrics across Seeds (mean ± std), and plots time series with:
	  - Solid Line: Object is IN VIEW (min(E_LxToy, E_RxToy) < 30 deg)
	  - Dotted Line: Object is OUT OF VIEW (>= 30 deg)
	"""
	metadata_cols = {"Run_ID", "Ablation_mode", "Seed", "Step", "Pose"}
	metric_cols = [c for c in df.columns if c not in metadata_cols]

	df["Condition"] = (
		df["Run_ID"].astype(str) + " | " + df["Ablation_mode"].astype(str)
	)

	# 1. Sample N unique conditions
	unique_conditions = df["Condition"].unique()
	if len(unique_conditions) > N:
		np.random.seed(seed)
		sampled_conditions = np.random.choice(
			unique_conditions, size=N, replace=False
		)
	else:
		sampled_conditions = unique_conditions

	df_sampled = df[df["Condition"].isin(sampled_conditions)]

	# 2. Aggregate metrics across Seeds
	agg_df = (
		df_sampled.groupby(["Condition", "Step"])[metric_cols]
		.agg(["mean", "std"])
		.reset_index()
	)

	# 3. Setup subplots
	num_metrics = len(metric_cols)
	fig, axes = plt.subplots(
		nrows=num_metrics,
		ncols=1,
		figsize=(12, 2.3 * num_metrics),
		sharex=True,
	)

	if num_metrics == 1:
		axes = [axes]

	colors = plt.cm.tab10(np.linspace(0, 1, len(sampled_conditions)))
	color_map = dict(zip(sampled_conditions, colors))

	# Identify eye-toy angular distance columns for visibility check
	##eye_cols = [c for c in metric_cols if "ExToy" in c or "E_" in c]
	eye_cols = ["E_LxToy", "E_RxToy"]

	for idx, metric in enumerate(metric_cols):
		ax = axes[idx]

		for cond in sampled_conditions:
			cond_data = agg_df[agg_df["Condition"] == cond]
			steps = cond_data["Step"].to_numpy()
			mean = cond_data[(metric, "mean")].to_numpy()
			std = cond_data[(metric, "std")].fillna(0).to_numpy()
			color = color_map[cond]

			# Determine visibility (< 30 deg in either eye)
			if len(eye_cols) >= 2:
				e_left = cond_data[(eye_cols[0], "mean")].to_numpy()
				e_right = cond_data[(eye_cols[1], "mean")].to_numpy()
				is_visible = (e_left < 30.0) | (e_right < 30.0)
			elif len(eye_cols) == 1:
				is_visible = cond_data[(eye_cols[0], "mean")].to_numpy() < 30.0
			else:
				is_visible = np.ones(len(steps), dtype=bool)

			# A. Draw base dotted line (for out-of-view segments)
			ax.plot(
				steps,
				mean,
				linestyle=":",
				color=color,
				linewidth=1.5,
				alpha=0.85,
			)

			# B. Overlay solid line segments where object is in view
			# Smoothly connect boundary points at visibility transitions
			diff = np.diff(np.pad(is_visible.astype(int), (1, 1), "constant"))
			starts = np.where(diff == 1)[0]
			ends = np.where(diff == -1)[0]

			for s, e in zip(starts, ends):
				s_idx = max(0, s - 1)
				e_idx = min(len(steps), e + 1)
				ax.plot(
					steps[s_idx:e_idx],
					mean[s_idx:e_idx],
					linestyle="-",
					color=color,
					linewidth=2.2,
				)

			# C. Shaded std area
			ax.fill_between(
				steps, mean - std, mean + std, color=color, alpha=0.15
			)

		ax.set_ylabel(metric, fontsize=9, fontweight="bold")
		ax.grid(True, linestyle=":", alpha=0.6)

	# Build condition color legend + line style key legend
	cond_handles = [
		mlines.Line2D([], [], color=color_map[c], lw=2, label=c)
		for c in sampled_conditions
	]
	style_handles = [
		mlines.Line2D(
			[],
			[],
			color="black",
			lw=2,
			ls="-",
			label="In View (<30°)",
		),
		mlines.Line2D(
			[],
			[],
			color="black",
			lw=1.5,
			ls=":",
			label="Out of View (≥30°)",
		),
	]

	axes[0].legend(
		handles=cond_handles + [mlines.Line2D([], [], color="none")] + style_handles,
		bbox_to_anchor=(1.02, 1),
		loc="upper left",
		borderaxespad=0,
		title="Condition & Visibility",
	)

	axes[-1].set_xlabel("Step", fontsize=11, fontweight="bold")
	plt.suptitle(
		f"Closed-Loop Reaching Trajectories (Solid = Toy in View <30°, N={len(sampled_conditions)})",
		fontsize=12,
		fontweight="bold",
		y=1.01,
	)

	plt.tight_layout()
	plt.savefig(FIG_PATH, format="pdf", bbox_inches="tight")


# Example Usage:
# plot_closed_loop_metrics(data_dir="./path/to/trajectory_csvs", N=5)

def plot_closed_loop_metrics_old(
	df: pd.DataFrame, N: int = 5, seed: int = 42
):
	"""Loads all run trajectories from data_dir, samples N conditions (Run_ID + Ablation_mode),

	aggregates metrics across Seeds (mean ± std), and plots them as time series.
	"""

	# Identify metadata vs. metric columns
	metadata_cols = {"Run_ID", "Ablation_mode", "Seed", "Step", "Pose"}
	metric_cols = [c for c in df.columns if c not in metadata_cols]

	# Create a condition key combining Run_ID and Ablation_mode
	df["Condition"] = (
		df["Run_ID"].astype(str) + " | " + df["Ablation_mode"].astype(str)
	)


	# 2. Sample N unique conditions (Run_ID + Ablation_mode)
	unique_conditions = df["Condition"].unique()
	if len(unique_conditions) > N:
		np.random.seed(seed)
		sampled_conditions = np.random.choice(
			unique_conditions, size=N, replace=False
		)
	else:
		sampled_conditions = unique_conditions

	df_sampled = df[df["Condition"].isin(sampled_conditions)]

	# 3. Group by (Condition, Step) to compute mean and std across Seeds
	agg_df = (
		df_sampled.groupby(["Condition", "Step"])[metric_cols]
		.agg(["mean", "std"])
		.reset_index()
	)

	# 4. Plot all metrics in a single figure with shared X-axis
	num_metrics = len(metric_cols)
	fig, axes = plt.subplots(
		nrows=num_metrics,
		ncols=1,
		figsize=(12, 2.2 * num_metrics),
		sharex=True,
	)

	if num_metrics == 1:
		axes = [axes]

	# Assign a distinct color to each sampled condition
	colors = plt.cm.tab10(np.linspace(0, 1, len(sampled_conditions)))
	color_map = dict(zip(sampled_conditions, colors))

	for idx, metric in enumerate(metric_cols):
		ax = axes[idx]

		for cond in sampled_conditions:
			cond_data = agg_df[agg_df["Condition"] == cond]
			steps = cond_data["Step"]
			mean = cond_data[(metric, "mean")]
			std = cond_data[(metric, "std")].fillna(0)  # Handle single-seed case

			color = color_map[cond]

			# Mean line
			ax.plot(steps, mean, label=cond, color=color, linewidth=1.8)
			# Standard deviation shaded area
			ax.fill_between(
				steps, mean - std, mean + std, color=color, alpha=0.2
			)

		ax.set_ylabel(metric, fontsize=9, fontweight="bold")
		ax.grid(True, linestyle=":", alpha=0.6)

		# Place legend on the top subplot outside the plot area
		if idx == 0:
			ax.legend(
				bbox_to_anchor=(1.02, 1),
				loc="upper left",
				borderaxespad=0,
				title="Condition (Run_ID | Ablation)",
			)

	axes[-1].set_xlabel("Step", fontsize=11, fontweight="bold")
	plt.suptitle(
		f"Closed-Loop Reaching Trajectories (Mean ± Std across Seeds, N={len(sampled_conditions)} conditions)",
		fontsize=12,
		fontweight="bold",
		y=1.01,
	)

	plt.tight_layout()
	plt.savefig(FIG_PATH, format="pdf", bbox_inches="tight")

	#plt.show()



if __name__ == "__main__":

	df = pd.read_parquet(TRAJ_PATH)

	plot_closed_loop_metrics(df=df, N=2)

# Example Usage:
# plot_closed_loop_metrics(data_dir="./path/to/trajectory_csvs", N=5)