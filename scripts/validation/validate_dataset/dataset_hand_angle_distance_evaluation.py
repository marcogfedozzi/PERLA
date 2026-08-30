import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.style.use("./plot.mplstyle")

# ------------------------------------------------------------------
# 1. Config: map dataset name -> parquet path
# ------------------------------------------------------------------
DATASET_PATHS = {
	"Canalizing": "results/eye_hand_angle/ehd_pscenelpc_s0_99_w1_0_0_0_0_fp_jp_np_tp_sp_fs_mp_h.parquet",
	"Agnostic":   "results/eye_hand_angle/ehd_pscenelpc_s0_99_w0_0_1_0_0_fp_jp_np_tp_sp_fs_mp_h.parquet",
	"Oracle":   "results/eye_hand_angle/ehd_pscenelpc_s0_99_w_fp_jp_np_tp_sp_fs_mp_h.parquet",
}


PALETTE = {
	'Canalizing': "#0485d1",
	'Agnostic': "#fdaa48",
	'Oracle': "#d648d7",
	#'Untrained': "#02ab2e",
	#'End2End': "#82a67d"
}

HAND_EYE_COLS = ["E_LxH_L", "E_LxH_R", "E_RxH_L", "E_RxH_R"]
FOV_HALF_ANGLE_DEG = 30.0  # adjust to your camera's actual half-FOV


# ------------------------------------------------------------------
# 2. Load + derive per-frame contingency signals
# ------------------------------------------------------------------
def load_and_derive(path: str, policy_name: str) -> pd.DataFrame:
	df = pd.read_parquet(path)

	# Best (closest) eye tracking each hand -- binocular "best case" foveation
	df["angle_hand_L"] = df[["E_LxH_L", "E_RxH_L"]].min(axis=1)
	df["angle_hand_R"] = df[["E_LxH_R", "E_RxH_R"]].min(axis=1)

	# Best-tracked hand overall (either hand, whichever is more foveated)
	df["angle_best_hand"] = df[["angle_hand_L", "angle_hand_R"]].min(axis=1)

	df["policy"] = policy_name
	return df


def load_all(dataset_paths: dict) -> pd.DataFrame:
	dfs = [load_and_derive(p, name) for name, p in dataset_paths.items()]
	return pd.concat(dfs, ignore_index=True)


# ------------------------------------------------------------------
# 3. Per-trajectory summary (equal weight per trajectory)
# ------------------------------------------------------------------
def per_trajectory_summary(df: pd.DataFrame, angle_col: str = "angle_best_hand") -> pd.DataFrame:
	def summarize(g):
		vals = g[angle_col].dropna()
		return pd.Series({
			"n_steps": len(vals),
			"mean_angle": vals.mean(),
			"median_angle": vals.median(),
			"std_angle": vals.std(),
			"pct_in_fov": (vals <= FOV_HALF_ANGLE_DEG).mean() * 100,
		})

	return (
		df.groupby(["policy", "traj_idx"])
		.apply(summarize)
		.reset_index()
	)


# ------------------------------------------------------------------
# 4. Dataset-level stats (aggregating trajectory summaries equally)
# ------------------------------------------------------------------
def dataset_level_stats(traj_summary: pd.DataFrame) -> pd.DataFrame:
	agg = traj_summary.groupby("policy").agg(
		n_trajectories=("traj_idx", "nunique"),
		mean_of_traj_means=("mean_angle", "mean"),
		std_of_traj_means=("mean_angle", "std"),
		median_of_traj_medians=("median_angle", "median"),
		mean_pct_in_fov=("pct_in_fov", "mean"),
		std_pct_in_fov=("pct_in_fov", "std"),
	)
	return agg.reset_index()


# ------------------------------------------------------------------
# 5. Pooled frame-level stats (for reference / sanity check only)
# ------------------------------------------------------------------
def frame_level_stats(df: pd.DataFrame, angle_col: str = "angle_best_hand") -> pd.DataFrame:
	def summarize(g):
		vals = g[angle_col].dropna()
		return pd.Series({
			"n_frames": len(vals),
			"mean": vals.mean(),
			"median": vals.median(),
			"std": vals.std(),
			"q25": vals.quantile(0.25),
			"q75": vals.quantile(0.75),
			"pct_in_fov": (vals <= FOV_HALF_ANGLE_DEG).mean() * 100,
		})

	return df.groupby("policy").apply(summarize).reset_index()


# ------------------------------------------------------------------
# 6. Pairwise distributional comparison across policies (KS test)
#    Run on per-trajectory means to respect independence of trajectories
# ------------------------------------------------------------------
def pairwise_ks_tests(traj_summary: pd.DataFrame, value_col: str = "mean_angle") -> pd.DataFrame:
	policies = traj_summary["policy"].unique()
	results = []
	for i in range(len(policies)):
		for j in range(i + 1, len(policies)):
			p1, p2 = policies[i], policies[j]
			v1 = traj_summary.loc[traj_summary.policy == p1, value_col].dropna()
			v2 = traj_summary.loc[traj_summary.policy == p2, value_col].dropna()
			ks_stat, p_val = stats.ks_2samp(v1, v2)
			results.append({
				"policy_a": p1, "policy_b": p2,
				"ks_stat": ks_stat, "p_value": p_val,
				"median_a": v1.median(), "median_b": v2.median(),
			})
	return pd.DataFrame(results)



#def plot_hand_eye_stability(traj_summary: pd.DataFrame, dataset_stats: pd.DataFrame):
#    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#
#    # Distribution of per-trajectory mean angle, by policy
#    sns.violinplot(data=traj_summary, x="policy", y="mean_angle", ax=axes[0], cut=0, inner="quartile", 
#                    alpha=0.7,
#                   **plot_graphic_kwargs
#                   )
#    sns.stripplot(data=traj_summary, x="policy", y="mean_angle", ax=axes[0],
#                   color="black", alpha=0.4, size=, jitter=True,  order=PALETTE.keys())
#    axes[0].set_ylabel("Mean \theta_{HOA} (deg)")
#    axes[0].set_title("Hand-Optical Axis Angle Distribution")
#
#    # % of frames in FOV, by policy
#    sns.boxplot(data=traj_summary, x="policy", y="pct_in_fov", ax=axes[1], **plot_graphic_kwargs)
#    axes[1].set_ylabel("% frames hand within FOV")
#    axes[1].set_title("Hand visibility proxy")
#    for patch in axes[1].patches:
#        r, g, b, a = patch.get_facecolor()
#        patch.set_facecolor((r, g, b, .7))
#
#    plt.tight_layout()
#    return fig

def plot_hand_percentage_visibility(
	traj_summary: pd.DataFrame,
	ks_results: pd.DataFrame | list[dict] = None,
	alpha: float = 0.05,
	plot_graphic_kwargs: dict = None,):

	policy_order = (
		list(PALETTE.keys())
		if "PALETTE" in globals()
		else list(traj_summary["policy"].unique())
	)
	fig, ax = plt.subplots(1, 1, figsize=(6, 5))

	# 2. % of frames in FOV, by policy
	sns.boxplot(
		data=traj_summary,
		x="policy",
		y="pct_in_fov",
		order=policy_order,
		ax=ax,
		**plot_graphic_kwargs,
	)
	ax.set_ylabel("% frames hand in FOV")
	ax.set_xlabel("Policy")
	ax.xaxis.set_label_coords(0.5, -0.1)

	#axes[0].set_title("Hand visibility")
	for patch in ax.patches:
		r, g, b, a = patch.get_facecolor()
		patch.set_facecolor((r, g, b, 0.7))

	
	plt.tight_layout()
	
	plt.savefig(os.path.join(PLOT_PATH, f"hand_visibility_distribution.pdf"))
	return fig


def plot_hand_eye_stability(
	traj_summary: pd.DataFrame,
	ks_results: pd.DataFrame | list[dict] = None,
	alpha: float = 0.05,
	plot_graphic_kwargs: dict = None,
):
	"""Plots hand-eye stability distributions and adds significance brackets on the violin plot based on KS-test results."""
	if plot_graphic_kwargs is None:
		plot_graphic_kwargs = {}

	fig, ax = plt.subplots(1, 1, figsize=(6, 5))

	# Determine order of policies on x-axis to map categorical coordinates correctly
	policy_order = (
		list(PALETTE.keys())
		if "PALETTE" in globals()
		else list(traj_summary["policy"].unique())
	)

	# 1. Distribution of per-trajectory mean angle, by policy
	sns.violinplot(
		data=traj_summary,
		x="policy",
		y="mean_angle",
		order=policy_order,
		ax=ax,
		cut=0,
		inner="quartile",
		alpha=0.7,
		**plot_graphic_kwargs,
	)
	sns.stripplot(
		data=traj_summary,
		x="policy",
		y="mean_angle",
		order=policy_order,
		ax=ax,
		color="black",
		alpha=0.4,
		size=3,
		jitter=True,
	)
	ax.set_ylabel(r"Mean $\theta_{HOA}$ (deg)")
	ax.set_xlabel("Policy")
	#axes[0].set_title("Hand-Optical Axis Angle Distribution")
	ax.xaxis.set_label_coords(0.5, -0.1)

	# ==========================================
	# ADD HORIZONTAL SIGNIFICANCE BRACKETS (AXIS 0)
	# ==========================================
	if ks_results is not None:
		ks_df = (
			pd.DataFrame(ks_results)
			if isinstance(ks_results, list)
			else ks_results.copy()
		)

		# Helper to convert p-value into standard scientific star notation
		def p_to_stars(p_val):
			if p_val < 0.001:
				return "***"
			elif p_val < 0.01:
				return "**"
			elif p_val < alpha:
				return "*"
			else:
				return "ns"

		# Calculate Y-stacking positions for brackets above the highest violin point
		y_max = traj_summary["mean_angle"].max()
		y_span = y_max - traj_summary["mean_angle"].min()
		bracket_h = y_span * 0.03  # Height of vertical tick
		step_h = y_span * 0.08  # Distance between stacked brackets
		current_y = y_max + y_span * 0.05

		# Policy to X-coordinate mapper
		x_map = {policy: idx for idx, policy in enumerate(policy_order)}

		# Filter for significant or relevant pairs to plot
		for _, row in ks_df.iterrows():
			p1, p2 = row["policy_a"], row["policy_b"]
			if p1 not in x_map or p2 not in x_map:
				continue

			pval = row["p_value"]
			text_annotation = p_to_stars(pval)

			# Skip non-significant pairs if you only want to highlight significant ones
			if text_annotation == "ns":
				continue

			x1, x2 = sorted([x_map[p1], x_map[p2]])

			# Draw top horizontal bar and vertical end ticks
			ax.plot(
				[x1, x1, x2, x2],
				[
					current_y,
					current_y + bracket_h,
					current_y + bracket_h,
					current_y,
				],
				lw=1.2,
				c="black",
			)

			# Draw text star annotation above the bracket center
			ax.text(
				(x1 + x2) * 0.5,
				current_y + bracket_h,
				text_annotation,
				ha="center",
				va="bottom",
				color="black",
				fontsize=10,
				fontweight="bold",
			)

			# Step upward for the next bracket so they don't overlap
			current_y += step_h

		# Expand Y-limits to fit top brackets gracefully
		ax.set_ylim(bottom=0,top=current_y + y_span * 0.02)

	plt.tight_layout()
	
	plt.savefig(os.path.join(PLOT_PATH, f"hand_angle_distribution.pdf"))
	return fig

# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
PLOT_PATH = "plots_local/handdist"

if __name__ == "__main__":
	df_all = load_all(DATASET_PATHS)
	plot_graphic_kwargs = dict(
		hue="policy", palette=PALETTE,
		)

	os.makedirs(PLOT_PATH, exist_ok=True)

	traj_summary = per_trajectory_summary(df_all, angle_col="angle_best_hand")
	dataset_stats = dataset_level_stats(traj_summary)
	frame_stats = frame_level_stats(df_all, angle_col="angle_best_hand")
	ks_results = pairwise_ks_tests(traj_summary, value_col="mean_angle")

	# Prepare output
	output_lines = []
	output_lines.append("=== Dataset-level (trajectory-weighted) stats ===")
	output_lines.append(dataset_stats.to_string(index=False))
	output_lines.append("\n=== Frame-level pooled stats (reference only) ===")
	output_lines.append(frame_stats.to_string(index=False))
	output_lines.append("\n=== Pairwise KS test on per-trajectory mean angle ===")
	output_lines.append(ks_results.to_string(index=False))

	# Print to console
	for line in output_lines:
		print(line)

	# Save to file
	output_path = os.path.join(PLOT_PATH, "hand_eye_angle_evaluation_results.txt")
	with open(output_path, "w") as f:
		f.write("\n".join(output_lines))
	print(f"\nResults saved to {output_path}")

	plot_hand_eye_stability(traj_summary, ks_results, plot_graphic_kwargs=plot_graphic_kwargs)
	plot_hand_percentage_visibility(traj_summary, ks_results, plot_graphic_kwargs=plot_graphic_kwargs)

	plt.show()