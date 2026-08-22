from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_PATH = "plots_local/closed_loop_evaluation.pdf"
TRAJ_PATH = "trajectories_toypos"

from pathlib import Path
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def analyze_and_plot_toy_regression(
	data_source: str | pd.DataFrame,
	sample_stride: int = 10,
	max_runs_to_plot: int = 4,
	file_extension: str = "csv",
):
	"""Computes distribution statistics (positions & errors) per Run_ID and generates

	a 3D plot comparing Real vs. Regressed trajectory points.

	Parameters:
	-----------
	data_source : Path to CSV folder or an existing pandas DataFrame.
	sample_stride : Downsampling factor (e.g., 10 takes every 10th step).
	max_runs_to_plot : Maximum number of Run_IDs to show in side-by-side 3D subplots.
	file_extension : File format if loading from directory.
	"""
	# 1. Load Data
	if isinstance(data_source, (str, Path)):
		dir_path = Path(data_source)
		files = list(dir_path.glob(f"*.{file_extension}"))
		if not files:
			raise FileNotFoundError(
				f"No .{file_extension} files found in {data_source}"
			)
		df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
	else:
		df = data_source.copy()

	# 2. Compute Euclidean Errors
	df["error_3d"] = np.sqrt(
		(df["real_toy3d_x"] - df["regr_toy3d_x"]) ** 2
		+ (df["real_toy3d_y"] - df["regr_toy3d_y"]) ** 2
		+ (df["real_toy3d_z"] - df["regr_toy3d_z"]) ** 2
	)

	df["error_2d"] = np.sqrt(
		(df["real_toy2d_x"] - df["regr_toy2d_x"]) ** 2
		+ (df["real_toy2d_y"] - df["regr_toy2d_y"]) ** 2
	)

	# 3. Compute Summary Statistics per Run_ID
	stats_list = []
	grouped = df.groupby("Run_ID")

	for run_id, group in grouped:
		run_stats = {
			"Run_ID": run_id,
			# 3D Real Position Mean & Std
			"Real_3D_Mean": (
				f"({group['real_toy3d_x'].mean():.2f}, "
				f"{group['real_toy3d_y'].mean():.2f}, "
				f"{group['real_toy3d_z'].mean():.2f})"
			),
			"Real_3D_Std": (
				f"({group['real_toy3d_x'].std():.2f}, "
				f"{group['real_toy3d_y'].std():.2f}, "
				f"{group['real_toy3d_z'].std():.2f})"
			),
			# 3D Regressed Position Mean & Std
			"Regr_3D_Mean": (
				f"({group['regr_toy3d_x'].mean():.2f}, "
				f"{group['regr_toy3d_y'].mean():.2f}, "
				f"{group['regr_toy3d_z'].mean():.2f})"
			),
			"Regr_3D_Std": (
				f"({group['regr_toy3d_x'].std():.2f}, "
				f"{group['regr_toy3d_y'].std():.2f}, "
				f"{group['regr_toy3d_z'].std():.2f})"
			),
			# Error Metrics
			"Error_3D_Mean": group["error_3d"].mean(),
			"Error_3D_Std": group["error_3d"].std(),
			"Error_2D_Mean": group["error_2d"].mean(),
			"Error_2D_Std": group["error_2d"].std(),
		}
		stats_list.append(run_stats)

	summary_df = pd.DataFrame(stats_list)

	print("\n================ DISTRIBUTION & ERROR SUMMARY ================")
	print(
		summary_df[
			[
				"Run_ID",
				"Real_3D_Std",
				"Regr_3D_Std",
				"Error_3D_Mean",
				"Error_3D_Std",
				"Error_2D_Mean",
			]
		].to_string(index=False)
	)

	# 4. 3D Plotting setup
	run_ids = df["Run_ID"].unique()[:max_runs_to_plot]
	num_runs = len(run_ids)

	fig = plt.figure(figsize=(5.5 * num_runs, 5))

	for i, run_id in enumerate(run_ids):
		ax = fig.add_subplot(1, num_runs, i + 1, projection="3d")
		run_data = df[df["Run_ID"] == run_id].iloc[::sample_stride]

		# Scatter Real Points (Blue)
		ax.scatter(
			run_data["real_toy3d_x"],
			run_data["real_toy3d_y"],
			run_data["real_toy3d_z"],
			c="tab:blue",
			label="Real 3D",
			alpha=0.35,
			s=15,
			marker="o",
		)

		# Scatter Regressed Points (Red/Orange)
		ax.scatter(
			run_data["regr_toy3d_x"],
			run_data["regr_toy3d_y"],
			run_data["regr_toy3d_z"],
			c="tab:red",
			label="Regressed 3D",
			alpha=0.5,
			s=20,
			marker="x",
		)

		# Plot Centroids (Large Stars) to immediately spot static mean shift
		real_centroid = [
			run_data["real_toy3d_x"].mean(),
			run_data["real_toy3d_y"].mean(),
			run_data["real_toy3d_z"].mean(),
		]
		regr_centroid = [
			run_data["regr_toy3d_x"].mean(),
			run_data["regr_toy3d_y"].mean(),
			run_data["regr_toy3d_z"].mean(),
		]

		ax.scatter(*real_centroid, c="navy", s=150, marker="*", label="Real Mean")
		ax.scatter(*regr_centroid, c="darkred", s=150, marker="*", label="Regr Mean")

		ax.set_title(f"Run_ID: {run_id}", fontsize=11, fontweight="bold")
		ax.set_xlabel("X (m)", fontsize=9)
		ax.set_ylabel("Y (m)", fontsize=9)
		ax.set_zlabel("Z (m)", fontsize=9)
		ax.legend(loc="upper right", fontsize=8)

	plt.suptitle(
		"3D Toy Position Distribution: Real (Ground Truth) vs. Regressed",
		fontsize=13,
		fontweight="bold",
		y=1.02,
	)
	plt.tight_layout()
	plt.show()

	return summary_df

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, directed_hausdorff
from scipy.stats import wasserstein_distance


def compute_advanced_3d_metrics(
	df: pd.DataFrame,
	k: float = 5.0,
	run_id_col: str = "Run_ID",
	img_max: float = 63.0,
) -> pd.DataFrame:
	"""Computes 3D metrics exclusively on visible timesteps where

	real_toy2d coordinates lie within [-k, img_max + k].

	Parameters:
	-----------
	df : DataFrame containing 2D & 3D real and regressed positions.
	k : Margin hyperparameter (in pixels) for out-of-frame object visibility.
	run_id_col : Column name for run grouping.
	img_max : Maximum frame pixel coordinate (default 63 for 64x64 frame).
	"""
	# 1. Filter for visible timesteps within spatial boundary [-k, 63 + k]
	visible_mask = (
		(df["real_toy2d_x"] >= -k)
		& (df["real_toy2d_x"] <= img_max + k)
		& (df["real_toy2d_y"] >= -k)
		& (df["real_toy2d_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()

	results = []

	for run_id, group in df_vis.groupby(run_id_col):
		# Need at least 2 consecutive points to compute velocity directions & covariances
		if len(group) < 2:
			continue

		real_pts = group[
			["real_toy3d_x", "real_toy3d_y", "real_toy3d_z"]
		].to_numpy()
		regr_pts = group[
			["regr_toy3d_x", "regr_toy3d_y", "regr_toy3d_z"]
		].to_numpy()

		# 2. Pairwise Distance Matrix (T_vis, T_vis)
		dist_matrix = cdist(real_pts, regr_pts, metric="euclidean")

		# 3. Chamfer Distance
		min_real_to_regr = np.min(dist_matrix, axis=1)
		min_regr_to_real = np.min(dist_matrix, axis=0)
		chamfer_dist = float(
			np.mean(min_real_to_regr**2) + np.mean(min_regr_to_real**2)
		)

		# 4. Covariance Volume Ratio (Spatial Spread Comparison)
		cov_real = np.cov(real_pts, rowvar=False)
		cov_regr = np.cov(regr_pts, rowvar=False)
		det_real = np.linalg.det(cov_real) + 1e-12
		det_regr = np.linalg.det(cov_regr) + 1e-12
		volume_ratio = float(det_regr / det_real)

		# 5. Hausdorff Distance (Worst-case boundary error)
		h_dist = float(
			max(
				directed_hausdorff(real_pts, regr_pts)[0],
				directed_hausdorff(regr_pts, real_pts)[0],
			)
		)

		# 6. 3D Instantaneous Velocity Direction Correlation
		v_real = np.diff(real_pts, axis=0)
		v_regr = np.diff(regr_pts, axis=0)

		v_real_norm = v_real / (
			np.linalg.norm(v_real, axis=1, keepdims=True) + 1e-8
		)
		v_regr_norm = v_regr / (
			np.linalg.norm(v_regr, axis=1, keepdims=True) + 1e-8
		)
		velocity_dir_corr = float(
			np.mean(np.sum(v_real_norm * v_regr_norm, axis=1))
		)

		# 7. Marginal Wasserstein Distance (EMD across X, Y, Z)
		emd_x = wasserstein_distance(real_pts[:, 0], regr_pts[:, 0])
		emd_y = wasserstein_distance(real_pts[:, 1], regr_pts[:, 1])
		emd_z = wasserstein_distance(real_pts[:, 2], regr_pts[:, 2])
		avg_emd = float(np.mean([emd_x, emd_y, emd_z]))

		results.append(
			{
				"Run_ID": run_id,
				"Visible_Steps": len(group),
				"Chamfer_Distance": chamfer_dist,
				"Volume_Ratio": volume_ratio,
				"Hausdorff_Distance": h_dist,
				"Velocity_Dir_Corr": velocity_dir_corr,
				"Avg_Wasserstein_EMD": avg_emd,
			}
		)

	return pd.DataFrame(results)


# Example Usage:
# metrics_df = compute_advanced_3d_metrics(df, k=8.0)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist


def analyze_ablation_and_eccentricity(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	k: float = 5.0,
	img_max: float = 63.0,
	d1: float = 10.0,
	d2: float = 25.0,
):
	"""Evaluates 3D tracking under different ablation modes and visualizes 3D error

	relative to 2D visual eccentricity, broken down by Pretraining Type.
	"""
	# 1. Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain)

	# 2. GLOBAL VISIBILITY FILTER
	visible_mask = (
		(df["real_toy2d_x"] >= -k)
		& (df["real_toy2d_x"] <= img_max + k)
		& (df["real_toy2d_y"] >= -k)
		& (df["real_toy2d_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()

	# 3. Print Total Visible Steps per Pretraining Type
	print("\n================ TOTAL VISIBLE STEPS ================")
	steps_summary = (
		df_vis.groupby("Pretraining_Type")
		.size()
		.reset_index(name="Valid_Visible_Frames")
	)
	print(steps_summary.to_string(index=False))

	# 4. Compute frame-by-frame 3D Error and 2D Eccentricity
	df_vis["Error_3D"] = np.sqrt(
		(df_vis["real_toy3d_x"] - df_vis["regr_toy3d_x"]) ** 2
		+ (df_vis["real_toy3d_y"] - df_vis["regr_toy3d_y"]) ** 2
		+ (df_vis["real_toy3d_z"] - df_vis["regr_toy3d_z"]) ** 2
	)

	df_vis["Distance_From_Center_2D"] = np.sqrt(
		(df_vis["real_toy2d_x"] - 31.0) ** 2 + (df_vis["real_toy2d_y"] - 31.0) ** 2
	)

	# Bin the eccentricities with a default to avoid NumPy DType promotion errors
	choices = [
		f"1. Central (<{d1}px)",
		f"2. Mid ({d1}-{d2}px)",
		f"3. Peripheral (>{d2}px)",
	]
	conditions = [
		(df_vis["Distance_From_Center_2D"] < d1),
		(df_vis["Distance_From_Center_2D"] >= d1)
		& (df_vis["Distance_From_Center_2D"] < d2),
		(df_vis["Distance_From_Center_2D"] >= d2),
	]
	df_vis["Eccentricity_Region"] = np.select(
		conditions, choices, default="Unknown"
	)

	# 5. Compute Trajectory-Level Metrics
	trajectory_results = []
	group_cols = ["Pretraining_Type", "Ablation", "Run_ID", "Seed"]

	for (pretrain, ablation, run_id, seed), group in df_vis.groupby(group_cols):
		if len(group) < 2:
			continue

		real_pts = group[
			["real_toy3d_x", "real_toy3d_y", "real_toy3d_z"]
		].to_numpy()
		regr_pts = group[
			["regr_toy3d_x", "regr_toy3d_y", "regr_toy3d_z"]
		].to_numpy()

		# Chamfer Distance
		dist_matrix = cdist(real_pts, regr_pts, metric="euclidean")
		chamfer_dist = np.mean(np.min(dist_matrix, axis=1) ** 2) + np.mean(
			np.min(dist_matrix, axis=0) ** 2
		)

		# Volume Ratio
		cov_real = np.cov(real_pts, rowvar=False)
		cov_regr = np.cov(regr_pts, rowvar=False)
		vol_ratio = (np.linalg.det(cov_regr) + 1e-12) / (
			np.linalg.det(cov_real) + 1e-12
		)

		trajectory_results.append(
			{
				"Pretraining_Type": pretrain,
				"Ablation": ablation,
				"Run_ID": run_id,
				"Visible_Steps": len(group),
				"Chamfer_Distance": chamfer_dist,
				"Volume_Ratio": vol_ratio,
				"Mean_3D_Error": group["Error_3D"].mean(),
			}
		)

	metrics_df = pd.DataFrame(trajectory_results)

	# 6. Aggregate Summary with Means and Stds
	summary_df = (
		metrics_df.groupby(["Pretraining_Type", "Ablation"])
		.agg(
			Mean_Chamfer=("Chamfer_Distance", "mean"),
			Mean_Volume_Ratio=("Volume_Ratio", "mean"),
			Std_Volume_Ratio=("Volume_Ratio", "std"),
			Mean_3D_Error=("Mean_3D_Error", "mean"),
			Std_3D_Error=("Mean_3D_Error", "std"),
		)
		.reset_index()
	)

	print("\n================ ABLATION SUMMARY (VISIBLE FRAMES ONLY) ================")
	print(summary_df.to_string(index=False, float_format="%.4f"))

	# 7. Plotting Eccentricity vs 3D Error
	# Determine col dynamically: if only 1 ablation, don't split into columns
	n_ablations = df_vis["Ablation"].nunique()
	col_param = "Ablation" if n_ablations > 1 else None

	# Get valid marker styles based on number of pretraining types
	n_pretrains = df_vis["Pretraining_Type"].nunique()
	markers = ["o", "s", "D", "X", "^", "v"][:n_pretrains]

	g = sns.catplot(
		data=df_vis,
		x="Eccentricity_Region",
		y="Error_3D",
		hue="Pretraining_Type",
		col=col_param,
		kind="point",
		dodge=True,
		markers=markers,
		capsize=0.1,
		err_kws={"linewidth": 1.5},
		order=choices,
		palette="Set1",
		height=5,
		aspect=1.2,
		sharey=True,
	)

	g.figure.suptitle(
		"Instantaneous 3D Prediction Error by Visual Eccentricity",
		y=1.05,
		fontweight="bold",
		fontsize=13,
	)
	g.set_axis_labels("", "")
	g.figure.supxlabel("2D Distance from Frame Center (31, 31)")
	g.figure.supylabel("Mean 3D Error (m)", x=0.005)
	#g.set_axis_labels("2D Distance from Frame Center (31, 31)", "Mean 3D Error (m)")
	
	# Clean up titles for subplots if there are multiple ablations
	if n_ablations > 1:
		g.set_titles("Ablation: {col_name}")

	for ax in g.axes.flatten():
		ax.grid(True, linestyle="--", alpha=0.6)

	#plt.grid(True, linestyle="--", alpha=0.6)
	#g.figure.tight_layout()
	plt.show()

	return summary_df, df_vis

# Example Usage:
# run_to_pretrain_dict = {
#     '3be45b56': 'mocap', 'd21aa7fc': 'attn', 
#     '957a9fb7': 'rand_multi', '1711f046': 'untrained', 'a49e2127': 'e2e'
# }
# summary, _ = analyze_ablation_and_eccentricity(df, run_to_pretrain_dict, d1=10, d2=25)

if __name__ == "__main__":

	df = pd.read_parquet(TRAJ_PATH)

	print(df)

	#stats = analyze_and_plot_toy_regression(df, 10, max_runs_to_plot=5)
	#print(compute_advanced_3d_metrics(df, k=5, img_max=63))
	run_to_pretrain_dict = {
		'3be45b56': 'Oracle', 
		'd21aa7fc': 'Canalized', '957a9fb7': 'Agnostic', 
		'1711f046': 'Untrained', 'a49e2127': 'End2End'
	} 
	stats, _= analyze_ablation_and_eccentricity(df, run_to_pretrain_dict, d1=4, d2=16)
