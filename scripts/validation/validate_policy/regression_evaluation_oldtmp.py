"""General evaluation pipeline for analysing 3D regression performances (with masking)"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import itertools
import os

import scikit_posthocs as sp
from scipy.stats import wasserstein_distance, mannwhitneyu
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.spatial.distance import cdist


plt.style.use("./plot.mplstyle")

POSE = None # "sup" # "sit"
REGR_TYPE = "dist" # "toy", "dist"

if REGR_TYPE == "toy":

	FIG_PATH = "plots_local/toypos_evaluation.pdf"
	TRAJ_PATH = "results/toypos_nrmlz"

	PLOT_PATH = "plots_local/toypos_nrmlz"

	REAL3D_LBL = "real_toy3d"
	REGR3D_LBL = "regr_toy3d"

	REAL2D_LBL = "real_toy2d" # used for masking

	RUN_ID_DICT = {
		'Oracle': 		["d7e2b5c0","5f050627","4188d496","017b9c94","f5b48680","cdb6fc21","8ce403cd","45a69a47","625e02b1","eb855aba","cfe0e929","feb79315","a979fa79","f3c79bc9","6bcc5c9b"],
		'Canalized': 	["390fd969","10bfc061","fe3b611f","a047c08b","bab62786","4dadd816","30bb9cd8","ad1b1280","489e693b","ef194a6f","00a24abf","75d83e19","fb1cda47","04d0f76a","69425556"],
		'Agnostic':		["eb2f1d2d","a7b90d1f","535d3826","c9c24335","8451de16","edb83c54","1ff3f302","41033fa6","4425549b","3596015f","e26681cf","cffafe7c","15ed7316","bbc0f36e","4b4acf3c"],
		'Untrained':	["70040acf","927d87e3","81c8b950","6517ce51","11cb29d6"],
		'End2End':		["45b0aec8","3a3aaf3a","4d666153","6dc617f7","fc496119"]
	}



elif REGR_TYPE == "dist":

	FIG_PATH = "plots_local/toydist_evaluation.pdf"
	TRAJ_PATH = "results/toydist"

	PLOT_PATH = "plots_local/toydist"

	REAL3D_LBL = "real_dist"
	REGR3D_LBL = "regr_dist"

	REAL2D_LBL = "real_toy2d" # used for masking

	RUN_ID_DICT = {
		'Oracle': 		["e302a895","e7406deb","b7a94832","d67c37b4","8404fd8e","6e2d2f09","a30a58bb","d2c71cac","01e921c6","cae39616","f3ce954b","7d5782cd","5eecd741","91c1802a","17b5b7c9"],
		'Canalized': 	["fa126d93","a3b955b5","e5fb04c2","c4dc9e57","0fc39c8e","8b7a7033","4275cd8d","473d75f1","a53feeb1","3935b230","55b52065","302f4ec5","e7e01340","16c22746","f0685c65"],
		'Agnostic':		["0b61735c","05ac5618","bae55bb3","5baed46a","ea64c020","0d71cd75","bf7e72c9","4a64d0f2","d2764a30","e07cf7ca","0bdcd994","ba453487","25cf5101","9fc2cf79","a7fe6a2d"],
		'Untrained':	["2d5c9fbb","85989113","86591c6d","42db24e1","54967e59"],
		'End2End':		["c3a88958","ab4a7e73","5f2760b7","0bcb79be","600e100b"]
	}


PALETTE = {
	'Oracle': "#DC4BDC",
	'Canalized': "#538AE5",
	'Agnostic': "#479A5F",
	'Untrained': "#F0434F",
	'End2End': "#A1A9AD"
}

def plot_balanced_3d_scatter_with_projections(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	palette: dict,
	s: int = 1000,
	k: float = 5.0,
	img_max: float = 63.0,
	random_seed: int = 42,
):
	"""
	Samples `s` visible steps equally across seeds, selects a random Run_ID per 
	Pretraining Type, and plots the 3D distribution alongside 2D planar projections.
	"""
	np.random.seed(random_seed)
	df = df.copy()

	# 1. Reconstruct "Step" column
	if "Step" not in df.columns:
		df["Step"] = df.groupby(["Seed", "Run_ID"]).cumcount()

	# 2. Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain)

	# 3. GLOBAL VISIBILITY FILTER
	visible_mask = (
		(df[f"{REAL2D_LBL}_x"] >= -k)
		& (df[f"{REAL2D_LBL}_x"] <= img_max + k)
		& (df[f"{REAL2D_LBL}_y"] >= -k)
		& (df[f"{REAL2D_LBL}_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()

	pt_to_runs = df_vis.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()

	# 4. Determine Equal Sampling per Seed
	unique_seeds = df_vis["Seed"].unique()
	N = len(unique_seeds)
	steps_per_seed = s // N

	real_pts = []
	regr_pts = {pt: [] for pt in pt_to_runs.keys()}

	# 5. Perform the Hierarchical Sampling
	for seed in unique_seeds:
		seed_df = df_vis[df_vis["Seed"] == seed]
		available_steps = seed_df["Step"].unique()

		if len(available_steps) == 0:
			continue

		replace = len(available_steps) < steps_per_seed
		sampled_steps = np.random.choice(
			available_steps, size=steps_per_seed, replace=replace
		)

		for step in sampled_steps:
			step_df = seed_df[seed_df["Step"] == step]
			if step_df.empty:
				continue

			# Ground truth
			first_row = step_df.iloc[0]
			real_pts.append(
				[
					first_row[f"{REAL3D_LBL}_x"],
					first_row[f"{REAL3D_LBL}_y"],
					first_row[f"{REAL3D_LBL}_z"],
				]
			)

			# Sample 1 Run_ID per PT
			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					regr_pts[pt].append(
						[
							run_row.iloc[0][f"{REGR3D_LBL}_x"],
							run_row.iloc[0][f"{REGR3D_LBL}_y"],
							run_row.iloc[0][f"{REGR3D_LBL}_z"],
						]
					)

	real_pts = np.array(real_pts)
	for pt in regr_pts:
		regr_pts[pt] = np.array(regr_pts[pt])

	# 6. Build the Multi-Panel Figure Layout
	fig = plt.figure(figsize=(16, 10))
	gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], wspace=0.15, hspace=0.3)

	# Main 3D Plot (spans all 3 rows on the left)
	ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
	
	# 2D Projection Plots (stacked on the right)
	ax_xy = fig.add_subplot(gs[0, 1])
	ax_xz = fig.add_subplot(gs[1, 1])
	ax_yz = fig.add_subplot(gs[2, 1])

	# Helper function to scatter points consistently across all axes
	def scatter_all(pts, color, label, marker, alpha, s_size, is_real=False):
		if len(pts) == 0:
			return
		
		# 3D Plot
		ax_3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, alpha=alpha, s=s_size, marker=marker, label=label)
		
		# 2D Projections (Top, Front, Side)
		ax_xy.scatter(pts[:, 0], pts[:, 1], c=color, alpha=alpha, s=s_size, marker=marker)
		ax_xz.scatter(pts[:, 0], pts[:, 2], c=color, alpha=alpha, s=s_size, marker=marker)
		ax_yz.scatter(pts[:, 1], pts[:, 2], c=color, alpha=alpha, s=s_size, marker=marker)

	# 7. Plot Data
	# Plot Real points first (background)
	scatter_all(real_pts, "black", "Real 3D Position", "o", 0.15, 10, is_real=True)

	# Plot Regressed points
	for pt, pts in regr_pts.items():
		color = palette.get(pt, "tab:grey")
		scatter_all(pts, color, f"Regr: {pt}", "x", 0.5, 15)

	# 8. Formatting and Labels
	# Main 3D formatting
	ax_3d.set_title("3D Toy Spatial Distribution\n(Sampled Visible Frames)", fontsize=14, fontweight="bold")
	ax_3d.set_xlabel("X (m)", fontsize=11)
	ax_3d.set_ylabel("Y (m)", fontsize=11)
	ax_3d.set_zlabel("Depth / Z (m)", fontsize=11)
	ax_3d.legend(loc="upper right", bbox_to_anchor=(1.15, 1), markerscale=2, fontsize=11)

	# 2D Projection formatting
	axes_2d = [
		(ax_xy, "XY Plane (Top-Down View)", "X (m)", "Y (m)"),
		(ax_xz, "XZ Plane (Front View)", "X (m)", "Depth / Z (m)"),
		(ax_yz, "YZ Plane (Side View)", "Y (m)", "Depth / Z (m)")
	]

	for ax, title, xlabel, ylabel in axes_2d:
		ax.set_title(title, fontsize=12, fontweight="bold")
		ax.set_xlabel(xlabel, fontsize=10)
		ax.set_ylabel(ylabel, fontsize=10)
		ax.grid(True, linestyle="--", alpha=0.5)
		# Match limits dynamically based on 3D auto-scaling for consistency
		ax.set_aspect('equal', adjustable='datalim')
	#plt.tight_layout()
	plt.show()
	plt.savefig(os.path.join(PLOT_PATH, "scatter_distribution.pdf"))

def plot_balanced_3d_scatter_with_kde(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	palette: dict,
	s: int = 1000,
	k: float = 5.0,
	img_max: float = 63.0,
	random_seed: int = 42,
):
	"""
	Samples `s` visible steps equally across seeds, selects a random Run_ID per 
	Pretraining Type, plots the 3D scatter, and uses KDE contours for 2D planes.
	"""
	np.random.seed(random_seed)
	df = df.copy()

	# 1. Reconstruct "Step" column
	if "Step" not in df.columns:
		df["Step"] = df.groupby(["Seed", "Run_ID"]).cumcount()

	# 2. Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain)

	# 3. GLOBAL VISIBILITY FILTER
	visible_mask = (
		(df[f"{REAL2D_LBL}_x"] >= -k)
		& (df[f"{REAL2D_LBL}_x"] <= img_max + k)
		& (df[f"{REAL2D_LBL}_y"] >= -k)
		& (df[f"{REAL2D_LBL}_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()

	pt_to_runs = df_vis.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()

	# 4. Determine Equal Sampling per Seed
	unique_seeds = df_vis["Seed"].unique()
	N = len(unique_seeds)
	steps_per_seed = s // N

	real_pts = []
	regr_pts = {pt: [] for pt in pt_to_runs.keys()}

	# 5. Perform the Hierarchical Sampling
	for seed in unique_seeds:
		seed_df = df_vis[df_vis["Seed"] == seed]
		available_steps = seed_df["Step"].unique()

		if len(available_steps) == 0:
			continue

		replace = len(available_steps) < steps_per_seed
		sampled_steps = np.random.choice(
			available_steps, size=steps_per_seed, replace=replace
		)

		for step in sampled_steps:
			step_df = seed_df[seed_df["Step"] == step]
			if step_df.empty:
				continue

			first_row = step_df.iloc[0]
			real_pts.append(
				[
					first_row[f"{REAL3D_LBL}_x"],
					first_row[f"{REAL3D_LBL}_y"],
					first_row[f"{REAL3D_LBL}_z"],
				]
			)

			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					regr_pts[pt].append(
						[
							run_row.iloc[0][f"{REGR3D_LBL}_x"],
							run_row.iloc[0][f"{REGR3D_LBL}_y"],
							run_row.iloc[0][f"{REGR3D_LBL}_z"],
						]
					)

	real_pts = np.array(real_pts)
	for pt in regr_pts:
		regr_pts[pt] = np.array(regr_pts[pt])

	# 6. Build the Multi-Panel Figure Layout
	fig = plt.figure(figsize=(16, 10))
	gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1], wspace=0.15, hspace=0.35)

	ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
	ax_xy = fig.add_subplot(gs[0, 1])
	ax_xz = fig.add_subplot(gs[1, 1])
	ax_yz = fig.add_subplot(gs[2, 1])

	# Helper function for KDE plotting on 2D planes
	def plot_2d_kde(ax, pts, color, x_idx, y_idx, is_real=False):
		if len(pts) < 5:  # KDE requires a minimum number of points
			return
		
		sns.kdeplot(
			x=pts[:, x_idx],
			y=pts[:, y_idx],
			ax=ax,
			color=color,
			alpha=0.4 if is_real else 0.8,
			linewidths=1.5 if is_real else 2.0,
			linestyles="dashed" if is_real else "solid",
			levels=4,  # Adjust this to draw more or fewer contour rings
			warn_singular=False
		)

	# 7. Plot Data
	# --- REAL POINTS ---
	if len(real_pts) > 0:
		# 3D Scatter (slightly lighter to reduce visual dominance)
		ax_3d.scatter(
			real_pts[:, 0], real_pts[:, 1], real_pts[:, 2], 
			c="black", alpha=0.1, s=10, marker="o", label="Real 3D Position"
		)
		# 2D KDE Contours (Dashed)
		plot_2d_kde(ax_xy, real_pts, "black", 0, 1, is_real=True)
		plot_2d_kde(ax_xz, real_pts, "black", 0, 2, is_real=True)
		plot_2d_kde(ax_yz, real_pts, "black", 1, 2, is_real=True)

	# --- REGRESSED POINTS ---
	for pt, pts in regr_pts.items():
		if len(pts) == 0:
			continue
		
		color = palette.get(pt, "tab:grey")
		
		# 3D Scatter
		ax_3d.scatter(
			pts[:, 0], pts[:, 1], pts[:, 2], 
			c=color, alpha=0.5, s=15, marker="x", label=f"Regr: {pt}"
		)
		
		# 2D KDE Contours (Solid lines)
		plot_2d_kde(ax_xy, pts, color, 0, 1)
		plot_2d_kde(ax_xz, pts, color, 0, 2)
		plot_2d_kde(ax_yz, pts, color, 1, 2)

	# 8. Formatting and Labels
	ax_3d.set_title("3D Toy Spatial Distribution\n(Sampled Visible Frames)", fontsize=14, fontweight="bold")
	ax_3d.set_xlabel("X (m)", fontsize=11)
	ax_3d.set_ylabel("Y (m)", fontsize=11)
	ax_3d.set_zlabel("Depth / Z (m)", fontsize=11)
	ax_3d.legend(loc="upper right", bbox_to_anchor=(1.15, 1), markerscale=2, fontsize=11)

	axes_2d = [
		(ax_xy, "XY Plane (Top-Down View)", "X (m)", "Y (m)"),
		(ax_xz, "XZ Plane (Front View)", "X (m)", "Depth / Z (m)"),
		(ax_yz, "YZ Plane (Side View)", "Y (m)", "Depth / Z (m)")
	]

	for ax, title, xlabel, ylabel in axes_2d:
		ax.set_title(title, fontsize=12, fontweight="bold")
		ax.set_xlabel(xlabel, fontsize=10)
		ax.set_ylabel(ylabel, fontsize=10)
		ax.grid(True, linestyle="--", alpha=0.5)

	plt.show()
	plt.savefig(os.path.join(PLOT_PATH, "scatterplot_kde.pdf"))
	
def plot_1d_marginal_densities(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	palette: dict,
	s: int = 1000,
	k: float = 5.0,
	img_max: float = 63.0,
	random_seed: int = 42,
):
	"""
	Plots highly readable 1D marginal density curves (X, Y, Z axes separately) 
	to compare spatial distributions without 2D/3D overplotting chaos.
	"""
	np.random.seed(random_seed)
	df = df.copy()

	# 1. Reconstruct "Step" column
	if "Step" not in df.columns:
		df["Step"] = df.groupby(["Seed", "Run_ID"]).cumcount()

	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain)

	# 2. GLOBAL VISIBILITY FILTER
	visible_mask = (
		(df[f"{REAL2D_LBL}_x"] >= -k)
		& (df[f"{REAL2D_LBL}_x"] <= img_max + k)
		& (df[f"{REAL2D_LBL}_y"] >= -k)
		& (df[f"{REAL2D_LBL}_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()

	pt_to_runs = df_vis.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()

	# 3. Determine Equal Sampling per Seed
	unique_seeds = df_vis["Seed"].unique()
	N = len(unique_seeds)
	steps_per_seed = s // N

	real_pts = []
	regr_pts = {pt: [] for pt in pt_to_runs.keys()}

	# 4. Perform the Hierarchical Sampling
	for seed in unique_seeds:
		seed_df = df_vis[df_vis["Seed"] == seed]
		available_steps = seed_df["Step"].unique()

		if len(available_steps) == 0:
			continue

		replace = len(available_steps) < steps_per_seed
		sampled_steps = np.random.choice(
			available_steps, size=steps_per_seed, replace=replace
		)

		for step in sampled_steps:
			step_df = seed_df[seed_df["Step"] == step]
			if step_df.empty:
				continue

			first_row = step_df.iloc[0]
			real_pts.append(
				[
					first_row[f"{REAL3D_LBL}_x"],
					first_row[f"{REAL3D_LBL}_y"],
					first_row[f"{REAL3D_LBL}_z"],
				]
			)

			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					regr_pts[pt].append(
						[
							run_row.iloc[0][f"{REGR3D_LBL}_x"],
							run_row.iloc[0][f"{REGR3D_LBL}_y"],
							run_row.iloc[0][f"{REGR3D_LBL}_z"],
						]
					)

	real_pts = np.array(real_pts)
	for pt in regr_pts:
		regr_pts[pt] = np.array(regr_pts[pt])

	# 5. Build the 1D Marginal Multi-Panel Layout
	fig, axes = plt.subplots(1, 3, figsize=(18, 5))
	fig.suptitle(
		"1D Marginal Spatial Distributions (Sampled Visible Frames)",
		fontweight="bold", 
		y=1.05
	)

	axis_names = ["X (Horizontal)", "Y (Vertical)", "Z (Depth)"]
	
	for i, ax in enumerate(axes):
		# Plot Ground Truth (Thick, black, dashed)
		if len(real_pts) > 0:
			sns.kdeplot(
				x=real_pts[:, i],
				ax=ax,
				color="black",
				linewidth=2.5,
				linestyle="--",
				label="Real 3D Position" if i == 0 else None,
				zorder=10 # Keep ground truth on top
			)

		# Plot Regressed Points (Solid, slightly filled for readability)
		for pt, pts in regr_pts.items():
			if len(pts) > 0:
				color = palette.get(pt, "tab:grey")
				sns.kdeplot(
					x=pts[:, i],
					ax=ax,
					color=color,
					fill=True,
					alpha=0.1,
					linewidth=1.5,
					label=f"Regr: {pt}" if i == 0 else None
				)

		ax.set_title(f"{axis_names[i]} Distribution", fontweight="bold")
		ax.set_xlabel("Meters (m)")
		ax.set_ylabel("Density")
		ax.grid(True, linestyle="--", alpha=0.5)

	# Add a single legend to the first subplot
	axes[0].legend(title="Pretraining Type", loc="upper left")
	
	plt.tight_layout()
	plt.show()
	plt.savefig(os.path.join(PLOT_PATH, "marginal_1d_densities.pdf"))

def analyze_spatial_distributions_and_errors(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	palette: dict,
	s: int = 1000,
	k: float = 5.0,
	img_max: float = 63.0,
	random_seed: int = 42,
	alpha: float = 0.05,
	d1=4, d2=8,
	ablation="full"
):
	"""
	1. Samples s visible steps evenly across seeds.
	2. Plots 1D Marginal Densities for absolute spatial positions.
	3. Plots Error Violin plots (Regressed - Real).
	4. Computes pairwise statistical differences in 3D tracking error.
	"""
	np.random.seed(random_seed)
	
	if "Ablation" in df.columns:
		df = df[df["Ablation"] == ablation].copy()

	# 1. Reconstruct "Step" column and Map Pretraining Type

	# 2. GLOBAL VISIBILITY FILTER
	visible_mask = (
		(df[f"{REAL2D_LBL}_x"] >= -k)
		& (df[f"{REAL2D_LBL}_x"] <= img_max + k)
		& (df[f"{REAL2D_LBL}_y"] >= -k)
		& (df[f"{REAL2D_LBL}_y"] <= img_max + k)
	)
	df_vis = df[visible_mask].copy()
	pt_to_runs = df_vis.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()
	
	df_vis["Distance_From_Center_2D"] = np.sqrt(
			(df_vis[f"{REAL2D_LBL}_x"] - 31.0) ** 2 + (df_vis[f"{REAL2D_LBL}_y"] - 31.0) ** 2
		)

	# 3. Equal Sampling per Seed
	unique_seeds = df_vis["Seed"].unique()
	N = len(unique_seeds)
	steps_per_seed = s // N

	sampled_records = []

	for seed in unique_seeds:
		seed_df = df_vis[df_vis["Seed"] == seed]
		available_steps = seed_df["Step"].unique()

		print(f"{seed} - Available Steps: {len(available_steps)}/{steps_per_seed}")

		if len(available_steps) == 0:
			continue

		replace = len(available_steps) < steps_per_seed
		sampled_steps = np.random.choice(
			available_steps, size=steps_per_seed, replace=replace
		)

		for step in sampled_steps:
			step_df = seed_df[seed_df["Step"] == step]
			if step_df.empty:
				continue

			first_row = step_df.iloc[0]
			real_x, real_y, real_z = (
				first_row[f"{REAL3D_LBL}_x"],
				first_row[f"{REAL3D_LBL}_y"],
				first_row[f"{REAL3D_LBL}_z"],
			)
			dist_center_2d = first_row["Distance_From_Center_2D"]

			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					regr_x = run_row.iloc[0][f"{REGR3D_LBL}_x"]
					regr_y = run_row.iloc[0][f"{REGR3D_LBL}_y"]
					regr_z = run_row.iloc[0][f"{REGR3D_LBL}_z"]

					sampled_records.append(
						{
							"Pretraining_Type": pt,
							"Distance_From_Center_2D": dist_center_2d,
							"Real_X": real_x,
							"Real_Y": real_y,
							"Real_Z": real_z,
							"Regr_X": regr_x,
							"Regr_Y": regr_y,
							"Regr_Z": regr_z,
							"Error_X": regr_x - real_x,
							"Error_Y": regr_y - real_y,
							"Error_Z": regr_z - real_z,
							"Error_3D": np.sqrt(
								(regr_x - real_x) ** 2
								+ (regr_y - real_y) ** 2
								+ (regr_z - real_z) ** 2
							),
						}
					)

	# Convert to DataFrame for powerful Seaborn plotting
	sdf = pd.DataFrame(sampled_records)

	# ==========================================
	# FIGURE 1: 1D Marginal Densities (Positions)
	# ==========================================
	fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5))
	fig1.suptitle("1D Marginal Spatial Distributions (Visible Frames)", fontweight="bold", y=1.05)

	axes_info = [("X", "Real_X", "Regr_X"), ("Y", "Real_Y", "Regr_Y"), ("Z", "Real_Z", "Regr_Z")]

	for i, (axis_name, real_col, regr_col) in enumerate(axes_info):
		# Plot single Ground Truth line (taking from the first PT since real is identical across them)
		real_vals = sdf[sdf["Pretraining_Type"] == list(pt_to_runs.keys())[0]][real_col]
		sns.kdeplot(x=real_vals, ax=axes1[i], color="black", linewidth=2.5, linestyle="--", label="Real 3D Position" if i == 0 else None, zorder=10)

		# Plot Regressed curves
		for pt in pt_to_runs.keys():
			pt_vals = sdf[sdf["Pretraining_Type"] == pt][regr_col]
			sns.kdeplot(x=pt_vals, ax=axes1[i], color=palette.get(pt, "gray"), fill=True, alpha=0.1, linewidth=1.5, label=f"Regr: {pt}" if i == 0 else None)

		axes1[i].set_title(f"{axis_name} Axis Position", fontweight="bold")
		axes1[i].set_xlabel("Meters (m)")
		axes1[i].set_ylabel("Density")
		axes1[i].grid(True, linestyle="--", alpha=0.5)

	axes1[0].legend(title="Pretraining Type", loc="upper left")
	plt.tight_layout()
	#plt.show()
	plt.savefig(os.path.join(PLOT_PATH, f"marginal_1d_distribution_{POSE}_{ablation}.pdf"))


	# ==========================================
	# FIGURE 2: Error Violin Plots
	# ==========================================
	# Melt the dataframe to make violin plotting across axes trivial
	melted_errors = pd.melt(
		sdf,
		id_vars=["Pretraining_Type"],
		value_vars=["Error_X", "Error_Y", "Error_Z"],
		var_name="Axis",
		value_name="Error"
	)
	# Rename axes for cleaner plots
	melted_errors["Axis"] = melted_errors["Axis"].replace({"Error_X": "X Axis", "Error_Y": "Y Axis", "Error_Z": "Z Axis"})

	fig2, ax2 = plt.subplots(figsize=(14, 6))
	sns.violinplot(
		data=melted_errors,
		x="Axis",
		y="Error",
		hue="Pretraining_Type",
		palette=palette,
		inner="quartile",
		linewidth=1.2,
		density_norm="width",
		ax=ax2
	)
	
	# Add a horizontal line at 0 (Perfect Prediction)
	ax2.axhline(0, color="black", linestyle="--", linewidth=2, label="Zero Error (Perfect)")
	ax2.set_title("Directional Tracking Error Distributions (Regressed - Real)", fontweight="bold")
	ax2.set_ylabel("Error Margin (m)")
	ax2.set_xlabel("")
	ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
	
	# Fix legend
	handles, labels = ax2.get_legend_handles_labels()
	ax2.legend(handles=handles, labels=labels, title="Pretraining Type", bbox_to_anchor=(1.02, 1), loc="upper left")
	
	plt.tight_layout()
	#plt.show()
	plt.savefig(os.path.join(PLOT_PATH, f"tracking_error_violin_{POSE}_{ablation}.pdf"))

	# ==========================================
	# STATISTICAL TESTING: Region-Wise Mann-Whitney U
	# (Restricted to Ablation == "full")
	# ==========================================
	print("\n" + "=" * 70)
	print("PAIRWISE STATISTICAL DIFFERENCES IN 3D EUCLIDEAN ERROR")
	print(f"Condition: Ablation == {ablation}")
	print("Test: Mann-Whitney U rank test (Two-sided)")
	print(f"Significance Threshold (Alpha): {alpha}")
	print("=" * 70)

	# 2. Add Eccentricity Regions using d1 and d2 thresholds

	conditions = [
		(sdf["Distance_From_Center_2D"] < d1),
		(sdf["Distance_From_Center_2D"] >= d1)
		& (sdf["Distance_From_Center_2D"] < d2),
		(sdf["Distance_From_Center_2D"] >= d2),
	]
	choices = [
		f"1. Central (<{d1}px)",
		f"2. Mid ({d1}-{d2}px)",
		f"3. Peripheral (>{d2}px)",
	]
	sdf["Eccentricity_Region"] = np.select(
		conditions, choices, default="Unknown"
	)
	#print(sdf["Distance_From_Center_2D"])

	
	# Check real standard deviation vs sample size for 'full' ablation in the Mid region
	mid_full = sdf[sdf["Eccentricity_Region"].str.contains("Mid")]

	print(mid_full.groupby("Pretraining_Type")["Error_3D"].agg(["count", "mean", "std"]))


	pretrains = list(pt_to_runs.keys())

	# Formatter for p-values
	def format_pval(val):
		if pd.isna(val):
			return "---"
		elif val < 0.001:
			return "<0.001 ***"
		elif val < 0.01:
			return f"{val:.3f} ** "
		elif val < alpha:
			return f"{val:.3f} *  "
		else:
			return f"{val:.3f} ns "

	# 3. Compute and display Pairwise Matrix for EACH Eccentricity Region
	region_pvalues = {}

	for region in choices:
		region_df = sdf[sdf["Eccentricity_Region"] == region]

		p_matrix = pd.DataFrame(index=pretrains, columns=pretrains, dtype=float)

		for pt1, pt2 in itertools.combinations(pretrains, 2):
			err1 = region_df[region_df["Pretraining_Type"] == pt1][
				"Error_3D"
			].values
			err2 = region_df[region_df["Pretraining_Type"] == pt2][
				"Error_3D"
			].values

			# Skip if any group lacks enough visible points in this distance region
			if len(err1) < 5 or len(err2) < 5:
				p_matrix.loc[pt1, pt2] = np.nan
				p_matrix.loc[pt2, pt1] = np.nan
				continue

			stat, p_val = mannwhitneyu(err1, err2, alternative="two-sided")
			p_matrix.loc[pt1, pt2] = p_val
			p_matrix.loc[pt2, pt1] = p_val

		# Native Pandas loop to set self-p-value without read-only memory errors
		for pt in pretrains:
			p_matrix.loc[pt, pt] = 1.0

		region_pvalues[region] = p_matrix

		print(f"\n>>> Region: {region} (N = {len(region_df)} visible frames)")
		print(p_matrix.map(format_pval).to_string())
		print("-" * 70)
	
	
	def run_posthoc_tests(sdf: pd.DataFrame, alpha: float = 0.05):
		"""
		Runs post-hoc pairwise comparison tests on 3D Euclidean error:
		1. Tukey's HSD on log-transformed errors (Parametric, accounts for skew).
		2. Dunn's Test with Holm adjustment (Non-parametric alternative).
		"""

		# Add Log-Transformed Error column to handle variance stabilization
		sdf["Log_Error_3D"] = np.log(sdf["Error_3D"] + 1e-6)

		print("=" * 65)
		print(" 1. TUKEY'S HSD TEST (ON LOG-TRANSFORMED 3D ERRORS)")
		print("=" * 65)
		# 1. Print Summary Statistics (Sorted by Mean Error: Best -> Worst)
		summary = sdf.groupby("Pretraining_Type")["Error_3D"].agg(
			Mean="mean",
			Std="std",
			Median="median"
		).sort_values("Mean")
		
		print("\n--- 1. Group Summary Statistics (Lower is Better) ---")
		print(summary.to_string(float_format="%.4f"))

		# 2. Run Tukey's HSD for Pairwise Directional Differences
		tukey = pairwise_tukeyhsd(
			endog=sdf["Log_Error_3D"],
			groups=sdf["Pretraining_Type"],
			alpha=alpha
		)
		
		tukey_df = pd.DataFrame(
			data=tukey._results_table.data[1:], 
			columns=tukey._results_table.data[0]
		)
		
		# Add a clear directional verdict column
		def get_verdict(row):
			if not row["reject"]:
				return "No Significant Difference"
			
			# Since log is monotonic, a lower log mean translates to a lower raw error
			if row["meandiff"] < 0:
				return f"{row['group2']} is BETTER (Lower Error)"
			else:
				return f"{row['group1']} is BETTER (Lower Error)"

		tukey_df["Verdict"] = tukey_df.apply(get_verdict, axis=1)

		print("\n--- 2. Pairwise Comparison Verdicts ---")
		print(tukey_df[["group1", "group2", "meandiff", "p-adj", "reject", "Verdict"]].to_string(index=False, float_format="%.4f"))
		print("-" * 65)

		print("\n" + "=" * 65)
		print(" 2. DUNN'S TEST WITH HOLM CORRECTION (NON-PARAMETRIC POST-HOC)")
		print("=" * 65)
		
		# Run Dunn's test (ideal non-parametric post-hoc following Kruskal-Wallis)
		dunn_matrix = sp.posthoc_dunn(
			sdf,
			val_col="Error_3D",
			group_col="Pretraining_Type",
			p_adjust="holm"
		)
		
		# Formatter for Dunn's output
		def format_pval(val):
			if pd.isna(val): return "---"
			elif val < 0.001: return "<0.001 ***"
			elif val < 0.01: return f"{val:.3f} ** "
			elif val < alpha: return f"{val:.3f} *  "
			else: return f"{val:.3f} ns "

		print(dunn_matrix.map(format_pval).to_string())
		print("=" * 65)

	run_posthoc_tests(sdf)

	compute_distribution_fidelity_metrics(sdf)

	return sdf, region_pvalues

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
		(df[f"{REAL2D_LBL}_x"] >= -k)
		& (df[f"{REAL2D_LBL}_x"] <= img_max + k)
		& (df[f"{REAL2D_LBL}_y"] >= -k)
		& (df[f"{REAL2D_LBL}_y"] <= img_max + k)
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
		(df_vis[f"{REAL3D_LBL}_x"] - df_vis[f"{REGR3D_LBL}_x"]) ** 2
		+ (df_vis[f"{REAL3D_LBL}_y"] - df_vis[f"{REGR3D_LBL}_y"]) ** 2
		+ (df_vis[f"{REAL3D_LBL}_z"] - df_vis[f"{REGR3D_LBL}_z"]) ** 2
	)

	df_vis["Distance_From_Center_2D"] = np.sqrt(
		(df_vis[f"{REAL2D_LBL}_x"] - 31.0) ** 2 + (df_vis[f"{REAL2D_LBL}_y"] - 31.0) ** 2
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
			[f"{REAL3D_LBL}_x", f"{REAL3D_LBL}_y", f"{REAL3D_LBL}_z"]
		].to_numpy()
		regr_pts = group[
			[f"{REGR3D_LBL}_x", f"{REGR3D_LBL}_y", f"{REGR3D_LBL}_z"]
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
		palette=PALETTE, #"Set1",
		height=5,
		aspect=1.2,
		sharey=True,
		hue_order=PALETTE.keys(),
		errorbar='ci' # 'ci', 'sd'
	)

	g.figure.suptitle(
		"Instantaneous 3D Prediction Error by Visual Eccentricity",
		y=1.05,
		fontweight="bold",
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
		ax.tick_params(labelsize=16)

	#plt.grid(True, linestyle="--", alpha=0.6)
	#g.figure.tight_layout()
	#plt.show()
	plt.savefig(os.path.join(PLOT_PATH, f"mean_distance_ablation_{POSE}.pdf"))

	return summary_df, df_vis

def compute_distribution_fidelity_metrics(
    sdf: pd.DataFrame, 
):
    """Computes distribution-level spatial fidelity metrics per Pretraining_Type

    to detect mean-regression/mode collapse.
    """


    results = []

    for pt in sdf["Pretraining_Type"].unique():
        pt_df = sdf[sdf["Pretraining_Type"] == pt]

        # Extract Ground Truth (Real) and Predicted (Regressed) 3D coordinate arrays
        real_3d = pt_df[["Real_X", "Real_Y", "Real_Z"]].values
        regr_3d = pt_df[["Regr_X", "Regr_Y", "Regr_Z"]].values

        # 1. Wasserstein Distance (Per Axis and Aggregate Mean)
        w_x = wasserstein_distance(real_3d[:, 0], regr_3d[:, 0])
        w_y = wasserstein_distance(real_3d[:, 1], regr_3d[:, 1])
        w_z = wasserstein_distance(real_3d[:, 2], regr_3d[:, 2])
        w_3d_mean = np.mean([w_x, w_y, w_z])

        # 2. Variance Ratio (Regressed Var / Real Var)
        # Ratio ~ 1.0 means perfect spatial dynamic range; < 0.5 indicates mean regression
        var_real = np.var(real_3d, axis=0)
        var_regr = np.var(regr_3d, axis=0)
        var_ratio_xyz = var_regr / (var_real + 1e-8)
        var_ratio_mean = np.mean(var_ratio_xyz)

        # 3. Bidirectional 3D Chamfer Distance
        # Pairwise euclidean distance matrix between Real cloud and Regressed cloud
        dist_matrix = cdist(real_3d, regr_3d, metric="euclidean")
        min_real_to_regr = np.min(dist_matrix, axis=1)  # For each real point, min dist to regr
        min_regr_to_real = np.min(dist_matrix, axis=0)  # For each regr point, min dist to real
        chamfer_dist = np.mean(min_real_to_regr**2) + np.mean(
            min_regr_to_real**2
        )

        results.append(
            {
                "Pretraining_Type": pt,
                "Mean_3D_Error": pt_df["Error_3D"].mean(),
                "Wasserstein_3D": w_3d_mean,
                "Variance_Ratio": var_ratio_mean,
                "Chamfer_Distance": chamfer_dist,
            }
        )

    res_df = pd.DataFrame(results).sort_values("Mean_3D_Error")

    print("\n" + "=" * 70)
    print(f"QUANTITATIVE DISTRIBUTION FIDELITY METRICS")
    print("=" * 70)
    print("Metric Interpretations:")
    print(" - Variance Ratio: Goal = 1.0. (< 0.6 indicates Mean Regression)")
    print(" - Wasserstein 3D: Lower is better (Measures distribution overlap)")
    print(" - Chamfer Dist : Lower is better (Penalizes missing spatial tails)")
    print("-" * 70)
    print(res_df.to_string(index=False, float_format="%.4f"))
    print("=" * 70)

    return res_df

# Example Usage:
# run_to_pretrain_dict = {
#     '3be45b56': 'mocap', 'd21aa7fc': 'attn', 
#     '957a9fb7': 'rand_multi', '1711f046': 'untrained', 'a49e2127': 'e2e'
# }
# summary, _ = analyze_ablation_and_eccentricity(df, run_to_pretrain_dict, d1=10, d2=25)

def main():
	
	run_to_pretrain_dict = {
		run_id: name for name, run_id_list in RUN_ID_DICT.items() for run_id in run_id_list
	} 

	df = pd.read_parquet(TRAJ_PATH)

	df = df.rename(
		columns={
			's': "Seed", 'w': "Weights",
			'fp': "FieldParams", 'jp': "JointParams", 'np': "NoiseParam",
			'tp': "ToysPath", 'sp': 'SamplePeriod', 'fs': "FrameSkip", 'mp': "Pose",
			'h': "Handedness"
   		}
	)
	
	if "Step" not in df.columns:
		df["Step"] = df.groupby(["Seed", "Run_ID", "Traj_ID", "Ablation"]).cumcount()
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain_dict)

	print(df)

	
	# 1. Filter strictly for pose
	if "Pose" in df.columns and POSE is not None:
		df = df[df["Pose"] == POSE]# .copy()

	os.makedirs(PLOT_PATH, exist_ok=True)



	#stats = analyze_and_plot_toy_regression(df, 10, max_runs_to_plot=5)
	#print(compute_advanced_3d_metrics(df, k=5, img_max=63))


	stats, _= analyze_ablation_and_eccentricity(df, run_to_pretrain_dict, d1=4, d2=8)


	for ablation in df["Ablation"].unique():
		print('*'*10, f" Ablation {ablation} ", '*'*10)
		analyze_spatial_distributions_and_errors(df, run_to_pretrain_dict, palette=PALETTE, s=10000, d1=4, d2=8, ablation=ablation)

if __name__ == "__main__":
	main()