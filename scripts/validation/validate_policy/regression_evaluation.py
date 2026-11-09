"""General evaluation pipeline for analysing 3D regression performances (with masking)"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import os

import scikit_posthocs as sp
from scipy.stats import wasserstein_distance, kruskal
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.spatial.distance import cdist
from typing import List
import bambi as bmb
import arviz as az
import matplotlib.lines as mlines


plt.style.use("./plot.mplstyle")

POSE = None # "sit" # "sup" # "sit", None
REGR_TYPE = "dist-multi-2d" # "toy", "dist", dist-multi""

if REGR_TYPE == "toy":

	TRAJ_PATH = "results/toypos_nrmlz"

	PLOT_PATH = "plots_local/toypos_nrmlz"

	REAL3D_LBL = "real_toy3d"
	REGR3D_LBL = "regr_toy3d"

	REAL2D_LBL = "real_toy2d" # used for masking
	REGR2D_LBL = "regr_toy2d" # used for masking

	RUN_ID_DICT = {
		'Oracle': 		["d7e2b5c0","5f050627","4188d496","017b9c94","f5b48680","cdb6fc21","8ce403cd","45a69a47","625e02b1","eb855aba","cfe0e929","feb79315","a979fa79","f3c79bc9","6bcc5c9b"],
		'Canalized': 	["390fd969","10bfc061","fe3b611f","a047c08b","bab62786","4dadd816","30bb9cd8","ad1b1280","489e693b","ef194a6f","00a24abf","75d83e19","fb1cda47","04d0f76a","69425556"],
		'Agnostic':		["eb2f1d2d","a7b90d1f","535d3826","c9c24335","8451de16","edb83c54","1ff3f302","41033fa6","4425549b","3596015f","e26681cf","cffafe7c","15ed7316","bbc0f36e","4b4acf3c"],
		'Untrained':	["70040acf","927d87e3","81c8b950","6517ce51","11cb29d6"],
		'End2End':		["45b0aec8","3a3aaf3a","4d666153","6dc617f7","fc496119"]
	}



elif "dist" in REGR_TYPE:

	_PATH_SFX = "toy"+REGR_TYPE

	TRAJ_PATH = "results/"+_PATH_SFX

	PLOT_PATH = "plots_local/"+_PATH_SFX

	REAL3D_LBL = "real_dist"
	REGR3D_LBL = "regr_dist"

	REAL2D_LBL = "real_toy2d" # used for masking
	#REAL2D_LBL = ["real_toy2d","real_hand2d"] # used for masking
	REGR2D_LBL = "regr_toy2d" # used for masking

	if "multi" in REGR_TYPE:
		RUN_ID_DICT = {
			'Canalizing': 	
			{
				"6265dd63": ["f25337e9","b30fc847","0c8fe240","8c888a51","fac9ca72"],
				"374ab057": ["5cd78527","da3cafd0","54abc721","d4c5f55d","99bc43b0"],
				"60016d19": ["d3f97286","210a0fcd","2c74d5a6","b913638e","6578424f"]
			},
			#'Oracle': 
			#{
			#	"ed5d7663": ["840434dd","4211cafa","42eff63b","b644a672","c8315c1d"],
			#	"0d54c27b": ["941f9c03","0af78153","d67b26a2","87744185","af7fad29"],
			#	"5a1cca96":	["e66866a2","e68f1cdc","b6c0a324","4167a6f0","ac351b83"],
			#},
			#'Agnostic':		
			#{
			#	"3b08e600": ["62fc2f69","fd539dcb","72270952","53613956","11f74970"],
			#	"6382cb6e": ["5576b36e","1346b089","3bfac0fc","6235fb74","1042c42d"],
			#	"40595d64": ["53c82f80","8519a12b","dfd22932","6787ffe2","e2dcd6ef"]
			#},
			#'Unimodal':		
			#{
			#	"b1da65bf": ["c29ef055","3672583b","435f961f","1e423e98","23b1a3c3"],  
			#	"e43de29b": ["45de4372","f4d70f3f","82c22e58","1893909d","037937a2"],
			#	"de9aa573": ["8d6ade28","5f9c34af","91d61a03","a7f55d65","8fa15440"]
			#},
			'Untrained':
			{
				"00000000": ["35d878b5","de35afa2","fda3f1af","caa1854c","d1d92cba"],
				"11111111": ["51e5b8bf","27c6a563","ef47a385","f4e0cfe3","38cd2c10"],
				"22222222": ["8a0ae795","d1eca7e7","1f304457","02266e90","935b0691"]
			},
			'End2End':
			{
				"00000000": ["2b17efca","168cd0d1","b417f250","63530bed","4aa748be"],
				"11111111": ["d65bd282","e041004f","dd77e056","c9acaf40","d6ef6f76"],
				"22222222": ["7e95b474","a7147f6a","22ee1e4d","ae297f40","c7ef273b"]
			}		
		}

	else:

		RUN_ID_DICT = {
				'Oracle': 		['db282412', 'b5b7f17a', 'f1796fe1', '47d062ea', 'e53a9f62',
								'd7b27cb5', '2622fa20', '6156e3d9', '8c022f38', '8d0a581c',
								'13de400b', '306c49bf', '81825f90', '31ea4f80', 'bbf730f0'],
				'Canalizing': 	['f3dafa54', '4d45f570', 'e0d7cf29', 'b577f502', 'c0a4b75f',
								'f5b83aea', '512dd6ac', '90650b7f', '144c045a', 'fd96a00e',
								'c48b61fb', 'b2844033', '30211ed4', '2b774ec9', '73327155'],
				'Agnostic':		['66a046dd', '7c61e413', 'e741f260', '26e5dcc9', '48d50a01',
								'93e3c933', '7f0b4e49', '12e4f7fa', 'db79b327', 'd2ce4c7d',
								'7d868fdd', '31a33c9d', '7da81445', '6841e989', '109ff303'],

				'Unimodal':		['941e8458', '1f2c3ea4', 'bb590e89', 'a692c55a', 'e33c64a8',  
								'4e844e0f', 'e876b3ae', '338bc6b6', '42c257b2', '1c2670a4',
								'caf78c6c', 'c4a9a7a3', 'e7e844d9', '42e7158e', 'aadb9b9f'],
				'Untrained':	['4dd7ef5a', 'd23a5cc3', 'a09830a8', 'cfbd0976', 'b4570c76'],
				'End2End':		['10533d44', '8b10503f', 'f21970d1', 'ffa464ce', '427d68c0']
			}

		


PALETTE = {
	'Canalizing': 	"#0072B2",
	#'Agnostic': 	"#009E73",
	#'Oracle': 		"#D55E00",
	#'Unimodal':		"#7570B3",
	'Untrained': 	"#555533",
	'End2End': 		"#999933"
}

def preprocess_dataframe(df: pd.DataFrame, run_to_pretrain: dict, mask_labels: str | List[str], k: float | List[float] = 5.0, img_max: float = 63.0, d1: float = 4.0, d2: float = 8.0) -> pd.DataFrame:
	"""
	Centralized preprocessing function to compute errors, visibility, distances,
	and eccentricity regions *once* across the entire DataFrame, eliminating redundancy.
	"""
	df = df.copy()
	
	# Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain)

	# Reconstruct Step if missing
	if "Step" not in df.columns:
		df["Step"] = df.groupby(["Run_ID", "Traj_ID", "Ablation"]).cumcount()

	# GLOBAL VISIBILITY FILTER
	if isinstance(mask_labels, str):
		mask_labels = [mask_labels]

	if isinstance(k, (int, float)):
		k = [k,]*len(mask_labels)
	else:
		assert len(k) == len(mask_labels), f"Got {len(mask_labels)} labels for masking and {k} tolerances for masking."

	visible_mask = pd.Series([True]*len(df))
	for lbl_2d, tol in zip(mask_labels, k):

		visible_mask &= (
				(df[f"{lbl_2d}_x"] >= -tol)
			& 	(df[f"{lbl_2d}_x"] <= img_max + tol)
			& 	(df[f"{lbl_2d}_y"] >= -tol)
			& 	(df[f"{lbl_2d}_y"] <= img_max + tol)
		)
	
	df = df[visible_mask].copy()

	# Vectorized 3D Error
	df["Error_3D"] = np.sqrt(
		(df[f"{REAL3D_LBL}_x"] - df[f"{REGR3D_LBL}_x"]) ** 2
		+ (df[f"{REAL3D_LBL}_y"] - df[f"{REGR3D_LBL}_y"]) ** 2
		+ (df[f"{REAL3D_LBL}_z"] - df[f"{REGR3D_LBL}_z"]) ** 2
	)

	df["Error_2D"] = np.sqrt(
		(df[f"{REAL2D_LBL}_x"] - df[f"{REGR2D_LBL}_x"]) ** 2
		+ (df[f"{REAL2D_LBL}_y"] - df[f"{REGR2D_LBL}_y"]) ** 2
	)

	df["Distance_From_Center_2D"] = np.sqrt(
		(df[f"{REAL2D_LBL}_x"] - 31.0) ** 2 + (df[f"{REAL2D_LBL}_y"] - 31.0) ** 2
	)

	# Eccentricity Binning
	choices = [
		f"Fovea (<{d1}px)",
		f"Parafovea ({d1}-{d2}px)",
		f"Periphery (>{d2}px)",
	]
	conditions = [
		(df["Distance_From_Center_2D"] < d1),
		(df["Distance_From_Center_2D"] >= d1) & (df["Distance_From_Center_2D"] < d2),
		(df["Distance_From_Center_2D"] >= d2),
	]
	df["Eccentricity_Region"] = np.select(conditions, choices, default="Unknown")

	return df


def analyze_ablation_and_eccentricity(df_vis: pd.DataFrame, d1: float = 4.0, d2: float = 8.0):
	"""
	Evaluates 3D tracking across ablation modes and visualizes error relative to eccentricity.
	"""
	print("\n================ TOTAL VISIBLE STEPS ================")
	steps_summary = (
		df_vis.groupby(["Pretraining_Type", "Ablation"])
		.size()
		.reset_index(name="Valid_Visible_Frames")
	)
	print(steps_summary.to_string(index=False))

	# Compute Trajectory-Level Metrics efficiently
	trajectory_results = []
	group_cols = ["Pretraining_Type", "Ablation", "Run_ID", "Traj_ID"]

	for (pretrain, ablation, run_id, seed), group in df_vis.groupby(group_cols):
		if len(group) < 2:
			continue

		real_pts = group[[f"{REAL3D_LBL}_x", f"{REAL3D_LBL}_y", f"{REAL3D_LBL}_z"]].to_numpy()
		regr_pts = group[[f"{REGR3D_LBL}_x", f"{REGR3D_LBL}_y", f"{REGR3D_LBL}_z"]].to_numpy()

		# Chamfer Distance
		dist_matrix = cdist(real_pts, regr_pts, metric="euclidean")
		chamfer_dist = np.mean(np.min(dist_matrix, axis=1) ** 2) + np.mean(np.min(dist_matrix, axis=0) ** 2)

		# Volume Ratio
		cov_real = np.cov(real_pts, rowvar=False)
		cov_regr = np.cov(regr_pts, rowvar=False)
		vol_ratio = (np.linalg.det(cov_regr) + 1e-12) / (np.linalg.det(cov_real) + 1e-12)

		trajectory_results.append({
			"Pretraining_Type": pretrain,
			"Ablation": ablation,
			"Run_ID": run_id,
			"Visible_Steps": len(group),
			"Chamfer_Distance": chamfer_dist,
			"Volume_Ratio": vol_ratio,
			"Mean_3D_Error": group["Error_3D"].mean(),
			"Median_3D_Error": group["Error_3D"].median(),
		})

	metrics_df = pd.DataFrame(trajectory_results)

	summary_df = (
		metrics_df.groupby(["Pretraining_Type", "Ablation"])
		.agg(
			Mean_Chamfer=("Chamfer_Distance", "mean"),
			Mean_Volume_Ratio=("Volume_Ratio", "mean"),
			Std_Volume_Ratio=("Volume_Ratio", "std"),
			Mean_3D_Error=("Mean_3D_Error", "mean"),
			Std_3D_Error=("Mean_3D_Error", "std"),
			Median_3D_Error=("Median_3D_Error", "mean"),
			Std_Median_3D_Error=("Median_3D_Error", "std"),
		)
		.reset_index()
	)

	print("\n================ ABLATION SUMMARY (VISIBLE FRAMES ONLY) ================")
	print(summary_df.to_string(index=False, float_format="%.4f"))

	# Plotting Eccentricity vs 3D Error
	n_ablations = df_vis["Ablation"].nunique()
	col_param = "Ablation" if n_ablations > 1 else None
	n_pretrains = df_vis["Pretraining_Type"].nunique()
	markers = ["o", "s", "D", "X", "^", "v"][:n_pretrains]
	#choices = [f"1. Central (<{d1}px)", f"2. Mid ({d1}-{d2}px)", f"3. Peripheral (>{d2}px)"]
	choices = [
		f"Fovea (<{d1}px)",
		f"Parafovea ({d1}-{d2}px)",
		f"Periphery (>{d2}px)",
	]

	estimator = "median"
	g = sns.catplot(
		data=df_vis,
		x="Eccentricity_Region",
		y="Error_3D",
		estimator=estimator,
		hue="Pretraining_Type",
		col=col_param,
		kind="point",
		dodge=0.4,
		markers=markers,
		linestyle=":",
		err_kws={"linewidth": 1.5},
		order=choices,
		palette=PALETTE,
		height=5,
		aspect=1.2,
		capsize=0.03,
		sharey=True,
		hue_order=PALETTE.keys(),
		errorbar=('pi',50)
	)

	g.figure.suptitle("Instantaneous 3D Prediction Error by Visual Eccentricity", y=1.05, fontweight="bold")
	g.set_axis_labels("", "")
	g.legend.set_title("Condition")
	
	if n_ablations > 1:
		g.set_titles("Ablation: {col_name}")

	label_offsets = [[7, 0], [0, -17], [-7, 0]]
	for ax in g.axes.flatten():
		ax.grid(True, linestyle="--", alpha=0.6)
		ax.tick_params(labelsize=14)
		ax.set_xticklabels([
			f"Fovea (<{int(d1)}px)",
			f"Parafovea ({int(d1)}-{int(d2)}px)",
			f"Periphery (>{int(d2)}px)"
		])


		for label, offset in zip(ax.get_xticklabels(), label_offsets):

			label.set_transform(
				label.get_transform() + plt.matplotlib.transforms.ScaledTranslation(offset[0]/72, offset[1] / 72, ax.figure.dpi_scale_trans)
			)

		# elongate central tick to reach downward shifted label
		ticks = ax.xaxis.get_major_ticks()
		ticks[1].tick1line.set_markersize(21)  # Default size is typically 3.5 to 6
		
	g.figure.supxlabel("2D Distance from Frame Center", y=-0.1)
	g.figure.supylabel(f"{estimator.capitalize()} 3D Error (m)", x=0.005)

	plt.savefig(os.path.join(PLOT_PATH, f"{estimator}_distance_ablation_{POSE}_{len(REAL2D_LBL)}.pdf"))
	plt.close()

	return summary_df

def plot_single_ablation_3d_error(
	df_ablation: pd.DataFrame,
	palette: dict = None,
	ablation="Full",
	dunn_matrix: pd.DataFrame | list = None,
	alpha: float = 0.05,
	max_strip_points: int = 150,
):
	"""Generates a violin plot with trajectory-aggregated stripplot points for 3D Error under a specific ablation condition."""
	# Filter for single ablation

	# Determine Pretraining Order
	if palette is not None:
		policy_order = [p for p in palette.keys() if p in df_ablation["Pretraining_Type"].unique()]
	else:
		policy_order = list(df_ablation["Pretraining_Type"].unique())
		palette = sns.color_palette()
	# 1. Aggregate to Trajectory-Level Medians for a clean stripplot
	traj_summary = (
		df_ablation.groupby(["Pretraining_Type", "Run_ID", "Traj_ID"])["Error_3D"]
		.median()
		.reset_index(name="median_traj_error")
	)


	# Subsample if trajectory count is still too dense
	if len(traj_summary) > max_strip_points * len(policy_order):
		traj_summary = (
			traj_summary.groupby("Pretraining_Type", group_keys=True)
			.apply(lambda x: x.sample(min(len(x), max_strip_points), random_state=42))
		)

	fig, ax = plt.subplots(figsize=(8, 5))

	# 2. Violin Plot (Distribution of Frame-Level 3D Error)
	sns.violinplot(
		data=df_ablation,
		x="Pretraining_Type",
		y="Error_3D",
		order=policy_order,
		palette=palette,
		ax=ax,
		cut=0,
		inner="quartile",
		alpha=0.6,
		linewidth=1.2,
		density_norm="width",
	)

	# 3. Stripplot (Trajectory-Level Medians Overlaid)
	sns.stripplot(
		data=traj_summary,
		x="Pretraining_Type",
		y="median_traj_error",
		order=policy_order,
		ax=ax,
		color="black",
		alpha=0.5,
		size=4,
		jitter=0.2,
	)

	# Labels and Titles
	ax.set_ylabel("Instantaneous 3D Error (m)", fontweight="bold")
	ax.set_xlabel("Pretraining Type", fontweight="bold")
	ax.set_title(f"3D Prediction Error Distribution (Ablation: {ablation})", fontweight="bold", pad=12)
	ax.grid(True, axis="y", linestyle=":", alpha=0.6)

	# Keep X-tick labels horizontal
	ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center")

	# Optional: Significance Brackets (if KS or Post-hoc results passed)
	# ==========================================
	# ADD HORIZONTAL SIGNIFICANCE BRACKETS (DUNN MATRIX)
	# ==========================================
	if dunn_matrix is not None:
		def p_to_stars(p_val):
			if p_val < 0.001:
				return "***"
			elif p_val < 0.01:
				return "**"
			elif p_val < alpha:
				return "*"
			else:
				return "ns"

		# Map policy names to x-axis numeric coordinates
		x_map = {policy: idx for idx, policy in enumerate(policy_order)}

		# Determine Y-spacing for brackets above data
		y_max = df_ablation["Error_3D"].quantile(0.98)
		y_span = df_ablation["Error_3D"].max() - df_ablation["Error_3D"].min()
		bracket_h = y_span * 0.02
		step_h = y_span * 0.06
		current_y = y_max + y_span * 0.04

		# Iterate over unique pairs (upper triangle of matrix)
		policies = [p for p in dunn_matrix.columns if p in x_map]
		
		for i in range(len(policies)):
			for j in range(i + 1, len(policies)):
				p1, p2 = policies[i], policies[j]
				pval = dunn_matrix.loc[p1, p2]
				
				stars = p_to_stars(pval)
				# Skip non-significant pairs to prevent visual clutter
				if stars == "ns":
					continue

				x1, x2 = sorted([x_map[p1], x_map[p2]])

				# Draw horizontal bracket and end ticks
				ax.plot(
					[x1, x1, x2, x2],
					[current_y, current_y + bracket_h, current_y + bracket_h, current_y],
					lw=1.2,
					c="black",
				)
				
				# Annotate stars above bracket
				ax.text(
					(x1 + x2) * 0.5,
					current_y + bracket_h,
					stars,
					ha="center",
					va="bottom",
					color="black",
					fontsize=10,
					fontweight="bold",
				)
				
				current_y += step_h

		ax.set_ylim(top=current_y + y_span * 0.02)
		
	plt.tight_layout()
	plt.savefig(os.path.join(PLOT_PATH, f"median_overall_{ablation}_{POSE}_{len(REAL2D_LBL)}.pdf"))
	plt.close()

	return fig


def analyze_spatial_distributions_and_errors(
	df_ablation: pd.DataFrame,
	palette: dict,
	s: int = 1000,
	random_seed: int = 42,
	alpha: float = 0.05,
	ablation="full"
):
	"""
	Optimized sampling and post-hoc evaluation per ablation condition.
	"""
	np.random.seed(random_seed)
	pt_to_runs = df_ablation.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()

	# Optimized Trajectory-Stratified Sampling
	unique_seeds = df_ablation["Traj_ID"].unique()
	N = len(unique_seeds)
	steps_per_seed = max(1, s // N)

	sampled_records = []
	for seed in unique_seeds:
		seed_df = df_ablation[df_ablation["Traj_ID"] == seed]
		available_steps = seed_df["Step"].unique()
		if len(available_steps) == 0:
			continue

		sampled_steps = np.random.choice(
			available_steps, size=min(steps_per_seed, len(available_steps)), replace=False
		)

		for step in sampled_steps:
			step_df = seed_df[seed_df["Step"] == step]
			if step_df.empty:
				continue

			first_row = step_df.iloc[0]
			real_coords = {
				"Real_X": first_row[f"{REAL3D_LBL}_x"],
				"Real_Y": first_row[f"{REAL3D_LBL}_y"],
				"Real_Z": first_row[f"{REAL3D_LBL}_z"],
			}
			dist_center_2d = first_row["Distance_From_Center_2D"]

			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					r_row = run_row.iloc[0]
					regr_coords = {
						"Regr_X": r_row[f"{REGR3D_LBL}_x"],
						"Regr_Y": r_row[f"{REGR3D_LBL}_y"],
						"Regr_Z": r_row[f"{REGR3D_LBL}_z"],
					}
					err_x = regr_coords["Regr_X"] - real_coords["Real_X"]
					err_y = regr_coords["Regr_Y"] - real_coords["Real_Y"]
					err_z = regr_coords["Regr_Z"] - real_coords["Real_Z"]

					sampled_records.append({
						"Pretraining_Type": pt,
						"Distance_From_Center_2D": dist_center_2d,
						**real_coords,
						**regr_coords,
						"Error_X": err_x,
						"Error_Y": err_y,
						"Error_Z": err_z,
						"Error_3D": np.sqrt(err_x**2 + err_y**2 + err_z**2),
					})

	sdf = pd.DataFrame(sampled_records)
	if sdf.empty:
		print(f"Warning: No records sampled for ablation {ablation}.")
		return

	# ==========================================
	# FIGURE 1: 1D Marginal Densities
	# ==========================================
	#fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5))
	#fig1.suptitle(f"1D Marginal Spatial Distributions ({ablation})", fontweight="bold", y=1.05)
	#axes_info = [("X", "Real_X", "Regr_X"), ("Y", "Real_Y", "Regr_Y"), ("Z", "Real_Z", "Regr_Z")]
#
	#first_pt = list(pt_to_runs.keys())[0]
	#for i, (axis_name, real_col, regr_col) in enumerate(axes_info):
	#	real_vals = sdf[sdf["Pretraining_Type"] == first_pt][real_col]
	#	sns.kdeplot(x=real_vals, ax=axes1[i], color="black", linewidth=2.5, linestyle="--", label="Real 3D" if i == 0 else None, zorder=10)
#
	#	for pt in pt_to_runs.keys():
	#		pt_vals = sdf[sdf["Pretraining_Type"] == pt][regr_col]
	#		sns.kdeplot(x=pt_vals, ax=axes1[i], color=palette.get(pt, "gray"), fill=True, alpha=0.1, linewidth=1.5, label=f"Regr: {pt}" if i == 0 else None)
#
	#	axes1[i].set_title(f"{axis_name} Axis Position", fontweight="bold")
	#	axes1[i].set_xlabel("Meters (m)")
	#	axes1[i].set_ylabel("Density")
	#	axes1[i].grid(True, linestyle="--", alpha=0.5)
#
	#axes1[0].legend(title="Pretraining Type", loc="upper left")
	#plt.tight_layout()
	#plt.savefig(os.path.join(PLOT_PATH, f"marginal_1d_distribution_{POSE}_{ablation}_{len(REAL2D_LBL)}.pdf"))
	#plt.close()

	# ==========================================
	# FIGURE 2: Error Violin Plots
	# ==========================================
	#melted_errors = pd.melt(
	#	sdf,
	#	id_vars=["Pretraining_Type"],
	#	value_vars=["Error_X", "Error_Y", "Error_Z"],
	#	var_name="Axis",
	#	value_name="Error"
	#)
	#melted_errors["Axis"] = melted_errors["Axis"].replace({"Error_X": "X Axis", "Error_Y": "Y Axis", "Error_Z": "Z Axis"})
#
	#fig2, ax2 = plt.subplots(figsize=(14, 6))
	#sns.violinplot(
	#	data=melted_errors, x="Axis", y="Error", hue="Pretraining_Type",
	#	palette=palette, inner="quartile", linewidth=1.2, density_norm="width", ax=ax2
	#)
	#ax2.axhline(0, color="black", linestyle="--", linewidth=2, label="Zero Error")
	#ax2.set_title(f"Directional Tracking Error Distributions ({ablation})", fontweight="bold")
	#ax2.set_ylabel("Error Margin (m)")
	#ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
	#
	#handles, labels = ax2.get_legend_handles_labels()
	#ax2.legend(handles=handles, labels=labels, title="Pretraining Type", bbox_to_anchor=(1.02, 1), loc="upper left")
	#plt.tight_layout()
	#plt.savefig(os.path.join(PLOT_PATH, f"tracking_error_violin_{POSE}_{ablation}_{len(REAL2D_LBL)}.pdf"))
	#plt.close()

	# ==========================================
	# STATISTICAL POST-HOC TESTING (Dunn)
	# ==========================================
	
	
	def format_pval(val):
		if pd.isna(val): return "---"
		elif val < 0.001: return "<0.001 ***"
		elif val < 0.01: return f"{val:.3f} ** "
		elif val < alpha: return f"{val:.3f} *  "
		else: return f"{val:.3f} ns "

	# Aggregate to trajectory level FIRST
	traj_medians = (
		#df_ablation.groupby(["Pretraining_Type", "Run_ID", "Traj_ID"])["Error_3D"]
		#df_ablation.groupby(["Pretraining_Type", "Run_ID"])["Error_3D"]
		df_ablation.groupby(["Pretraining_Type", "Run_ID"])["Error_3D"]
		.median()
		.reset_index()
	)

	# Run Kruskal-Wallis & Dunn's on the aggregated trajectory medians
	kw_stat, kw_pvalue = kruskal(
		*[group["Error_3D"].values for _, group in traj_medians.groupby("Pretraining_Type")]
	)

	print("\n" + "=" * 65)
	print(f" OMNIBUS TEST: KRUSKAL-WALLIS ({ablation.upper()}) ({str(POSE).upper()})")
	print("=" * 65)
	print(f"H-statistic: {kw_stat:.4f}")
	print(f"p-value    : {kw_pvalue:.4e}")

	if kw_pvalue < alpha:
		print(
			f"Result     : SIGNIFICANT (p < {alpha}). Proceeding to Dunn's post-hoc test."
		)
		print("=" * 65)

		# 2. Run Dunn's test
		dunn_matrix = sp.posthoc_dunn(
			sdf, val_col="Error_3D", group_col="Pretraining_Type", p_adjust="holm"
		)
		print("\n--- DUNN'S TEST WITH HOLM CORRECTION ---")
		print(dunn_matrix.map(format_pval).to_string())
	else:
		print(
			f"Result     : NOT SIGNIFICANT (p >= {alpha}). Pretraining types do not differ significantly."
		)
		dunn_matrix = None

	# ==========================================
	# DISTRIBUTION FIDELITY METRICS
	# ==========================================
	results = []
	for pt in sdf["Pretraining_Type"].unique():
		pt_df = sdf[sdf["Pretraining_Type"] == pt]
		real_3d = pt_df[["Real_X", "Real_Y", "Real_Z"]].values
		regr_3d = pt_df[["Regr_X", "Regr_Y", "Regr_Z"]].values

		w_3d_mean = np.mean([wasserstein_distance(real_3d[:, i], regr_3d[:, i]) for i in range(3)])
		var_ratio_mean = np.mean(np.var(regr_3d, axis=0) / (np.var(real_3d, axis=0) + 1e-8))

		dist_matrix = cdist(real_3d, regr_3d, metric="euclidean")
		chamfer_dist = np.mean(np.min(dist_matrix, axis=1)**2) + np.mean(np.min(dist_matrix, axis=0)**2)

		results.append({
			"Pretraining_Type": pt,
			"Median_3D_Error": pt_df["Error_3D"].median(),
			"Mean_3D_Error": pt_df["Error_3D"].mean(),
			"Wasserstein_3D": w_3d_mean,
			"Variance_Ratio": var_ratio_mean,
			"Chamfer_Distance": chamfer_dist,
		})

	res_df = pd.DataFrame(results).sort_values("Median_3D_Error")
	print(f"\nQUANTITATIVE DISTRIBUTION FIDELITY METRICS ({ablation.upper()})")
	print(res_df.to_string(index=False, float_format="%.4f"))
	print("=" * 70)

	return dunn_matrix
def icc1(df, group_col, value_col):
	groups = df.groupby(group_col)[value_col]
	k = groups.size().mean()  # avg group size (5, if balanced)
	grand_mean = df[value_col].mean()
	
	ms_between = groups.apply(lambda g: len(g) * (g.mean() - grand_mean)**2).sum() / (groups.ngroups - 1)
	ms_within = groups.apply(lambda g: ((g - g.mean())**2).sum()).sum() / (len(df) - groups.ngroups)
	
	return (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)

def per_group_ICC(df):
	df_agg = (
		df
		.groupby(["Pretraining_Type", "Backbone_ID", "Run_ID"])["Error_3D"]
		.median()  # or mean, whichever matches your KW aggregation choice
		.reset_index()
	)
	print('*'*5, f" ICC1 ", '*'*5)
	for cond, sub in df_agg.groupby("Pretraining_Type"):
		print(cond, icc1(sub, group_col="Backbone_ID", value_col="Error_3D"))

	print("-"*20)

def plot_lmm_model(model, results, conditional):
	preds_df = bmb.interpret.predictions(
		model, results, conditional
	)

	# Convert categorical columns to plain strings to avoid pandas indexing issues
	preds_df["Pretraining_Type"] = preds_df["Pretraining_Type"].astype(str)
	preds_df["Ablation"] = preds_df["Ablation"].astype(str)

	MARKERS = {
		"Full": "o",  # Circle
		"No-PPC": "s",  # Square
		"No-Vis": "^",  # Triangle
	}

	# Determine ordered categories present in data
	pretrain_order = [
		pt
		for pt in [
			"Canalizing",
			"Agnostic",
			"Oracle",
			"Unimodal",
			"Untrained",
			"End2End",
		]
		if pt in preds_df["Pretraining_Type"].values
	]
	ablation_order = [
		ab
		for ab in ["Full", "No-Vis", "No-PPC"]
		if ab in preds_df["Ablation"].values
	]

	# 3. Setup figure layout
	fig, ax = plt.subplots(figsize=(9, 5.5))

	# Compute horizontal offsets for ablation markers per x-tick
	n_ablations = len(ablation_order)
	offsets = np.linspace(-0.18, 0.18, n_ablations)
	ablation_offsets = dict(zip(ablation_order, offsets))

	# 4. Plot each estimate with corresponding color and marker
	for i, pt in enumerate(pretrain_order):
		pt_color = PALETTE.get(pt, "#333333")

		for ab in ablation_order:
			sub = preds_df[
				(preds_df["Pretraining_Type"] == pt) & (preds_df["Ablation"] == ab)
			]
			if sub.empty:
				continue

			row = sub.iloc[0]
			x_pos = i + ablation_offsets[ab]
			y_val = 		np.exp(row["estimate"])
			y_err_lower = 	y_val - np.exp(row["lower_3.0%"])
			y_err_upper = 	np.exp(row["upper_97.0%"]) - y_val
			marker = MARKERS.get(ab, "o")

			ax.errorbar(
				x=x_pos,
				y=y_val,
				yerr=[[y_err_lower], [y_err_upper]],
				fmt=marker,
				color=pt_color,
				ecolor=pt_color,
				markersize=8,
				capsize=4,
				capthick=1.2,
				elinewidth=1.5,
				zorder=3,
			)

	# 5. Format axes, grid, and labels
	ax.set_xticks(range(len(pretrain_order)))
	ax.set_xticklabels(pretrain_order)
	ax.set_xlabel("Condition", labelpad=8)
	ax.set_ylabel(r"$\Delta d_{\text{TH}} (m)$")
	ax.grid(True, linestyle=":", alpha=0.6, zorder=1)
	ax.set_title(r"Posterior $\Delta d_{\text{TH}}$ Distribution")
	#ax.set_ylim(0.2,0.7)

	# 6. Build exterior legends
	# Legend 1: Ablation Markers (Shape)
	marker_handles = [
		mlines.Line2D(
			[],
			[],
			color="gray",
			marker=MARKERS[ab],
			linestyle="None",
			markersize=8,
			label=ab,
		)
		for ab in ablation_order
	]
	leg_marker = ax.legend(
		handles=marker_handles,
		title="Ablation",
		#title_fontweight="bold",
		bbox_to_anchor=(1.02, 1.0),
		loc="upper left",
		frameon=True,
	)
	ax.add_artist(leg_marker)

	# Legend 2: Pretraining Type (Color)
	color_handles = [
		mlines.Line2D(
			[],
			[],
			color=PALETTE[pt],
			marker="o",
			linestyle="None",
			markersize=8,
			label=pt,
		)
		for pt in pretrain_order
	]
	ax.legend(
		handles=color_handles,
		title="Condition",
		#title_fontweight="bold",
		bbox_to_anchor=(1.02, 0.58),
		loc="upper left",
		frameon=True,
	)
	return fig, ax
def plot_lmm_spatial_facets(model, results):
    # 1. Generate predictions using conditional faceting natively handled by Bambi
    # This automatically structures the output dataframe with the correct category labels
    preds_df = bmb.interpret.predictions(
        model, 
        results, 
        conditional=["Pretraining_Type", "Ablation", "Eccentricity_Region"]
    )
    
    # Debug print to verify exact column names generated by your model version
    print("Columns returned by predictions:", preds_df.columns)
    print("Unique values in region column:", preds_df.select_dtypes(include=['object', 'category']).columns)

    MARKERS = {
        "Full": "o",     # Circle
        "No-Vis": "^",   # Triangle
        "No-PPC": "s",   # Square
    }

    pretrain_order = ["Canalizing", "Agnostic", "Oracle", "Unimodal"]
    ablation_order = ["Full", "No-Vis", "No-PPC"]
    regions = ["Fovea", "Parafovea", "Periphery"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    
    offsets = np.linspace(-0.18, 0.18, len(ablation_order))
    ablation_offsets = dict(zip(ablation_order, offsets))

    # Find the actual name of the region column in preds_df dynamically
    region_col = next((col for col in preds_df.columns if "Eccentricity" in col), "Eccentricity_Region")
    pretrain_col = next((col for col in preds_df.columns if "Pretraining" in col), "Pretraining_Type")
    ablation_col = next((col for col in preds_df.columns if "Ablation" in col), "Ablation")

    for idx, region in enumerate(regions):
        ax = axes[idx]
        
        # Robust filtering matching string substrings
        region_df = preds_df[preds_df[region_col].astype(str).str.contains(region, case=False, na=False)]

        for i, pt in enumerate(pretrain_order):
            pt_color = PALETTE.get(pt, "#333333")
            for ab in ablation_order:
                sub = region_df[
                    region_df[pretrain_col].astype(str).str.contains(pt, case=False, na=False) & 
                    region_df[ablation_col].astype(str).str.contains(ab, case=False, na=False)
                ]
                if sub.empty:
                    continue
                
                row = sub.iloc[0]
                
                # Back-transform from log space to linear space
                y_val = np.exp(row["estimate"])
                y_err_lower = y_val - np.exp(row["lower_3.0%"])
                y_err_upper = np.exp(row["upper_97.0%"]) - y_val

                ax.errorbar(
                    x=i + ablation_offsets[ab],
                    y=y_val,
                    yerr=[[y_err_lower], [y_err_upper]],
                    fmt=MARKERS[ab],
                    color=pt_color,
                    ecolor=pt_color,
                    markersize=7,
                    capsize=3,
                    elinewidth=1.2,
                    zorder=3,
                )

        ax.set_xticks(range(len(pretrain_order)))
        ax.set_xticklabels(pretrain_order, fontsize=10, rotation=20)
        ax.set_xlabel("Condition", fontsize=11, fontweight="bold")
        
        if idx == 0:
            ax.set_ylabel(r"$\Delta d_{\text{HOA}} (m)$", fontsize=13, fontweight="bold")
            
        ax.set_title(f"Region: {region}", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6, zorder=1)

    # 3. Clean legends matching complete-dataset style
    marker_handles = [
        mlines.Line2D([], [], color="gray", marker=MARKERS[ab], linestyle="None", markersize=7, label=ab)
        for ab in ablation_order
    ]
    color_handles = [
        mlines.Line2D([], [], color=PALETTE[pt], marker="o", linestyle="None", markersize=7, label=pt)
        for pt in pretrain_order
    ]

    # Ablation legend (top-right outside)
    leg_marker = axes[2].legend(
        handles=marker_handles,
        title="Ablation",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
    )
    axes[2].add_artist(leg_marker)

    # Condition legend (below ablation legend)
    axes[2].legend(
        handles=color_handles,
        title="Condition",
        bbox_to_anchor=(1.02, 0.52),
        loc="upper left",
        frameon=True,
    )

    return fig, axes

def linear_mixed_model(df: pd.DataFrame, region: str = None):

	df_agg = (
		df
		.groupby(["Pretraining_Type", "Backbone_ID", "Run_ID", "Ablation"])["Error_3D"]
		.median()  # or mean, whichever matches your KW aggregation choice
		.reset_index()
	)
	# Ensure strictly positive values for Gamma family
	df_agg["log_Error_3D"] = np.log(df_agg["Error_3D"].clip(lower=1e-6))
	#df_agg["Error_3D"] = df_agg["Error_3D"].clip(lower=1e-6)

	# Build Bayesian GLMM
	model = bmb.Model(
		"log_Error_3D ~ Pretraining_Type * Ablation + "
		"(1 | Pretraining_Type:Backbone_ID) + "
		"(1 | Pretraining_Type:Backbone_ID:Run_ID)",
		data=df_agg,
		family="gaussian", # gamma
	)
	model.build()
	#print(model)
	#model.plot_priors()

	# Fit posterior distributions
	results = model.fit(draws=2000, tune=1500, chains=4, target_accept=0.99)

	# convergence: r_hat should be ~1.00, ess_bulk/ess_tail should be reasonably large (>400 as a rule of thumb)
	#print('*'*10)
	#summ = az.summary(results, var_names=["Pretraining_Type", "Ablation", "1|Pretraining_Type:Backbone_ID"])
	#print(summ)
	#print('*'*10)

	# visual check for divergences and mixing
	#az.plot_trace(results, var_names=["Pretraining_Type", "Ablation"])

	# how many divergent transitions occurred (should be ~0 or very few)
	#print(results.sample_stats.diverging.sum().item())
	#model.predict(results, kind="pps")
	#az.plot_ppc(results)

	# Plot posterior predicted medians across both factors
	
	# 5. Refresh layout and save
	reg_text = "All" if region is None else region

	fig, ax = plot_lmm_model(model, results, ["Pretraining_Type", "Ablation"])
	plt.tight_layout()
		
	fig.savefig(os.path.join(PLOT_PATH, "gllm.pdf"))

	# pairwise contrasts between specific conditions, with credible intervals
	comp = bmb.interpret.comparisons(
		model, results,
		contrast="Pretraining_Type",
		conditional="Ablation",
	)

	print(comp)

def linear_mixed_model_regions(df: pd.DataFrame):

	df_agg = (
		df
		.groupby(["Pretraining_Type", "Backbone_ID", "Run_ID", "Ablation", "Eccentricity_Region"])["Error_3D"]
		.median()  # or mean, whichever matches your KW aggregation choice
		.reset_index()
	)
	# Ensure strictly positive values for Gamma family
	df_agg["log_Error_3D"] = np.log(df_agg["Error_3D"].clip(lower=1e-6))

	# Build Bayesian GLMM
	model = bmb.Model(
		"log_Error_3D ~ Pretraining_Type * Ablation * Eccentricity_Region + "
		"(1 | Pretraining_Type:Backbone_ID) + "
		"(1 | Pretraining_Type:Backbone_ID:Run_ID)",
		data=df_agg,
		family="gaussian", # gamma
	)
	model.build()
	results = model.fit(draws=2000, tune=1500, chains=4, target_accept=0.99)

	fig, ax = plot_lmm_spatial_facets(model, results)
	plt.tight_layout()

	fig.savefig(os.path.join(PLOT_PATH, "gllm_region.pdf"))

	# pairwise contrasts between specific conditions, with credible intervals
	#comp = bmb.interpret.comparisons(
	#	model, results,
	#	contrast="Pretraining_Type",
	#	conditional=["Ablation", "Eccentricity_Region"],
	#)

	comp = bmb.interpret.comparisons(
		model, results,
		contrast="Ablation",
		conditional=["Eccentricity_Region", "Pretraining_Type"],
	)

	print(comp)
	

def run_3d_evaluation_pipeline(df: pd.DataFrame, output_dir: str = PLOT_PATH, region=None):
	# 2. Run Eccentricity & Ablation Analysis across entire visible dataset

	#analyze_ablation_and_eccentricity(df, d1=4.0, d2=8.0)

	linear_mixed_model(df)
	#linear_mixed_model_regions(df)
	return

	# 3. Run Sample-Based Distributions, Post-hoc Stats, and Fidelity Metrics per Ablation
	for ablation in df["Ablation"].unique():
		print('*'*10, f" Ablation: {ablation} ", '*'*10)
		df_ablation = df[df["Ablation"] == ablation]

		per_group_ICC(df_ablation)

		posthoc_result= analyze_spatial_distributions_and_errors(
			df_ablation, palette=PALETTE, s=10000, random_seed=42, alpha=0.05, ablation=ablation
		)
		plot_single_ablation_3d_error(df_ablation, PALETTE, ablation, posthoc_result)


# // ---------------------------------------- //
# 2D processing

def compute_2d_quantitative_metrics(df_vis: pd.DataFrame) -> pd.DataFrame:
	"""
	Computes Mean Error, Std, Variance Ratio, and Marginal Wasserstein Distance
	for each Pretraining Type and Ablation condition.
	"""
	metrics_list = []

	group_cols = ["Ablation", "Pretraining_Type"]
	for (ablation, pretrain), group in df_vis.groupby(group_cols):
		real_x = group[f"{REAL2D_LBL}_x"].values
		real_y = group[f"{REAL2D_LBL}_y"].values
		regr_x = group[f"{REGR2D_LBL}_x"].values
		regr_y = group[f"{REGR2D_LBL}_y"].values

		# 1. Pixel Error Stats
		mean_err = group["Error_2D"].mean()
		std_err = group["Error_2D"].std()

		# 2. Variance Ratio: Var(Regressed) / Var(Real) across axes
		var_real_x, var_real_y = np.var(real_x), np.var(real_y)
		var_regr_x, var_regr_y = np.var(regr_x), np.var(regr_y)

		var_ratio_x = var_regr_x / (var_real_x + 1e-8)
		var_ratio_y = var_regr_y / (var_real_y + 1e-8)
		mean_var_ratio = 0.5 * (var_ratio_x + var_ratio_y)

		# 3. 2D Wasserstein Distance (Average of 1D marginal distributions along X and Y)
		w_x = wasserstein_distance(real_x, regr_x)
		w_y = wasserstein_distance(real_y, regr_y)
		wasserstein_2d = 0.5 * (w_x + w_y)

		metrics_list.append({
			"Ablation": ablation,
			"Pretraining_Type": pretrain,
			"Mean_2D_Error_px": mean_err,
			"Std_2D_Error_px": std_err,
			"Var_Ratio_X": var_ratio_x,
			"Var_Ratio_Y": var_ratio_y,
			"Mean_Var_Ratio": mean_var_ratio,
			"Wasserstein_2D_px": wasserstein_2d,
		})

	metrics_df = pd.DataFrame(metrics_list)
	return metrics_df.sort_values(by=["Ablation", "Mean_2D_Error_px"])


def plot_1d_marginals_2d(
	df_vis: pd.DataFrame,
	output_dir: str = PLOT_PATH,
	palette: dict = PALETTE
):
	"""
	Plots 1D KDE marginal distributions over X and Y pixel positions 
	(Real vs Regressed) for each ablation condition.
	"""
	os.makedirs(output_dir, exist_ok=True)

	for ablation, df_ab in df_vis.groupby("Ablation"):
		fig, axes = plt.subplots(1, 2, figsize=(14, 5))
		fig.suptitle(f"2D Image Space Marginal Distributions (Ablation: {ablation})", fontweight="bold", y=1.03)

		# Plot Real distribution (take from the first model group to avoid duplicates)
		first_pt = df_ab["Pretraining_Type"].iloc[0]
		real_subset = df_ab[df_ab["Pretraining_Type"] == first_pt]

		# X-Axis Marginal
		sns.kdeplot(
			x=real_subset[f"{REAL2D_LBL}_x"],
			ax=axes[0],
			color="black",
			linewidth=2.5,
			linestyle="--",
			label="Real GT 2D",
			zorder=10
		)
		# Y-Axis Marginal
		sns.kdeplot(
			x=real_subset[f"{REAL2D_LBL}_y"],
			ax=axes[1],
			color="black",
			linewidth=2.5,
			linestyle="--",
			label="Real GT 2D",
			zorder=10
		)

		# Plot Regressed distributions for each model
		for pt in df_ab["Pretraining_Type"].unique():
			pt_df = df_ab[df_ab["Pretraining_Type"] == pt]
			color = palette.get(pt, "#333333")

			sns.kdeplot(
				x=pt_df[f"{REGR2D_LBL}_x"],
				ax=axes[0],
				color=color,
				linewidth=1.5,
				alpha=0.2,
				fill=True,
				label=f"Regr: {pt}"
			)
			sns.kdeplot(
				x=pt_df[f"{REGR2D_LBL}_y"],
				ax=axes[1],
				color=color,
				linewidth=1.5,
				alpha=0.2,
				fill=True,
				label=f"Regr: {pt}"
			)

		axes[0].set_title("X Pixel Coordinate", fontweight="bold")
		axes[0].set_xlabel("Pixel Position (0 to 63)")
		axes[0].set_ylabel("Density")
		axes[0].set_xlim(-5, 68)
		axes[0].grid(True, linestyle=":", alpha=0.6)
		axes[0].legend(loc="upper left")

		axes[1].set_title("Y Pixel Coordinate", fontweight="bold")
		axes[1].set_xlabel("Pixel Position (0 to 63)")
		axes[1].set_ylabel("Density")
		axes[1].set_xlim(-5, 68)
		axes[1].grid(True, linestyle=":", alpha=0.6)

		plt.tight_layout()
		plt.savefig(os.path.join(output_dir, f"marginal_2d_distribution_{ablation}.pdf"))
		plt.close()

def plot_2d_spatial_overlays(
	df_vis: pd.DataFrame,
	output_dir: str = PLOT_PATH,
	palette: dict = PALETTE,
	max_samples: int = 1500,  # Caps points for fast KDE calculation & rendering
):
	"""Generates qualitative 2D spatial overlays on the 64x64 image grid.

	Subsamples data per group to prevent KDE calculation and Matplotlib scatter
	rendering from stalling execution.
	"""
	overlay_dir = os.path.join(output_dir, "spatial_overlays")
	os.makedirs(overlay_dir, exist_ok=True)

	# Use groupby directly to skip empty nested iteration loops
	for (ablation, pt), df_pt in df_vis.groupby(["Ablation", "Pretraining_Type"]):
		if df_pt.empty:
			continue

		# 1. Fast Subsampling for Plotting
		if len(df_pt) > max_samples:
			df_sampled = df_pt.sample(n=max_samples, random_state=42)
		else:
			df_sampled = df_pt

		fig, ax = plt.subplots(figsize=(6, 6))

		# 2. Background: Real Ground Truth Distribution
		sns.kdeplot(
			data=df_sampled,
			x=f"{REAL2D_LBL}_x",
			y=f"{REAL2D_LBL}_y",
			ax=ax,
			color="gray",
			levels=5,
			fill=True,
			alpha=0.25,
			thresh=0.05,
			zorder=1,
		)
		ax.scatter(
			df_sampled[f"{REAL2D_LBL}_x"],
			df_sampled[f"{REAL2D_LBL}_y"],
			c="black",
			alpha=0.1,
			s=6,
			label="Real GT 2D",
			zorder=2,
		)

		# 3. Foreground: Reconstructed 2D Distribution
		model_color = palette.get(pt, "#1f77b4")
		sns.kdeplot(
			data=df_sampled,
			x=f"{REGR2D_LBL}_x",
			y=f"{REGR2D_LBL}_y",
			ax=ax,
			color=model_color,
			levels=5,
			linewidths=1.8,
			thresh=0.05,
			zorder=3,
		)
		ax.scatter(
			df_sampled[f"{REGR2D_LBL}_x"],
			df_sampled[f"{REGR2D_LBL}_y"],
			c=model_color,
			alpha=0.3,
			s=8,
			label=f"Reconstructed: {pt}",
			zorder=4,
		)

		# Format 64x64 Image Coordinates (0,0 Top-Left)
		ax.set_xlim(-5, 68)
		ax.set_ylim(68, -5)  # Inverted Y-axis for standard image coordinates
		ax.set_xlabel("Pixel X Coordinate", fontweight="bold")
		ax.set_ylabel("Pixel Y Coordinate", fontweight="bold")
		ax.set_title(
			f"2D Reprojection: {pt}\n(Ablation: {ablation})", fontweight="bold"
		)

		# Image Frame Boundary Box (0 to 63)
		ax.axvline(0, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
		ax.axvline(63, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
		ax.axhline(0, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
		ax.axhline(63, color="red", linestyle="--", linewidth=0.8, alpha=0.5)

		ax.grid(True, linestyle=":", alpha=0.4)
		ax.legend(loc="upper right")

		plt.tight_layout()
		filename = f"overlay_2d_{ablation}_{pt}.png"
		plt.savefig(
			os.path.join(overlay_dir, filename), dpi=150
		)  # Reduced DPI for fast save
		plt.close(fig)  # Explicitly closes figure handle to free RAM

def analyze_2d_visibility_counts(
	df: pd.DataFrame,
	real_lbl: str = "real2d",
	regr_lbl: str = "regr2d",
	tol_real: float = 5.0,
	tol_regr: float = 5.0,
	img_max: float = 63.0,
	group_cols: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""
	Computes step counts for 2D visibility (Real, Regressed, Both, Total)
	and constructs a confusion matrix for FoV visibility.
	"""
	df = df.copy()

	# 1. Compute individual visibility masks
	is_real_vis = (
		(df[f"{real_lbl}_x"] >= -tol_real)
		& (df[f"{real_lbl}_x"] <= img_max + tol_real)
		& (df[f"{real_lbl}_y"] >= -tol_real)
		& (df[f"{real_lbl}_y"] <= img_max + tol_real)
	)

	is_regr_vis = (
		(df[f"{regr_lbl}_x"] >= -tol_regr)
		& (df[f"{regr_lbl}_x"] <= img_max + tol_regr)
		& (df[f"{regr_lbl}_y"] >= -tol_regr)
		& (df[f"{regr_lbl}_y"] <= img_max + tol_regr)
	)

	df["real_vis"] = is_real_vis
	df["regr_vis"] = is_regr_vis

	# 2. Overall Confusion Matrix
	# Index = Ground Truth (Real), Columns = Predicted (Regressed)
	cm = pd.crosstab(
		df["real_vis"].map({True: "Real: In-FoV", False: "Real: Out-of-FoV"}),
		df["regr_vis"].map({True: "Regr: In-FoV", False: "Regr: Out-of-FoV"}),
		margins=True,
		margins_name="Total"
	)

	# Reorder matrix rows/cols for standard confusion matrix layout
	row_order = ["Real: In-FoV", "Real: Out-of-FoV", "Total"]
	col_order = ["Regr: In-FoV", "Regr: Out-of-FoV", "Total"]
	cm = cm.reindex(index=row_order, columns=col_order, fill_value=0)

	# 3. Overall Step Summary
	total_steps = len(df)
	real_vis_count = is_real_vis.sum()
	regr_vis_count = is_regr_vis.sum()
	both_vis_count = (is_real_vis & is_regr_vis).sum()

	print("=" * 65)
	print(" 2D VISIBILITY & FoV CONFUSION ANALYSIS")
	print("=" * 65)
	print(f"Total Steps (d)          : {total_steps:,}")
	print(f"Real Visible (a)          : {real_vis_count:,} ({real_vis_count/total_steps:.2%})")
	print(f"Regressed Visible (b)     : {regr_vis_count:,} ({regr_vis_count/total_steps:.2%})")
	print(f"Both Visible (c)          : {both_vis_count:,} ({both_vis_count/total_steps:.2%})")
	print("\n--- 2x2 FoV Confusion Matrix (Counts) ---")
	print(cm.to_string())

	# Calculate Sensitivity / False Alarm for FoV containment
	tp = cm.loc["Real: In-FoV", "Regr: In-FoV"]
	fn = cm.loc["Real: In-FoV", "Regr: Out-of-FoV"]
	fp = cm.loc["Real: Out-of-FoV", "Regr: In-FoV"]
	tn = cm.loc["Real: Out-of-FoV", "Regr: Out-of-FoV"]

	sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall: when toy is in FoV, how often is regr also in FoV
	precision = tp / (tp + fp) if (tp + fp) > 0 else 0    # How many regressed in-FoV points are valid

	print(f"\nVisual Retention (Recall) : {sensitivity:.2%}  (TP / [TP + FN])")
	print(f"In-FoV Precision          : {precision:.2%}  (TP / [TP + FP])")
	print("=" * 65)

	# 4. Grouped Breakdown (per Ablation / Model) if requested
	grouped_df = None
	if group_cols is not None:
		grouped_df = (
			df.groupby(group_cols)
			.apply(
				lambda g: pd.Series({
					"Total_Steps": len(g),
					"Real_Vis": g["real_vis"].sum(),
					"Regr_Vis": g["regr_vis"].sum(),
					"Both_Vis": (g["real_vis"] & g["regr_vis"]).sum(),
					"Real_Only": (g["real_vis"] & ~g["regr_vis"]).sum(),   # FN: Toy present, prediction lost
					"Regr_Only": (~g["real_vis"] & g["regr_vis"]).sum(),   # FP: Bogus projection into frame
					"Neither_Vis": (~g["real_vis"] & ~g["regr_vis"]).sum(), # TN
					"Retention_Rate": (g["real_vis"] & g["regr_vis"]).sum() / (g["real_vis"].sum() + 1e-8),
					"Precision": (g["real_vis"] & g["regr_vis"]).sum() / (g["regr_vis"].sum() + 1e-8)
				})
			)
			.reset_index()
		)

	return cm, grouped_df

def run_2d_evaluation_pipeline(df_vis_2d: pd.DataFrame, output_dir: str = PLOT_PATH):
	"""
	Main entry point for running the full 2D reprojection analysis.
	"""
	print("Executing 2D Image Space Evaluation Pipeline...")

	# Step 2: Calculate Summary Metrics Table
	metrics_df = compute_2d_quantitative_metrics(df_vis_2d)
	print("\n================ 2D REPROJECTION METRICS SUMMARY ================")
	print(metrics_df.to_string(index=False, float_format="%.4f"))
	print("=================================================================\n")

	# Save metrics to CSV
	os.makedirs(output_dir, exist_ok=True)
	metrics_df.to_csv(os.path.join(output_dir, "2d_metrics_summary.csv"), index=False)

	# Step 3: Plot 1D Marginals across X and Y
	print("Generating 1D Marginal Distribution plots...")
	plot_1d_marginals_2d(df_vis_2d, output_dir=output_dir)

	# Step 4: Plot qualitative 2D spatial overlays on 64x64 frame
	print("Generating qualitative 2D Spatial Overlay images...")
	plot_2d_spatial_overlays(df_vis_2d, output_dir=output_dir)

	print(f"2D Evaluation complete. Results saved to '{output_dir}'.")
	return metrics_df

def main():
	run_to_pretrain_dict = {
		run_id: pretrain_type for pretrain_type, backbone_dict in RUN_ID_DICT.items() for run_id_list in backbone_dict.values() for run_id in run_id_list
	} 

	run_to_backbone_dict = {
		run_id: backbone_id for backbone_dict in RUN_ID_DICT.values() for backbone_id, run_id_list in backbone_dict.items() for run_id in run_id_list
	}

	df = pd.read_parquet(TRAJ_PATH).rename(
		columns={
			's': "Seed", 'w': "Weights", 'fp': "FieldParams", 'jp': "JointParams", 
			'np': "NoiseParam", 'tp': "ToysPath", 'sp': 'SamplePeriod', 'fs': "FrameSkip", 
			'mp': "Pose", 'h': "Handedness"
		}
	)

	# Keep only rows where run_id is in run_to_pretrain_dict keys
	df = df[df['Run_ID'].isin(run_to_pretrain_dict.keys())].reset_index(drop=True)

	#missing = set(run_to_pretrain_dict.keys()) - set(df["Run_ID"].unique())
	#print(missing)
	#print(df["Run_ID"].nunique()); return

	if "Pose" in df.columns and POSE is not None:
		df = df[df["Pose"] == POSE].reset_index(drop=True)

	df = df.replace(to_replace="full", value="Full")
	df = df.replace(to_replace="novis", value="No-Vis")
	df = df.replace(to_replace="noppc", value="No-PPC")

	os.makedirs(PLOT_PATH, exist_ok=True)

	# Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain_dict)
	if "Backbone_ID" not in df.columns:
		df["Backbone_ID"] = df["Run_ID"].map(run_to_backbone_dict)

	#cm, grouped_summary = analyze_2d_visibility_counts(
	#	df=df,
	#	real_lbl=REAL2D_LBL,
	#	regr_lbl=REGR2D_LBL,
	#	tol_real=5.0,   # Tolerance margin for real frame visibility
	#	tol_regr=10.0,  # Broader tolerance filter for regressed estimates
	#	img_max=63.0,
	#	group_cols=["Ablation", "Pretraining_Type"]
	#)
#
	## Display the grouped breakdown table
	#print(grouped_summary.to_string(index=False))

	# 1. Preprocess everything *once* globally (handles filtering, errors, distances, and eccentricity)
	print("Preprocessing dataframe...")
	#df_vis = preprocess_dataframe(df, run_to_pretrain_dict, [REAL2D_LBL, REGR2D_LBL], k=[5.0, 10], img_max=63.0, d1=4.0, d2=8.0)
	df_vis = preprocess_dataframe(df, run_to_pretrain_dict, REAL2D_LBL, k=5.0, img_max=63.0, d1=4.0, d2=8.0)
	# 2. Run 2D pipeline
	#run_2d_evaluation_pipeline(df_vis, output_dir=PLOT_PATH)

	# 3. Run 3D pipeline
	run_3d_evaluation_pipeline(df_vis, output_dir=PLOT_PATH)
	


if __name__ == "__main__":
	main()