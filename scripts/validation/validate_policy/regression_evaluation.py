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


plt.style.use("./plot.mplstyle")

POSE = None # "sit" # "sup" # "sit", None
REGR_TYPE = "dist-multi" # "toy", "dist", dist-multi""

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



elif "dist" in REGR_TYPE:

	FIG_PATH = "plots_local/toydist_evaluation.pdf"
	TRAJ_PATH = "results/toydist"

	PLOT_PATH = "plots_local/toydist"

	REAL3D_LBL = "real_dist"
	REGR3D_LBL = "regr_dist"

	REAL2D_LBL = ["real_toy2d"] # used for masking
	#REAL2D_LBL = ["real_toy2d","real_hand2d"] # used for masking

	#RUN_ID_DICT = {
	#	'Oracle': 		["e302a895","e7406deb","b7a94832","d67c37b4","8404fd8e","6e2d2f09","a30a58bb","d2c71cac","01e921c6","cae39616","f3ce954b","7d5782cd","5eecd741","91c1802a","17b5b7c9"],
	#	'Canalized': 	["fa126d93","a3b955b5","e5fb04c2","c4dc9e57","0fc39c8e","8b7a7033","4275cd8d","473d75f1","a53feeb1","3935b230","55b52065","302f4ec5","e7e01340","16c22746","f0685c65"],
	#	'Agnostic':		["0b61735c","05ac5618","bae55bb3","5baed46a","ea64c020","0d71cd75","bf7e72c9","4a64d0f2","d2764a30","e07cf7ca","0bdcd994","ba453487","25cf5101","9fc2cf79","a7fe6a2d"],
	#	'Untrained':	["2d5c9fbb","85989113","86591c6d","42db24e1","54967e59"],
	#	'End2End':		["c3a88958","ab4a7e73","5f2760b7","0bcb79be","600e100b"]
	#}

	if "multi" in REGR_TYPE:
		PLOT_PATH += "-multi"
		TRAJ_PATH += "-multi"

		RUN_ID_DICT = {
			"Canalizing":  ["f25337e9","b30fc847","0c8fe240","8c888a51","fac9ca72",
							"5cd78527","da3cafd0","54abc721","d4c5f55d","99bc43b0",
							"d3f97286","210a0fcd","2c74d5a6","b913638e","6578424f"],
			"Agnostic":   ["62fc2f69","fd539dcb","72270952","53613956","11f74970",
							"5576b36e","1346b089","3bfac0fc","6235fb74","1042c42d",
							"53c82f80","8519a12b","dfd22932","6787ffe2","e2dcd6ef"],
			"Oracle":     ["840434dd","4211cafa","42eff63b","b644a672","c8315c1d",
							"941f9c03","0af78153","d67b26a2","87744185","af7fad29",
							"e66866a2","e68f1cdc","b6c0a324","4167a6f0","ac351b83"],
			#"Unimodal":   ["c29ef055","3672583b","435f961f","1e423e98","23b1a3c3",
			#				"45de4372","f4d70f3f","82c22e58","1893909d","037937a2",
			#				"8d6ade28","5f9c34af","91d61a03","a7f55d65","8fa15440"],
			#"Untrained":  ["35d878b5","de35afa2","fda3f1af","caa1854c","d1d92cba",
			#				"51e5b8bf","27c6a563","ef47a385","f4e0cfe3","38cd2c10",
			#				"8a0ae795","d1eca7e7","1f304457","02266e90","935b0691"],
			#"End2End":    ["2b17efca","168cd0d1","b417f250","63530bed","4aa748be",
			#				"d65bd282","e041004f","dd77e056","c9acaf40","d6ef6f76",
			#				"7e95b474","a7147f6a","22ee1e4d","ae297f40","c7ef273b"],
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

#PALETTE = {
#	'Oracle': "#DC4BDC",
#	'Canalized': "#538AE5",
#	'Agnostic': "#479A5F",
#	'Untrained': "#F0434F",
#	'End2End': "#A1A9AD"
#}
#

#PALETTE = {
#	'Canalizing': 	"#0485d1",
#	'Agnostic': 	"#fdaa48",
#	'Oracle': 		"#d648d7",
#	'Unimodal':		"#d9544d",
#	#'Untrained': 	"#02ab2e",
#	#'End2End': 		"#82a67d"
#}
PALETTE = {
	'Canalizing': 	"#0072B2",
	'Agnostic': 	"#009E73",
	'Oracle': 		"#D55E00",
	#'Unimodal':		"#7570B3",
	#'Untrained': 	"#02ab2e",
	#'End2End': 		"#82a67d"
}
def preprocess_dataframe(df: pd.DataFrame, run_to_pretrain: dict, real2d_label: str, k: float = 5.0, img_max: float = 63.0, d1: float = 4.0, d2: float = 8.0) -> pd.DataFrame:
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
		df["Step"] = df.groupby(["Seed", "Run_ID", "Traj_ID", "Ablation"]).cumcount()

	# GLOBAL VISIBILITY FILTER
	if isinstance(real2d_label, str):
		real2d_label = [real2d_label]

	visible_mask = pd.Series([True]*len(df))
	for lbl_2d in real2d_label:

		visible_mask &= (
				(df[f"{lbl_2d}_x"] >= -k)
			& 	(df[f"{lbl_2d}_x"] <= img_max + k)
			& 	(df[f"{lbl_2d}_y"] >= -k)
			& 	(df[f"{lbl_2d}_y"] <= img_max + k)
		)
	
	df = df[visible_mask].copy()

	# Vectorized 3D Error and 2D Center Distance
	df["Error_3D"] = np.sqrt(
		(df[f"{REAL3D_LBL}_x"] - df[f"{REGR3D_LBL}_x"]) ** 2
		+ (df[f"{REAL3D_LBL}_y"] - df[f"{REGR3D_LBL}_y"]) ** 2
		+ (df[f"{REAL3D_LBL}_z"] - df[f"{REGR3D_LBL}_z"]) ** 2
	)

	df["Distance_From_Center_2D"] = np.sqrt(
		(df[f"{real2d_label[0]}_x"] - 31.0) ** 2 + (df[f"{real2d_label[0]}_y"] - 31.0) ** 2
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
	group_cols = ["Pretraining_Type", "Ablation", "Run_ID", "Seed"]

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
		df_ablation.groupby(["Pretraining_Type", "Seed", "Traj_ID"])["Error_3D"]
		.median()
		.reset_index(name="median_traj_error")
	)

	# Subsample if trajectory count is still too dense
	if len(traj_summary) > max_strip_points * len(policy_order):
		traj_summary = (
			traj_summary.groupby("Pretraining_Type", group_keys=False)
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

	# Optimized Seed-Stratified Sampling
	unique_seeds = df_ablation["Seed"].unique()
	N = len(unique_seeds)
	steps_per_seed = max(1, s // N)

	sampled_records = []
	for seed in unique_seeds:
		seed_df = df_ablation[df_ablation["Seed"] == seed]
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
		df_ablation.groupby(["Pretraining_Type", "Seed", "Traj_ID"])["Error_3D"]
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


def main():
	run_to_pretrain_dict = {
		run_id: name for name, run_id_list in RUN_ID_DICT.items() for run_id in run_id_list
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

	# 1. Preprocess everything *once* globally (handles filtering, errors, distances, and eccentricity)
	print("Preprocessing dataframe...")
	df_vis = preprocess_dataframe(df, run_to_pretrain_dict, REAL2D_LBL, k=5.0, img_max=63.0, d1=4.0, d2=8.0)

	# 2. Run Eccentricity & Ablation Analysis across entire visible dataset
	analyze_ablation_and_eccentricity(df_vis, d1=4.0, d2=8.0)
	return

	# 3. Run Sample-Based Distributions, Post-hoc Stats, and Fidelity Metrics per Ablation
	for ablation in df_vis["Ablation"].unique():
		print('*'*10, f" Ablation: {ablation} ", '*'*10)
		df_ablation = df_vis[df_vis["Ablation"] == ablation]

		posthoc_result= analyze_spatial_distributions_and_errors(
			df_ablation, palette=PALETTE, s=10000, random_seed=42, alpha=0.05, ablation=ablation
		)
		plot_single_ablation_3d_error(df_ablation, PALETTE, ablation, posthoc_result)

if __name__ == "__main__":
	main()