"""General evaluation pipeline for analysing 3D regression performances (with masking)"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import os

import scikit_posthocs as sp
from scipy.stats import wasserstein_distance, kruskal
from scipy.spatial.distance import cdist
from typing import Any, List
import bambi as bmb
import arviz as az
import matplotlib.lines as mlines
import hydra
from omegaconf import DictConfig, OmegaConf


plt.style.use("./plot.mplstyle")

DEFAULT_PALETTE = {
	'Canalizing': 	"#0072B2",
	'Agnostic': 	"#009E73",
	'Oracle': 		"#D55E00",
	'Unimodal':		"#7570B3",
	'Untrained': 	"#555533",
	'End2End': 		"#999933"
}

def build_run_mappings(run_id_dict: dict[str, dict[str, list[str]]]) -> tuple[dict[str, str], dict[str, str]]:
	run_to_pretrain: dict[str, str] = {}
	run_to_backbone: dict[str, str] = {}

	for pretrain_type, backbone_dict in run_id_dict.items():
		if not isinstance(backbone_dict, dict):
			raise TypeError(
				f"ru_id_dict['{pretrain_type}'] must be a dict of backbone_id -> [run_ids], got {type(backbone_dict)}"
			)

		for backbone_id, run_ids in backbone_dict.items():
			if not isinstance(run_ids, list):
				raise TypeError(
					f"run_id_dict['{pretrain_type}']['{backbone_id}'] must be a list of run ids, got {type(run_ids)}"
				)

			for run_id in run_ids:
				run_to_pretrain[run_id] = pretrain_type
				run_to_backbone[run_id] = str(backbone_id)

	return run_to_pretrain, run_to_backbone


def build_eval_context(cfg: DictConfig) -> dict[str, Any]:
	ctx = {
		"pose": cfg.pose,
		"regr_type": cfg.regr_type,
		"traj_path": cfg.traj_path,
		"plot_path": cfg.plot_path,
		"real3d_label": cfg.real3d_label,
		"regr3d_label": cfg.regr3d_label,
		"real2d_label": cfg.real2d_label,
		"regr2d_label": cfg.regr2d_label,
		"run_id_dict": OmegaConf.to_container(cfg.run_id_dict, resolve=True),
	}

	palette_cfg = cfg.get("palette", None)
	if palette_cfg is None:
		palette = dict(DEFAULT_PALETTE)
	else:
		palette = OmegaConf.to_container(palette_cfg, resolve=True)

	missing_pretrains = [pt for pt in ctx["run_id_dict"].keys() if pt not in palette]
	if missing_pretrains:
		fallback_colors = sns.color_palette("tab10", n_colors=len(missing_pretrains)).as_hex()
		for pt, color in zip(missing_pretrains, fallback_colors):
			palette[pt] = color

	ctx["palette"] = palette

	return ctx

def preprocess_dataframe(
	df: pd.DataFrame,
	run_to_pretrain: dict,
	real3d_label: str,
	regr3d_label: str,
	real2d_label: str,
	regr2d_label: str,
	mask_labels: str | List[str],
	k: float | List[float] = 5.0,
	img_max: float = 63.0,
	d1: float = 4.0,
	d2: float = 8.0,
) -> pd.DataFrame:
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
		(df[f"{real3d_label}_x"] - df[f"{regr3d_label}_x"]) ** 2
		+ (df[f"{real3d_label}_y"] - df[f"{regr3d_label}_y"]) ** 2
		+ (df[f"{real3d_label}_z"] - df[f"{regr3d_label}_z"]) ** 2
	)

	df["Error_2D"] = np.sqrt(
		(df[f"{real2d_label}_x"] - df[f"{regr2d_label}_x"]) ** 2
		+ (df[f"{real2d_label}_y"] - df[f"{regr2d_label}_y"]) ** 2
	)

	df["Distance_From_Center_2D"] = np.sqrt(
		(df[f"{real2d_label}_x"] - 31.0) ** 2 + (df[f"{real2d_label}_y"] - 31.0) ** 2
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


def analyze_ablation_and_eccentricity(
	df_vis: pd.DataFrame,
	eval_ctx: dict[str, Any],
	d1: float = 4.0,
	d2: float = 8.0,
):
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

		real_pts = group[[f"{eval_ctx['real3d_label']}_x", f"{eval_ctx['real3d_label']}_y", f"{eval_ctx['real3d_label']}_z"]].to_numpy()
		regr_pts = group[[f"{eval_ctx['regr3d_label']}_x", f"{eval_ctx['regr3d_label']}_y", f"{eval_ctx['regr3d_label']}_z"]].to_numpy()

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
		palette=eval_ctx["palette"],
		height=5,
		aspect=1.2,
		capsize=0.03,
		sharey=True,
		hue_order=eval_ctx["palette"].keys(),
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

	plt.savefig(
		os.path.join(
			eval_ctx["plot_path"],
			f"{estimator}_distance_ablation_{eval_ctx['pose']}_{len(eval_ctx['real2d_label'])}.pdf",
		)
	)
	plt.close()

	return summary_df

def plot_single_ablation_3d_error(
	df_ablation: pd.DataFrame,
	eval_ctx: dict[str, Any],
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
	plt.savefig(
		os.path.join(
			eval_ctx["plot_path"],
			f"median_overall_{ablation}_{eval_ctx['pose']}_{len(eval_ctx['real2d_label'])}.pdf",
		)
	)
	plt.close()

	return fig


def analyze_spatial_distributions_and_errors(
	df_ablation: pd.DataFrame,
	eval_ctx: dict[str, Any],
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
				"Real_X": first_row[f"{eval_ctx['real3d_label']}_x"],
				"Real_Y": first_row[f"{eval_ctx['real3d_label']}_y"],
				"Real_Z": first_row[f"{eval_ctx['real3d_label']}_z"],
			}
			dist_center_2d = first_row["Distance_From_Center_2D"]

			for pt, runs in pt_to_runs.items():
				chosen_run = np.random.choice(runs)
				run_row = step_df[step_df["Run_ID"] == chosen_run]

				if not run_row.empty:
					r_row = run_row.iloc[0]
					regr_coords = {
						"Regr_X": r_row[f"{eval_ctx['regr3d_label']}_x"],
						"Regr_Y": r_row[f"{eval_ctx['regr3d_label']}_y"],
						"Regr_Z": r_row[f"{eval_ctx['regr3d_label']}_z"],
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
		df_ablation.groupby(["Pretraining_Type", "Run_ID"])["Error_3D"]
		.median()
		.reset_index()
	)

	# Run Kruskal-Wallis & Dunn's on the aggregated trajectory medians
	kw_stat, kw_pvalue = kruskal(
		*[group["Error_3D"].values for _, group in traj_medians.groupby("Pretraining_Type")]
	)

	print("\n" + "=" * 65)
	print(f" OMNIBUS TEST: KRUSKAL-WALLIS ({ablation.upper()}) ({str(eval_ctx['pose']).upper()})")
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

def plot_lmm_model(model, results, conditional, palette: dict[str, str]):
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
		for ab in ["Full", "No-PPC", "No-Vis"]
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
		pt_color = palette.get(pt, "#333333")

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
	ax.set_ylabel(r"$\Delta d_{\text{TH}}$")
	ax.grid(True, linestyle=":", alpha=0.6, zorder=1)
	ax.set_title(r"Posterior $\Delta d_{\text{TH}}$ Distribution")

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
			color=palette[pt],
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

def plot_lmm_model_minimale(model, results, conditional):
	fig, axes = bmb.interpret.plot_predictions(
		model, 
		results, 
		["Pretraining_Type", "Ablation"]
	)

	ax = axes[0]

	# 2. Update labels with LaTeX formatting
	ax.set_xlabel("Condition", fontsize=12, fontweight="bold")
	ax.set_ylabel(r"$\log(\Delta d_{\text{TH}})$", fontsize=13, fontweight="bold")

	# 3. Differentiate Ablation groups by marker shape directly on ax lines
	# (Bambi draws one line/collection per Ablation level)
	ablation_markers = ["o", "s", "^"]  # Circle (Full), Square (No-PPC), Triangle (No-Vis)
	lines = [l for l in ax.get_lines() if len(l.get_xdata()) > 0]

	for i, line in enumerate(lines):
		marker = ablation_markers[i % len(ablation_markers)]
		line.set_marker(marker)
		line.set_markersize(7)

	# 4. Move legend outside the plot frame cleanly
	sns.move_legend(
		ax, 
		loc="upper left", 
		bbox_to_anchor=(1.02, 1.0), 
		title="Ablation",
		frameon=True
	)
	return fig, ax

def linear_mixed_model(df: pd.DataFrame, eval_ctx: dict[str, Any]):
	df_agg = (
		df
		.groupby(["Pretraining_Type", "Backbone_ID", "Run_ID", "Ablation"])["Error_3D"]
		.median()  # or mean, whichever matches your KW aggregation choice
		.reset_index()
	)
	# Ensure strictly positive values for Gamma family
	df_agg["log_Error_3D"] = np.log(df_agg["Error_3D"].clip(lower=1e-6))
	#df_agg["Error_3D"] = df_agg["Error_3D"].clip(lower=1e-6)
	print(df_agg)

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

	fig, ax = plot_lmm_model(model, results, ["Pretraining_Type", "Ablation"], eval_ctx["palette"])
	plt.tight_layout()
		
	fig.savefig(os.path.join(eval_ctx["plot_path"], "gllm.pdf"))

	# pairwise contrasts between specific conditions, with credible intervals
	comp = bmb.interpret.comparisons(
		model, results,
		contrast="Pretraining_Type",
		conditional="Ablation",
	)

	print(comp)

	
def run_3d_evaluation_pipeline(df: pd.DataFrame, eval_ctx: dict[str, Any], output_dir: str):
	# 2. Run Eccentricity & Ablation Analysis across entire visible dataset

	analyze_ablation_and_eccentricity(df, eval_ctx=eval_ctx, d1=4.0, d2=8.0)
	linear_mixed_model(df, eval_ctx=eval_ctx)


@hydra.main(version_base="1.3.2", config_path="config/evaluation", config_name="toy_regression_evaluation")
def main(cfg: DictConfig):
	eval_ctx = build_eval_context(cfg)
	run_to_pretrain_dict, run_to_backbone_dict = build_run_mappings(eval_ctx["run_id_dict"])

	df = pd.read_parquet(eval_ctx["traj_path"]).rename(
		columns={
			's': "Seed", 'w': "Weights", 'fp': "FieldParams", 'jp': "JointParams", 
			'np': "NoiseParam", 'tp': "ToysPath", 'sp': 'SamplePeriod', 'fs': "FrameSkip", 
			'mp': "Pose", 'h': "Handedness"
		}
	)

	# Keep only rows where run_id is in run_to_pretrain_dict keys
	df = df[df['Run_ID'].isin(run_to_pretrain_dict.keys())].reset_index(drop=True)

	if "Pose" in df.columns and eval_ctx["pose"] is not None:
		df = df[df["Pose"] == eval_ctx["pose"]].reset_index(drop=True)

	df = df.replace(to_replace="full", value="Full")
	df = df.replace(to_replace="novis", value="No-Vis")
	df = df.replace(to_replace="noppc", value="No-PPC")

	os.makedirs(eval_ctx["plot_path"], exist_ok=True)

	# Map Pretraining Type
	if "Pretraining_Type" not in df.columns:
		df["Pretraining_Type"] = df["Run_ID"].map(run_to_pretrain_dict)
	if "Backbone_ID" not in df.columns:
		df["Backbone_ID"] = df["Run_ID"].map(run_to_backbone_dict)


	# 1. Preprocess everything *once* globally (handles filtering, errors, distances, and eccentricity)
	print("Preprocessing dataframe...")
	df_vis = preprocess_dataframe(
		df,
		run_to_pretrain_dict,
		real3d_label=eval_ctx["real3d_label"],
		regr3d_label=eval_ctx["regr3d_label"],
		real2d_label=eval_ctx["real2d_label"],
		regr2d_label=eval_ctx["regr2d_label"],
		mask_labels=eval_ctx["real2d_label"],
		k=5.0,
		img_max=63.0,
		d1=4.0,
		d2=8.0,
	)

	# 2. Run 3D pipeline
	run_3d_evaluation_pipeline(df_vis, eval_ctx=eval_ctx, output_dir=eval_ctx["plot_path"])


if __name__ == "__main__":
	main()