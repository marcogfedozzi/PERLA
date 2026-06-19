import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import itertools
import inspect

# ====================================================================
# CONFIGURATION
# ====================================================================
_w_type = "none"
TEST_SIZE = 256

_SUFFIX = "" #"_186_199"

CSV_PATH = f"cam_attention_metrics_{TEST_SIZE}_{_w_type}{_SUFFIX}.csv"
OUTPUT_DIR = f"paper_figures/run_{TEST_SIZE}_{_w_type}{_SUFFIX}"
BEST_RADIUS = 20  # Depends on the sensibility as seen in plot 1
ALL_D_TYPE = ("Joint", "X", "Y")

FONTSIZE = 16
TITLE_FONTSIZE = 18

#BACKBONE_TYPE = "Pretrained_Agnostic" # "Pretrained_Canalizing" "Pretrained_Agnostic", "Untrained_Baseline", "Supervised_Canalizing", "Supervised_Agnostic"

# Define a strict, colorblind-friendly palette so all plots match
PALETTE = {
	"Pretrained_Canalizing":    "#0072B2",  # Blue
	"Pretrained_Agnostic":      "#D55E00",  # Orange
	"Untrained_Baseline":       "#009E73",  # Green
	#"Supervised_Canalizing":    "#A75ED8",  # Purple
	#"Supervised_Agnostic":      "#E74D38"   # Red
}

# Clean labels for the paper
#LABEL_MAP = {
#    "Pretrained_Canalizing": "Attentive (Ours)",
#    "Pretrained_Agnostic": "Random Motion",
#    "Untrained_Baseline": "Random Init (DIP)" # Deep Image Prior
#}
LABEL_MAP = {
	"Pretrained_Canalizing":    "Pretrained Canalizing",
	"Pretrained_Agnostic":      "Pretrained Agnostic",
	"Untrained_Baseline":       "Untrained Baseline",
	#"Supervised_Canalizing":    "Supervised Canalizing",
	#"Supervised_Agnostic":      "Supervised Agnostic"
}
# ====================================================================

def ensure_dir():
	if not os.path.exists(OUTPUT_DIR):
		os.makedirs(OUTPUT_DIR)

def load_and_prep_data():
	"""Loads data and creates a 'Long' format version for Seaborn."""
	df = pd.read_csv(CSV_PATH)
	
	# Map the run types to clean paper labels
	df["Run_Type_Clean"] = df["Run_Type"].map(LABEL_MAP)
	
	# Clean palette mapping
	clean_palette = {LABEL_MAP[k]: v for k, v in PALETTE.items()}
	
	# Melt the dataframe from Wide to Long for the Radius plot
	# We want to extract columns that start with "Density_"
	density_cols = [c for c in df.columns if c.startswith("Density_")]
	
	df_long = pd.melt(
		df, 
		id_vars=["Run_Type_Clean", "Batch_Idx", "Hand_Toy_Pixel_Dist", "Prediction_Error_Pixels"],
		value_vars=density_cols,
		var_name="Condition", 
		value_name="Density"
	)
	
	# Extract the Type (Joint, X, Y) and the Radius from the column name
	# e.g., "Density_Joint_R12" -> Type: "Joint", Radius: 12
	df_long["Type"] = df_long["Condition"].str.extract(r'Density_([A-Za-z]+)_')
	df_long["Radius"] = df_long["Condition"].str.extract(r'R(\d+)').astype(int)
	
	return df, df_long, clean_palette

def iterate_backbone_dtype(func):
	def wrapper(*args, **kwargs):
		params = inspect.signature(func).parameters

		_iter = []
		iter_keys = []

		if "backbone_type" in params:
			_iter.append(LABEL_MAP.keys())
			iter_keys.append("backbone_type")
		if "d_type" in params:
			_iter.append(ALL_D_TYPE)
			iter_keys.append("d_type")
		
		if len(_iter) == 0:
			func(*args, **kwargs)
			return
		
		for combo in itertools.product(*_iter):
			combo_kwargs = {key: value for key, value in zip(iter_keys, combo)}
			combo_kwargs.update(kwargs)
			func(*args, **combo_kwargs)

	return wrapper

@iterate_backbone_dtype
def generate_0_error_table(df):
	"""Generates the Mean, Std, and Statistical Comparisons of the 2D Prediction Error."""
	print("\n" + "="*60)
	print("PREDICTION ERROR (PIXELS) TABLE & STATS")
	print("="*60)
	
	# 1. Generate Mean and Std Table
	results = []
	groups = {}
	
	run_types = df["Run_Type_Clean"].dropna().unique()
	for run_type in run_types:
		# Drop NaNs to ensure statistical tests don't crash
		subset = df[df["Run_Type_Clean"] == run_type]["Prediction_Error_Pixels"].dropna()
		groups[run_type] = subset
		
		err_mean = subset.mean()
		err_std = subset.std()
		
		results.append({
			"Condition": run_type,
			"Error_Mean": round(err_mean, 2),
			"Error_Std": round(err_std, 2),
			"N_Frames": len(subset)
		})
		
	res_df = pd.DataFrame(results)
	print(res_df.to_markdown(index=False))
	res_df.to_csv(os.path.join(OUTPUT_DIR, "table0_prediction_errors.csv"), index=False)
	
	# 2. Global Test (Kruskal-Wallis)
	print("\n--- Statistical Significance Tests ---")
	data_arrays = list(groups.values())
	kw_stat, kw_p = stats.kruskal(*data_arrays)
	
	print(f"Kruskal-Wallis H-test: H = {kw_stat:.2f}, p-value = {kw_p:.2e}")
	
	if kw_p < 0.05:
		print("\nPairwise Mann-Whitney U Tests (with Bonferroni Correction):")
		# 3. Post-hoc Pairwise Tests
		comparisons = list(itertools.combinations(groups.keys(), 2))
		num_comparisons = len(comparisons)
		
		for name1, name2 in comparisons:
			stat, p = stats.mannwhitneyu(groups[name1], groups[name2], alternative='two-sided')
			
			# Apply Bonferroni correction (multiply p-value by number of tests, cap at 1.0)
			p_corrected = min(p * num_comparisons, 1.0)
			
			if p_corrected < 0.001:
				sig = "***"
			elif p_corrected < 0.01:
				sig = "**"
			elif p_corrected < 0.05:
				sig = "*"
			else:
				sig = "ns"
				
			print(f"{name1} vs {name2}:")
			print(f"   U-stat = {stat:.1f}, p_adj = {p_corrected:.2e} {sig}")
	else:
		print("\nNo significant differences found globally. Skipping pairwise tests.")
		
	res_df = pd.DataFrame(results)
	res_df.to_csv(os.path.join(OUTPUT_DIR, "table0_prediction_errors.csv"), index=False)
	print("="*60)
	
@iterate_backbone_dtype
def generate_0_error_table_traj(df):
	"""Generates the Mean, Std, and Paired Statistical Comparisons of the 2D Error."""
	print("\n" + "="*60)
	print("PREDICTION ERROR (PIXELS) TABLE & STATS (TRAJECTORY LEVEL)")
	print("="*60)
	
	# 1. Aggregate to Trajectory Level to avoid pseudoreplication!
	traj_df = df.groupby(["Run_Type_Clean", "Buffer_Id"])["Prediction_Error_Pixels"].mean().reset_index()
	
	# Pivot to align the paired trajectories row-by-row
	paired_df = traj_df.pivot(index="Buffer_Id", columns="Run_Type_Clean", values="Prediction_Error_Pixels").dropna()
	
	# Generate Mean and Std Table (based on Trajectory Means)
	results = []
	run_types = paired_df.columns
	for run_type in run_types:
		err_mean = paired_df[run_type].mean()
		err_std = paired_df[run_type].std()
		
		results.append({
			"Condition": run_type,
			"Error_Mean_per_Traj": round(err_mean, 2),
			"Error_Std_per_Traj": round(err_std, 2),
			"N_Trajectories": len(paired_df)
		})
		
	res_df = pd.DataFrame(results)
	print(res_df.to_markdown(index=False))
	
	# 2. Global Test: Friedman Test (Non-parametric Repeated Measures)
	print("\n--- Statistical Significance Tests (Paired) ---")
	data_arrays = [paired_df[col].values for col in run_types]
	
	# Friedman requires exactly aligned arrays of the same length
	stat, p = stats.friedmanchisquare(*data_arrays)
	print(f"Friedman Test: Chi-square = {stat:.2f}, p-value = {p:.2e}")
	
	if p < 0.05:
		print("\nPairwise Wilcoxon Signed-Rank Tests (with Bonferroni Correction):")
		# 3. Post-hoc Pairwise Tests (Wilcoxon)
		comparisons = list(itertools.combinations(run_types, 2))
		num_comparisons = len(comparisons)
		
		for name1, name2 in comparisons:
			# Wilcoxon tests the differences between paired samples
			w_stat, w_p = stats.wilcoxon(paired_df[name1], paired_df[name2])
			
			# Apply Bonferroni correction
			p_corrected = min(w_p * num_comparisons, 1.0)
			
			if p_corrected < 0.001:
				sig = "***"
			elif p_corrected < 0.01:
				sig = "**"
			elif p_corrected < 0.05:
				sig = "*"
			else:
				sig = "ns"
				
			print(f"{name1} vs {name2}:")
			print(f"   W-stat = {w_stat:.1f}, p_adj = {p_corrected:.2e} {sig}")
	else:
		print("\nNo significant differences found globally. Skipping pairwise tests.")
	res_df = pd.DataFrame(results)
	res_df.to_csv(os.path.join(OUTPUT_DIR, "table0_prediction_errors.csv"), index=False)
	print("="*60)

#def generate_0_error_table(df):
#    """Generates the Mean and Std of the 2D Prediction Error."""
#    print("\n" + "="*50)
#    print("PREDICTION ERROR (PIXELS) TABLE")
#    print("="*50)
#    
#    # We drop duplicates because the wide format df has 1 row per frame
#    results = []
#    for run_type in df["Run_Type_Clean"].unique():
#        subset = df[df["Run_Type_Clean"] == run_type]
#        err_mean = subset["Prediction_Error_Pixels"].mean()
#        err_std = subset["Prediction_Error_Pixels"].std()
#        
#        results.append({
#            "Condition": run_type,
#            "Error_Mean": round(err_mean, 2),
#            "Error_Std": round(err_std, 2)
#        })
#        
#    res_df = pd.DataFrame(results)
#    print(res_df.to_markdown(index=False))
#    print("="*50)
#    res_df.to_csv(os.path.join(OUTPUT_DIR, "table0_prediction_errors.csv"), index=False)
#
@iterate_backbone_dtype
def plot_1_radius_sensitivity(df_long, palette):
	"""Plot 1: Mean Density vs Radius across all conditions."""
	plt.figure(figsize=(8, 6))
	
	sns.lineplot(
		data=df_long, 
		x="Radius", 
		y="Density", 
		hue="Run_Type_Clean", 
		style="Type", 
		palette=palette,
		markers=True,
		dashes=False,
		err_style="bars", # Standard error bars look cleaner than bands for this
		errorbar=("ci", 95)
	)
	
	plt.title("Sensitivity to End-Effector Radius", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Radius (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Proportion of Attention on Hand", fontsize=FONTSIZE)
	plt.legend(bbox_to_anchor=(0.05, 1), loc='upper left', fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, "fig1_radius_sensitivity.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

def add_stat_annotation(ax, data1, data2, x1, x2, y_h):
	"""Performs Mann-Whitney U test and draws a bracket with asterisks."""
	# Mann-Whitney U is a non-parametric test, perfect for our bounded [0,1] data
	stat, p = stats.mannwhitneyu(data1, data2, alternative='two-sided')

	p = min(p * (len(LABEL_MAP)-1), 1.0) # Bonferroni correction
	
	if p < 0.001:
		text = "***"
	elif p < 0.01:
		text = "**"
	elif p < 0.05:
		text = "*"
	else:
		text = "ns"
		
	# Draw the bracket
	bracket_y = y_h
	bracket_h = 0.02
	ax.plot([x1, x1, x2, x2],[bracket_y, bracket_y+bracket_h, bracket_y+bracket_h, bracket_y], lw=1.5, c='black')
	# Draw the text
	ax.text((x1+x2)*.5, bracket_y+bracket_h, text, ha='center', va='bottom', color='black', fontsize=TITLE_FONTSIZE, fontweight='bold')

def plot_2_violin_distributions_aggregated(df, palette, radius):
	plt.figure(figsize=(14, 6))
	target_col = f"Density_{D_TYPE}_R{radius}"
	
	# ====================================================================
	# 1. AGGREGATE TO TRAJECTORY LEVEL
	# Group by Run_Type, Run_ID, and Buffer_Id to ensure trajectories 
	# from different random seeds remain completely independent.
	# ====================================================================
	traj_df = df.groupby(["Run_Type_Clean", "Run_ID", "Buffer_Id"])[target_col].mean().reset_index()
	
	# Define order to ensure brackets map correctly
	order = [LABEL_MAP["Pretrained_Canalizing"], LABEL_MAP["Pretrained_Agnostic"], 
			 LABEL_MAP["Untrained_Baseline"], 
			 LABEL_MAP["Supervised_Canalizing"], LABEL_MAP["Supervised_Agnostic"]]
	
	ax = sns.violinplot(
		data=traj_df, # <--- Using the aggregated data!
		x="Run_Type_Clean", 
		y=target_col, 
		palette=palette,
		order=order,
		cut=0, 
		inner="quartile"
	)
	
	# Calculate heights for brackets (slightly above the max value of the distributions)
	max_val = traj_df[target_col].max()
	y_base = max_val + 0.05
	
	# Get the data arrays for the stats tests (from the aggregated dataframe)
	data_p_canalizing   = traj_df[traj_df["Run_Type_Clean"] == order[0]][target_col].dropna()
	data_p_agnostic     = traj_df[traj_df["Run_Type_Clean"] == order[1]][target_col].dropna()
	data_u_baseline     = traj_df[traj_df["Run_Type_Clean"] == order[2]][target_col].dropna()
	data_s_canalizing   = traj_df[traj_df["Run_Type_Clean"] == order[3]][target_col].dropna()
	data_s_agnostic     = traj_df[traj_df["Run_Type_Clean"] == order[4]][target_col].dropna()
	
	# 1st Bracket: Canalizing vs Agnostic
	add_stat_annotation(ax, data_p_canalizing, data_p_agnostic, 0, 1, y_base)
	# 2nd Bracket: Canalizing vs Untrained 
	add_stat_annotation(ax, data_p_canalizing, data_u_baseline, 0, 2, y_base + 0.08)
	# 3rd Bracket: Canalizing vs Supervised Canalizing 
	if "Supervised_Canalizing" in LABEL_MAP:
		add_stat_annotation(ax, data_p_canalizing, data_s_canalizing, 0, 3, y_base + 0.16)
	# 4th Bracket: Canalizing vs Supervised Agnostic 
	if "Supervised_Agnostic" in LABEL_MAP:
		add_stat_annotation(ax, data_p_canalizing, data_s_agnostic, 0, 4, y_base + 0.24)
	
	# Adjust Y-limit so brackets fit on screen
	ax.set_ylim(0, y_base + 0.35) # Expanded slightly to fit all 4 brackets
	
	# Updated title to explicitly state the trajectory aggregation
	plt.title(f"{D_TYPE} Attention Distribution (Radius = {radius}px) [Aggregated per Trajectory]", 
			  fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("", fontsize=FONTSIZE)
	plt.ylabel("Mean Attention Density per Trajectory", fontsize=FONTSIZE)
	plt.grid(axis='y', alpha=0.3)
	ax.xaxis.set_tick_params(labelsize=FONTSIZE)
	ax.yaxis.set_tick_params(labelsize=FONTSIZE)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig2_{D_TYPE}_violin_R{radius}.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_2_violin_distributions(df, palette, radius, d_type):
	plt.figure(figsize=(8, 6))
	target_col = f"Density_{d_type}_R{radius}"
	
	# Define order to ensure brackets map correctly
	order = [LABEL_MAP["Pretrained_Canalizing"], LABEL_MAP["Pretrained_Agnostic"], 
			 LABEL_MAP["Untrained_Baseline"]]
	try:
		order.append(LABEL_MAP["Supervised_Canalizing"])
	except:
		pass

	try:
		order.append(LABEL_MAP["Supervised_Agnostic"])
	except:
		pass
	
	ax = sns.violinplot(
		data=df, 
		x="Run_Type_Clean", 
		y=target_col, 
		palette=palette,
		order=order,
		cut=0, 
		inner="quartile"
	)
	
	# Calculate heights for brackets (slightly above the max value of the distributions)
	max_val = df[target_col].max()
	y_base = max_val + 0.05
	
	# Get the data arrays for the stats tests
	data_p_canalizing   = df[df["Run_Type_Clean"] == order[0]][target_col].dropna()
	data_p_agnostic     = df[df["Run_Type_Clean"] == order[1]][target_col].dropna()
	data_u_baseline     = df[df["Run_Type_Clean"] == order[2]][target_col].dropna()
	if "Supervised_Canalizing" in LABEL_MAP:
		data_s_canalizing   = df[df["Run_Type_Clean"] == order[3]][target_col].dropna()
	if "Supervised_Agnostic" in LABEL_MAP:
		data_s_agnostic     = df[df["Run_Type_Clean"] == order[4]][target_col].dropna()
	
	# 1st Bracket: Canalizing vs Agnostic
	add_stat_annotation(ax, data_p_canalizing, data_p_agnostic, 0, 1, y_base)
	# 2nd Bracket: Canalizing vs Untrained (drawn slightly higher)
	add_stat_annotation(ax, data_p_canalizing, data_u_baseline, 0, 2, y_base + 0.08)
	# 2nd Bracket: Canalizing vs Supervised Canalizing (drawn slightly higher)
	if "Supervised_Canalizing" in LABEL_MAP:
		add_stat_annotation(ax, data_p_canalizing, data_s_canalizing, 0, 3, y_base + 0.16)
	# 2nd Bracket: Canalizing vs Supervised Agnostic (drawn slightly higher)
	if "Supervised_Agnostic" in LABEL_MAP:
		add_stat_annotation(ax, data_p_canalizing, data_s_agnostic, 0, 4, y_base + 0.24)
	
	# Adjust Y-limit so brackets fit on screen
	ax.set_ylim(0, y_base + 0.4)
	
	plt.title(f"{d_type} Attention Distribution (Radius = {radius}px)", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("", fontsize=FONTSIZE)
	plt.ylabel("Attention Density", fontsize=FONTSIZE)
	plt.grid(axis='y', alpha=0.3)
	ax.xaxis.set_tick_params(labelsize=FONTSIZE)
	ax.yaxis.set_tick_params(labelsize=FONTSIZE)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig2_{d_type}_violin_R{radius}.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_3_distance_vs_attention(df, palette, radius, backbone_type, d_type):
	"""Plot 3: Hand-Toy Distance vs Attention (Attentive Model Only) with Stats."""
	plt.figure(figsize=(8, 6))
	
	target_col = f"Density_{d_type}_R{radius}"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=["Hand_Toy_Pixel_Dist", target_col])
	#df_att = df_att.groupby('Buffer_Id').apply(lambda x: x.iloc[::5]).reset_index(drop=True)
	
	x_data = df_att["Hand_Toy_Pixel_Dist"]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x="Hand_Toy_Pixel_Dist",
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"{d_type} Egocentric Anchoring: Attention vs. Target Distance", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Distance between Hand and Toy (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Attention Density on Hand", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig3_{backbone_type}_{d_type}_distance_correlation_R{radius}.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_4_distance_vs_error(df, palette, backbone_type):
	"""Plot 3: Hand-Toy Distance vs Prediction Error Pixels with Stats."""
	plt.figure(figsize=(8, 6))
	
	target_col = f"Prediction_Error_Pixels"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=["Hand_Toy_Pixel_Dist", target_col])
	#df_att = df_att.groupby('Buffer_Id').apply(lambda x: x.iloc[::5]).reset_index(drop=True)

	
	x_data = df_att["Hand_Toy_Pixel_Dist"]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x="Hand_Toy_Pixel_Dist",
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"Features Entanglement: Prediction Error vs. Target Distance", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Distance between Hand and Toy (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Prediction Error (Pixels)", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig4_{backbone_type}_prediction_distance_correlation.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_5_confusion_vs_error(df, palette, backbone_type):
	"""Plot 3: Prediction_Confusion_Pixels vs Prediction Error Pixels with Stats."""
	plt.figure(figsize=(8, 6))
	
	target_col = f"Prediction_Error_Pixels"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=["Prediction_Confusion_Pixels", target_col])
	#df_att = df_att.groupby('Buffer_Id').apply(lambda x: x.iloc[::5]).reset_index(drop=True)

	
	x_data = df_att["Prediction_Confusion_Pixels"]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x="Prediction_Confusion_Pixels",
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"Prediction Confusion: Prediction Error vs. Confusion Error", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Distance between Hand and Predicted Toy (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Prediction Error (Pixels)", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig5_{backbone_type}_prediction_confusion_correlation.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()


@iterate_backbone_dtype
def plot_6_confusion_vs_distance(df, palette, backbone_type):
	"""Plot 6:  vs Prediction Error Pixels with Stats."""
	plt.figure(figsize=(8, 6))
	
	target_col = f"Prediction_Confusion_Pixels"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=["Hand_Toy_Pixel_Dist", target_col])
	#df_att = df_att.groupby('Buffer_Id').apply(lambda x: x.iloc[::5]).reset_index(drop=True)

	
	x_data = df_att["Hand_Toy_Pixel_Dist"]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x="Hand_Toy_Pixel_Dist",
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"Confusion Distance: Confusion Error vs. Target Distance", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Distance between Hand and Toy (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Distance between Hand and Predicted Toy (Pixels)", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig6_{backbone_type}_confusion_distance_correlation.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_7_error_vs_attention(df, palette, radius, backbone_type, d_type):
	"""Plot 7: Prediction Error vs Attention (Attentive Model Only) with Stats."""
	plt.figure(figsize=(8, 6))
	
	target_col = f"Density_{d_type}_R{radius}"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=["Prediction_Error_Pixels", target_col])
	#df_att = df_att.groupby('Buffer_Id').apply(lambda x: x.iloc[::5]).reset_index(drop=True)

	
	x_data = df_att["Prediction_Error_Pixels"]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x="Prediction_Error_Pixels",
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"{d_type} Egocentric Anchoring: Attention vs. Prediction Error", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("Prediction Error (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Attention Density on Hand", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig7_{backbone_type}_{d_type}_distance_error_R{radius}.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_8_violin_error(df, palette):
	plt.figure(figsize=(9, 6))
	target_col = "Prediction_Error_Pixels"
	
	# Define order to ensure brackets map correctly
	order = [LABEL_MAP["Pretrained_Canalizing"], LABEL_MAP["Pretrained_Agnostic"], LABEL_MAP["Untrained_Baseline"]]
	
	ax = sns.violinplot(
		data=df, 
		x="Run_Type_Clean", 
		y=target_col, 
		palette=palette,
		order=order,
		cut=0, 
		inner="quartile"
	)
	
	# Calculate heights for brackets (slightly above the max value of the distributions)
	max_val = df[target_col].max()
	y_base = max_val + 5
	
	# Get the data arrays for the stats tests
	data_attentive = df[df["Run_Type_Clean"] == order[0]][target_col].dropna()
	data_random_motion = df[df["Run_Type_Clean"] == order[1]][target_col].dropna()
	data_Untrained_Baseline = df[df["Run_Type_Clean"] == order[2]][target_col].dropna()
	
	# 1st Bracket: Attentive vs Random Motion
	add_stat_annotation(ax, data_attentive, data_random_motion, 0, 1, y_base)
	# 2nd Bracket: Attentive vs Random Init (drawn slightly higher)
	add_stat_annotation(ax, data_attentive, data_Untrained_Baseline, 0, 2, y_base + 8)
	
	# Adjust Y-limit so brackets fit on screen
	ax.set_ylim(0, y_base + 15)
	
	plt.title(f"Regression Error Distribution (Pixels)", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("", fontsize=FONTSIZE)
	plt.ylabel("Regression Error", fontsize=FONTSIZE)
	plt.grid(axis='y', alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig8_violin_error.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def plot_9_predicted_vs_real_position(df, palette, backbone_type, d_type):
	"""Plot 9: Predicted vs Real Toy Po with Stats."""

	if d_type == "Joint":
		return
	
	plt.figure(figsize=(8, 6))
	
	target_col = f"Position_Predicted_{d_type}"
	source_col = f"Position_Toy_{d_type}"
	attentive_label = LABEL_MAP[backbone_type]
	
	# Filter for the Attentive model and drop NaNs to avoid math errors
	df_att = df[df["Run_Type_Clean"] == attentive_label].dropna(subset=[source_col, target_col])
	
	x_data = df_att[source_col]
	y_data = df_att[target_col]
	
	# 1. Calculate Pearson Correlation and p-value
	r_val, p_val = stats.pearsonr(x_data, y_data)
	
	# Generate standard significance asterisks
	if p_val < 0.001:
		stars = "***"
	elif p_val < 0.01:
		stars = "**"
	elif p_val < 0.05:
		stars = "*"
	else:
		stars = "ns" # Not significant
		
	# 2. Draw the Scatter and Regression Line (with 95% CI band)
	ax = sns.regplot(
		data=df_att,
		x=source_col,
		y=target_col,
		scatter_kws={'alpha': 0.15, 's': 15, 'color': palette[attentive_label]},
		line_kws={'color': 'black', 'linewidth': 2.5} # Translucent band is the 95% CI
	)
	ax.set_aspect('equal')
	ax.set_xlim(0, 63)
	ax.set_ylim(0, 63)
	
	# 3. Add a styled text box with the statistics
	textstr = f"Pearson $r$ = {r_val:.3f} {stars}\n$p$-value = {p_val:.2e}"
	props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
	
	# Place text in upper right corner
	# (If your data is heavily clustered in the top right, change 0.95 to 0.05 for top-left)
	ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=FONTSIZE,
			verticalalignment='top', horizontalalignment='right', bbox=props)
	
	plt.title(f"{d_type} Prediction Shift: Ground Truth vs. Predicted Coordinate", fontsize=TITLE_FONTSIZE, fontweight="bold")
	plt.xlabel("True (Pixels)", fontsize=FONTSIZE)
	plt.ylabel("Predicted (Pixels)", fontsize=FONTSIZE)
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	
	out_path = os.path.join(OUTPUT_DIR, f"fig9_{backbone_type}_{d_type}_predicted_v_real_coordinate.pdf")
	plt.savefig(out_path, format="pdf", bbox_inches="tight")
	print(f"Saved: {out_path}")
	plt.close()

@iterate_backbone_dtype
def generate_10_correlation_table(df, radius, d_type):
	"""Calculates correlation between Attention on Hand and Prediction Error."""
	print("\n" + "="*50)
	print(f"CORRELATION TABLE {d_type} (Radius = {radius}px)")
	print("="*50)
	
	#target_col = f"Density_Joint_R{radius}"
	target_col = f"Density_{d_type}_R{radius}"
	
	results = []
	for run_type in df["Run_Type_Clean"].unique():
		subset = df[df["Run_Type_Clean"] == run_type]
		
		# Pearson (Linear correlation)
		pearson_r, p_p = stats.pearsonr(subset[target_col], subset["Prediction_Error_Pixels"])
		
		# Spearman (Rank correlation, more robust to outliers)
		spearman_r, p_s = stats.spearmanr(subset[target_col], subset["Prediction_Error_Pixels"])
		
		results.append({
			"Condition": run_type,
			"Pearson_R": round(pearson_r, 3),
			"Pearson_p": round(p_p, 4),
			"Spearman_R": round(spearman_r, 3),
			"Spearman_p": round(p_s, 4)
		})
		
	res_df = pd.DataFrame(results)
	print(res_df.to_markdown(index=False))
	print("="*50)
	
	# Optional: Save to CSV for easy import to LaTeX
	res_df.to_csv(os.path.join(OUTPUT_DIR, f"table1_{d_type}_correlations_R{radius}.csv"), index=False)


if __name__ == "__main__":
	ensure_dir()
	print("Loading data...")
	df, df_long, clean_palette = load_and_prep_data()

	generate_0_error_table_traj(df) 
	
	print("Generating Figure 1: Radius Sensitivity...")
	plot_1_radius_sensitivity(df_long, clean_palette)
	
	print(f"Generating Figure 2: Violin Plot (using BEST_RADIUS={BEST_RADIUS})...")
	plot_2_violin_distributions(df, clean_palette, BEST_RADIUS)

	print(f"Generating Figure 3: Distance vs Attention...")
	plot_3_distance_vs_attention(df, clean_palette, BEST_RADIUS)
	
	print(f"Generating Figure 4: Distance vs Error...")
	plot_4_distance_vs_error(df, clean_palette)
	
	print(f"Generating Figure 5: Confusion vs Error...")
	plot_5_confusion_vs_error(df, clean_palette)

	print(f"Generating Figure 6: Distance vs Confusion...")
	plot_6_confusion_vs_distance(df, clean_palette)

	print(f"Generating Figure 7: Attention vs Error...")
	plot_7_error_vs_attention(df, clean_palette, BEST_RADIUS)

	print(f"Generating Figure 8: Violin Error...")
	plot_8_violin_error(df, clean_palette)

	print(f"Generating Figure 9: Predicted v Real Position...")
	plot_9_predicted_vs_real_position(df, clean_palette)
	
	generate_10_correlation_table(df, BEST_RADIUS)
	
	
	# print("\nAll evaluations complete! Ready for LaTeX.")