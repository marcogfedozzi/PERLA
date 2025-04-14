import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import os
import seaborn as sns
import matplotlib.pyplot as plt
from pandas.api.types import CategoricalDtype
from itertools import combinations

#plt.rcParams["font.weight"] = "bold"
plt.rcParams.update({
	"figure.titlesize": 26,
	"axes.titlesize": 24,
	"axes.labelsize": 24,
    "font.family": "STIXGeneral",
	"xtick.labelsize": 20,
	"ytick.labelsize": 20
})
"""
plt.rcParams.update({
	"figure.titlesize": 14,
	"axes.titlesize": 10,
	"axes.labelsize": 8,
    "font.family": "TimesNewRoman",
	"xtick.labelsize": 8,
	"ytick.labelsize": 8
})
"""

def main():
    # =============================================================================
    # 1. Data Loading and Preprocessing
    # =============================================================================

    # Load the dataset
    prefix = "scenelpc"
    df = pd.read_csv(os.path.join(os.getcwd(), f"results/distances{prefix}_traj_fs.csv"), index_col=False)

    # Convert variables to appropriate types:
    # 'hand' is categorical (left or right) and the simulation seed is treated separately.
    for var in ["hand", "weights", "field_params", "noise_params", "scheduler_periods", "toys_path"]:
        df[var] = df[var].astype("category")

    # Check for missing values.

    # Print the lines where null values are present
    print("Rows with missing values:")
    print(df[df.isnull().any(axis=1)])

    if df.isnull().values.any():
        raise ValueError("Missing values detected. Please handle them before proceeding.")
    else:
        print("No missing values detected.")

    metrics = ["mean_distance", "std_distance", "mean_tgt_hand_distance", "std_tgt_hand_distance", "mean_tgt_head_distance", "std_tgt_head_distance"]


    # =============================================================================
    # 2. Preliminary Assumption Checks for ANOVA
    # =============================================================================

    for metric in metrics:
        print(f"\nData Analysis for {metric}:")
        print(f"\nEffect of seed on {metric}:")
        print(df.groupby("seed")[metric].std())
        
        # Normality Check
        shapiro_test = stats.shapiro(df[metric])
        print(f"Shapiro-Wilk Test for {metric}: W={shapiro_test.statistic:.4f}, p={shapiro_test.pvalue:.4f}")
        
        # Levene’s Test for Homogeneity of Variance
        levene_test = stats.levene(
            df[df["hand"] == df["hand"].cat.categories[0]][metric],        
            df[df["hand"] == df["hand"].cat.categories[1]][metric]     
        )
        print(f"Levene’s Test for {metric}: W={levene_test.statistic:.4f}, p={levene_test.pvalue:.4f}")

    # =============================================================================
    # 3. Mixed-Effects Model (Mixed-Effects ANOVA)
    # =============================================================================

    for metric in metrics:
        
        # Fit the mixed-effects models with a random intercept for 'seed'
        mixed_model = smf.mixedlm(f"{metric} ~ hand + C(weights, Treatment(reference='attn')) + field_params + noise_params + scheduler_periods + toys_path", data=df, groups=df["seed"])
        #mixed_model = smf.ols(f"{metric} ~ hand + C(weights, Treatment(reference='attn')) + field_params + noise_params + scheduler_periods + toys_path", data=df)
        mixed_result = mixed_model.fit()
        
        print(f"\nMixed-Effects Model Summary for {metric}:")
        print(mixed_result.summary())

        """
        # Fit the mixed-effects models with a random intercept for 'seed'
        toy_mixed_model = smf.mixedlm(f"{metric} ~ toys_path", data=df, groups=df["seed"])
        toy_mixed_result = toy_mixed_model.fit()
        
        print(f"\nMixed-Effects Model Summary on Toys Presence for Attention for {metric}:")
        print(toy_mixed_result.summary())
        """

    # =============================================================================
    # 4. Tukey's HSD Post-Hoc Test
    # =============================================================================
    read_rand = False
    print("Tukey for ", metric)
    if read_rand:

        df_rand = pd.read_csv("results/distances_rand_traj_fs.csv")
        df_rand["weights"] = "babbling"
        df_rand["weights"] = df_rand["weights"].astype("category")

        combined_df = pd.concat([df[["mean_distance", "std_distance", "hand", "weights", "seed"]],
                                df_rand[["mean_distance", "hand", "weights", "seed"]]])


        # Define the custom order for the weights categories
        weights_order = CategoricalDtype(categories=["attn", "mixed", "rand", "rand_dsjnt", "babbling"], ordered=True)

        # Apply the custom order to the weights column
        combined_df["weights"] = combined_df["weights"].astype("category")
    
    else:
        combined_df = df
        #weights_order = CategoricalDtype(categories=["attn", "mixed", "rand", "rand_dsjnt"], ordered=True)
        weights_order = CategoricalDtype(categories=["attn", "rand", "rand_dsjnt"], ordered=True)

    #combined_df = combined_df[combined_df["scheduler_periods"] == 1]
    combined_df = combined_df[combined_df["field_params"] == "s"]


    significant_pairs = {}
    non_significant_pairs = {}

    non_significant_pairs = {}
    significant_pairs = {}
    for metric in metrics:
        tukey = pairwise_tukeyhsd(combined_df[metric], combined_df["weights"])
        print(tukey)

        # Store significant results
        significant_pairs[metric] = [(a, b) for (a, b), p in zip(combinations(combined_df["weights"].cat.categories, 2), tukey.pvalues) if p < 0.05]
        non_significant_pairs[metric] = [(a, b) for (a, b), p in zip(combinations(combined_df["weights"].cat.categories, 2), tukey.pvalues) if p >= 0.05]



    # =============================================================================
    # 5. Visualization with Statistical Significance Annotations
    # =============================================================================

    # NOTE: doing this before tukey messes up the order of the categorical keys
    combined_df["weights"] = combined_df["weights"].astype(weights_order)

    fig, axes = plt.subplots(len(metrics)//2, 2, figsize=(64, 8))

    axes = axes.flatten()

    labels = ["Canalizing", "Random", "Random Disjoint"]
    if read_rand:
        labels.append("Motor")
    
    for i, (ax, metric) in enumerate(zip(axes, metrics)):
        sns.violinplot(x="weights", y=metric, orient="v", data=combined_df, ax=ax, palette="Blues", inner="quart", saturation=0.7, split=False)
        ax.set_xticks(range(len(combined_df["weights"].cat.categories)))

        if i >= len(metrics)-2:
            ax.set_xlabel("Babbling Type", labelpad=10)

            ax.set_xticklabels(labels, rotation=45, ha="right")
        else:

            ax.set_xticklabels(["a", "b", "c"], rotation=45, ha="right")
        #sns.boxplot(x="weights", y="mean_distance", data=combined_df, ax=ax, palette="Blues")
        #ax.set_title("Effect of Babbling Type on Mean Distance")
        ax.set_ylabel(metric+" (m)")

        # Remove the box around the axes
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Add more space between labels and spines
        ax.spines["left"].set_position(("outward", 5))
        ax.spines["bottom"].set_position(("outward", 1))

        # Add more space between title and axes
        ax.title.set_position([0.5, 1.05])
        ax.spines["bottom"].set_visible(False)

        xoffset = 0.01 #0.05

        layers = []

        # Add statistical significance annotations
        for i, (group1, group2) in enumerate(non_significant_pairs[metric]):
            
            x1, x2 = combined_df["weights"].cat.categories.get_loc(group1), combined_df["weights"].cat.categories.get_loc(group2)
            x1, x2 = sorted([x1, x2])
            x1, x2 = x1 + xoffset, x2 - xoffset

            freespot = False
            l = 0
            for seq in layers:
                freespot = True
                for b, block in enumerate(seq):
                    if (x1 > block[0] and x1 < block[1]) or (x2 > block[0] and x2 < block[1]):
                        freespot = False
                        break
                if freespot:
                    seq.append((x1, x2))
                    break
                l += 1
            
                    
            if not freespot:
                layers.append([(x1, x2)])
            y, h = combined_df[metric].max() + (l + 1) * 0.08, 0.02
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c="#212121")
            ax.text((x1 + x2) * 0.5, y + h, "ns", ha="center", va="bottom", color="#212121", fontweight="semibold", fontsize=18)

    #plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()