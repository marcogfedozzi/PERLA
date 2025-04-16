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
    "font.family": "STIXGeneral",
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

    metrics = ["mean_distance", "std_distance"] #, "mean_tgt_hand_distance", "std_tgt_hand_distance", "mean_tgt_head_distance", "std_tgt_head_distance"]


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


    roll_params = {"scheduler_periods": [0.25, 1, 5, 10], "field_params": ["l","s"]}

    from itertools import product

    significant_pairs = {}
    non_significant_pairs = {}

    from itertools import product

    # Generate the Cartesian product of all roll_params keys dynamically
    roll_params = {"field_params": ["l", "s"], "scheduler_periods": [0.25, 1, 5, 10]}

    # Create a list of keys and their corresponding values
    keys = list(roll_params.keys())
    values = list(roll_params.values())

    # Generate all combinations of the parameter values
    for combination in product(*values):
        # Create a dictionary mapping keys to their respective values in the current combination
        param_dict = dict(zip(keys, combination))
        
        # Filter the DataFrame based on the current combination of parameters
        part_df = combined_df.copy()
        for key, value in param_dict.items():
            part_df = part_df[part_df[key] == value]
        
        # Use the combination as a unique key for storing results
        combination_key = "_".join(f"{value}" for value in param_dict.values())

        significant_pairs[combination_key] = {}
        non_significant_pairs[combination_key] = {}

        for metric in metrics:
            tukey = pairwise_tukeyhsd(part_df[metric], part_df["weights"])
            print(f"Tukey for {metric} with parameters {param_dict}:")
            print(tukey)

            # Store significant and non-significant results
            significant_pairs[combination_key][metric] = {
                (a, b): '**' if p < 0.001 else "*" for (a, b), p in zip(combinations(part_df["weights"].cat.categories, 2), tukey.pvalues) if p < 0.05
            }
            non_significant_pairs[combination_key][metric] = {
                (a, b): "ns" for (a, b), p in zip(combinations(part_df["weights"].cat.categories, 2), tukey.pvalues) if p >= 0.05
            }



    # =============================================================================
    # 5. Visualization with Statistical Significance Annotations
    # =============================================================================

    # NOTE: doing this before tukey messes up the order of the categorical keys
    combined_df["weights"] = combined_df["weights"].astype(weights_order)


    pairs = significant_pairs
    sig_symbol = "*"

    fig, axes = plt.subplots(len(pairs), len(metrics), figsize=(8*len(metrics), 4*len(pairs)))

    #axes = axes.flatten()

    labels = ["Canalizing", "Random", "Random Disjoint"]
    if read_rand:
        labels.append("Motor")

    fig.suptitle("Effect of Babbling dependent on parameters", fontweight="bold")
    
    for i, (axp, params) in enumerate(zip(axes, pairs)):


        val_instance = params.split("_")

        part_df = combined_df.copy()

        param_dict = dict(zip(keys, val_instance))


        for key, value in param_dict.items():
            try:
                value = float(value)
            except ValueError:
                pass

            part_df = part_df[part_df[key] == value]

        for j, (axm, metric) in enumerate(zip(axp, metrics)):


            sns.violinplot(x="weights", y=metric, orient="v", data=part_df, ax=axm, palette="Blues", inner="quart", saturation=0.7, linewidth=0.7, split=False)
            if j == 0:
                axm.set_ylabel(" ".join(f"{''.join(p[0] for p in k.split('_'))}-{v}" for k, v in param_dict.items()), rotation=0, ha='right')
                axm.set_ylim([0, 0.5])
            else:
                axm.set_ylim([0, 0.35])
                axm.set_ylabel("")
            
            axm.set_xticks([])   
            axm.set_xticklabels([])
            axm.set_xlabel("")
            #sns.boxplot(x="weights", y="mean_distance", data=combined_df, ax=ax, palette="Blues")
            #ax.set_title("Effect of Babbling Type on Mean Distance")
            #axm.set_ylabel(metric+" (m)")

            # Remove the box around the axes
            axm.spines["top"].set_visible(False)
            axm.spines["right"].set_visible(False)
            # Add more space between labels and spines
            axm.spines["left"].set_position(("outward", 5))
            axm.spines["bottom"].set_position(("outward", 1))

            # Add more space between title and axes
            #axm.title.set_position([0.5, 1.05])
            axm.spines["bottom"].set_visible(False)

            xoffset = 0.01 #0.05

            layers = []

            # Add statistical significance annotations
            for i, ((group1, group2), sig_symbol) in enumerate(pairs[params][metric].items()):
                
                x1, x2 = part_df["weights"].cat.categories.get_loc(group1), part_df["weights"].cat.categories.get_loc(group2)
                x1, x2 = sorted([x1, x2])
                x1, x2 = x1 + xoffset, x2 - xoffset

                freespot = False
                l = 0
                for seq in layers:
                    freespot = True
                    for b, block in enumerate(seq):
                        if (x1 >= block[0] and x1 <= block[1]) or (x2 >= block[0] and x2 <= block[1]):
                            freespot = False
                            break
                    if freespot:
                        seq.append((x1, x2))
                        break
                    l += 1
                
                        
                if not freespot:
                    layers.append([(x1, x2)])
                y, h = part_df[metric].max() + (l + 1) * 0.08, 0.02
                axm.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c="#212121")
                axm.text((x1 + x2) * 0.5, y + h, sig_symbol, ha="center", va="bottom", color="#212121", fontweight="semibold", fontsize=18) #fontsize=18

    for axm, metric in zip(axes[0], metrics):
        axm.set_title("" + metric.replace("_", " ").title(), pad=10)

    for axm in axes[-1]:
        axm.set_xlabel("Babbling Type", labelpad=10)
        axm.set_xticks(range(len(part_df["weights"].cat.categories)))   

        #axm.set_xticklabels(labels, rotation=45, ha="right")
        axm.set_xticklabels(labels, rotation=0, ha="center")

    #plt.tight_layout()
    os.makedirs("results/plots", exist_ok=True)
    fig.savefig(f"results/plots/statistical_analysis_{prefix}.png", bbox_inches="tight", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()