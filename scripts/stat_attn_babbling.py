import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

# Load the two datasets
df = pd.read_csv("results/distances.csv")
df_rand = pd.read_csv("results/distances_rand.csv")

# Filter df for weights=="attn"
df_bbl = df[df["weights"] == "rand"]

# Average mean_distances across "field_params" and "noise_params"
df_bbl = df_bbl.groupby(["hand", "seed"])["mean_distance"].mean().reset_index()
df_rand = df_rand.groupby(["hand", "seed"])["mean_distance"].mean().reset_index()

# Print the grouped averages

print(f"Number of rows in df_attn: {len(df_bbl)}")
print(f"Number of rows in df_rand: {len(df_rand)}")

# Add a new column indicating the source of data for both dataframes
df_bbl["dataset"] = "experiment_1"
df_rand["dataset"] = "experiment_2"


# Combine the two dataframes
combined_df = pd.concat([df_bbl[["mean_distance", "hand", "dataset", "seed"]],
                         df_rand[["mean_distance", "hand", "dataset", "seed"]]])

# Convert categorical variables
combined_df["hand"] = combined_df["hand"].astype("category")
combined_df["dataset"] = combined_df["dataset"].astype("category")
combined_df["seed"] = combined_df["seed"].astype("category")


print(combined_df)

# Check if the assumptions of ANOVA are met
print("\nShapiro-Wilk Test for normality in combined data (mean_distance):")
shapiro_test = stats.shapiro(combined_df["mean_distance"])
print(f"Shapiro-Wilk Test: W={shapiro_test.statistic:.4f}, p={shapiro_test.pvalue:.4f}")

# Levene’s Test for Homogeneity of Variances (check if variance is equal across datasets)
levene_test = stats.levene(
    combined_df[combined_df["dataset"] == "experiment_1"]["mean_distance"],
    combined_df[combined_df["dataset"] == "experiment_2"]["mean_distance"]
)
print(f"Levene’s Test for Homogeneity of Variance: W={levene_test.statistic:.4f}, p={levene_test.pvalue:.4f}")

# Fit the mixed-effects model
formula = "mean_distance ~ C(dataset) + C(hand) + C(dataset):C(hand)"
mixed_model = smf.mixedlm(formula, data=combined_df, groups=combined_df["seed"])
mixed_result = mixed_model.fit()

# Print the results
print("\nMixed-Effects Model Summary:")
print(mixed_result.summary())

# Plot the results with dataset and other factors
plt.figure(figsize=(8, 6))
sns.boxplot(x="dataset", y="mean_distance", hue="hand", data=combined_df, palette="Set2")
plt.title("Mean Distance by Dataset and Hand")
plt.xlabel("Dataset")
plt.ylabel("Mean Distance")
plt.tight_layout()
plt.show()
