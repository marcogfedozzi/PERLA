import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# =============================================================================
# 1. Data Loading and Preprocessing
# =============================================================================

# Load the dataset
df = pd.read_csv("results/distances.csv")

# Convert variables to appropriate types:
# 'hand' is categorical (left or right) and the simulation seed is treated separately.
categorical_vars = ["hand", "weights", "field_params", "noise_params", "scheduler_periods", "toys_path"]
for var in categorical_vars:
    df[var] = df[var].astype("category")

# Check for missing values.
if df.isnull().values.any():
    raise ValueError("Missing values detected. Please handle them before proceeding.")
else:
    print("No missing values detected.")

# =============================================================================
# 2. Preliminary Assumption Checks for ANOVA
# =============================================================================

# NOTE: While mixed-effects models are robust to some assumption violations,
# we still assess basic distributional properties of the dependent variable.

# 2.1. Check Normality of the 'mean_distance'
shapiro_test = stats.shapiro(df["mean_distance"])
print(f"Shapiro-Wilk Test for mean_distance: W={shapiro_test.statistic:.4f}, p={shapiro_test.pvalue:.4f}")
if shapiro_test.pvalue < 0.05:
    print("Warning: mean_distance may not be normally distributed. Consider transformations if necessary.")
else:
    print("mean_distance appears normally distributed (p >= 0.05).")

# 2.2. Check Homogeneity of Variance using Levene's Test
# For simplicity, we check variance homogeneity across one of the key fixed factors (hand) 
# as an example. More extensive checks can be performed for each factor.
levene_test = stats.levene(
    df[df["hand"] == df["hand"].cat.categories[0]]["mean_distance"],
    df[df["hand"] == df["hand"].cat.categories[1]]["mean_distance"]
)
print(f"Levene’s Test for Homogeneity by 'hand': W={levene_test.statistic:.4f}, p={levene_test.pvalue:.4f}")
if levene_test.pvalue < 0.05:
    print("Warning: The variances between 'hand' groups are significantly different.")
else:
    print("Variances between 'hand' groups appear homogeneous.")

# =============================================================================
# 3. Mixed-Effects Model (Mixed-Effects ANOVA)
# =============================================================================

# Rationale:
# We treat "seed" as a random effect because it represents random variation from the simulation.
# "hand" and the controlled experimental parameters (weights, field_params, noise_params, 
# scheduler_periods, toys_path) are treated as fixed effects.
# This model formulation enables us to generalize our conclusions to other potential seeds while
# assessing the impact of the fixed factors.

formula = ("mean_distance ~ hand + weights + field_params + noise_params + "
           "scheduler_periods + toys_path")

# Fit the mixed-effects model with a random intercept for 'seed'
mixed_model = smf.mixedlm(formula, data=df, groups=df["seed"])
mixed_result = mixed_model.fit()

print("\nMixed-Effects Model Summary:")
print(mixed_result.summary())

