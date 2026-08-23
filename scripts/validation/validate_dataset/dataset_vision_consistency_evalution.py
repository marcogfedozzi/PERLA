import pandas as pd
import numpy as np
from scipy import stats

# ------------------------------------------------------------------
# 1. Config
# ------------------------------------------------------------------
DATASET_PATHS = {
    "policy_1_saliency": "results/vision_consistency/vemb_pscenelpc_s0_20_w1_0_0_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_2_random":   "results/vision_consistency/vemb_pscenelpc_s0_20_w0_0_1_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_3_oracle":   "results/vision_consistency/vemb_pscenelpc_s0_20_w_fp_jp_np_tp_sp_fs_mp_h_.parquet",
}

# Which stability columns to summarize (drop any you didn't collect)
STABILITY_COLS = [
    "CNN_cos_dist",
    "CNN_l2_dist",
    #"dinov2_cos_dist",
    #"dinov2_l2_dist",
    "flow_mag",
]


# ------------------------------------------------------------------
# 2. Load
# ------------------------------------------------------------------
def load_all(dataset_paths: dict) -> pd.DataFrame:
    dfs = []
    for name, path in dataset_paths.items():
        df = pd.read_parquet(path)
        df["policy"] = name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


# ------------------------------------------------------------------
# 3. Per-trajectory summary (equal weight per trajectory)
# ------------------------------------------------------------------
def per_trajectory_summary(df: pd.DataFrame, cols: list = STABILITY_COLS) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]  # skip missing (e.g. no DINOv2)

    def summarize(g):
        out = {"n_pairs": len(g)}
        for c in cols:
            vals = g[c].dropna()
            out[f"{c}_mean"] = vals.mean()
            out[f"{c}_median"] = vals.median()
            out[f"{c}_std"] = vals.std()
        return pd.Series(out)

    return (
        df.groupby(["policy", "traj_idx"])
        .apply(summarize)
        .reset_index()
    )


# ------------------------------------------------------------------
# 4. Dataset-level stats (aggregating trajectory summaries equally)
# ------------------------------------------------------------------
def dataset_level_stats(traj_summary: pd.DataFrame, cols: list = STABILITY_COLS) -> pd.DataFrame:
    cols = [c for c in cols if f"{c}_mean" in traj_summary.columns]
    agg_dict = {}
    for c in cols:
        agg_dict[f"{c}_mean_of_traj_means"] = (f"{c}_mean", "mean")
        agg_dict[f"{c}_std_of_traj_means"] = (f"{c}_mean", "std")
    agg_dict["n_trajectories"] = ("traj_idx", "nunique")

    return traj_summary.groupby("policy").agg(**agg_dict).reset_index()


# ------------------------------------------------------------------
# 5. Pairwise distributional comparison across policies (KS test)
#    Run on per-trajectory means to respect independence of trajectories
# ------------------------------------------------------------------
def pairwise_ks_tests(traj_summary: pd.DataFrame, value_col: str) -> pd.DataFrame:
    policies = traj_summary["policy"].unique()
    results = []
    for i in range(len(policies)):
        for j in range(i + 1, len(policies)):
            p1, p2 = policies[i], policies[j]
            v1 = traj_summary.loc[traj_summary.policy == p1, value_col].dropna()
            v2 = traj_summary.loc[traj_summary.policy == p2, value_col].dropna()
            ks_stat, p_val = stats.ks_2samp(v1, v2)
            results.append({
                "metric": value_col,
                "policy_a": p1, "policy_b": p2,
                "ks_stat": ks_stat, "p_value": p_val,
                "median_a": v1.median(), "median_b": v2.median(),
            })
    return pd.DataFrame(results)


def all_pairwise_ks_tests(traj_summary: pd.DataFrame, cols: list = STABILITY_COLS) -> pd.DataFrame:
    cols = [c for c in cols if f"{c}_mean" in traj_summary.columns]
    return pd.concat(
        [pairwise_ks_tests(traj_summary, f"{c}_mean") for c in cols],
        ignore_index=True,
    )


# ------------------------------------------------------------------
# 6. Plots
# ------------------------------------------------------------------
import matplotlib.pyplot as plt
import seaborn as sns

def plot_stability(traj_summary: pd.DataFrame, cols: list = STABILITY_COLS):
    cols = [c for c in cols if f"{c}_mean" in traj_summary.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 5), squeeze=False)
    axes = axes[0]

    for ax, c in zip(axes, cols):
        sns.violinplot(data=traj_summary, x="policy", y=f"{c}_mean", ax=ax, cut=0, inner="quartile")
        sns.stripplot(data=traj_summary, x="policy", y=f"{c}_mean", ax=ax,
                       color="black", alpha=0.4, size=3, jitter=True)
        ax.set_title(c)
        ax.set_ylabel(f"{c} (mean per traj.)")
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    return fig


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    df_all = load_all(DATASET_PATHS)

    traj_summary = per_trajectory_summary(df_all)
    dataset_stats = dataset_level_stats(traj_summary)
    ks_results = all_pairwise_ks_tests(traj_summary)

    print("=== Dataset-level (trajectory-weighted) stability stats ===")
    print(dataset_stats.to_string(index=False))

    print("\n=== Pairwise KS tests (per-trajectory mean, per metric) ===")
    print(ks_results.to_string(index=False))

    fig = plot_stability(traj_summary)
    fig.savefig("stability_comparison.png", dpi=150)