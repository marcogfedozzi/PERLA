import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
# ------------------------------------------------------------------
# 1. Config: map dataset name -> parquet path
# ------------------------------------------------------------------
DATASET_PATHS = {
    "policy_1_saliency": "results/eye_hand_angle/ehd_pscenelpc_s0_20_w1_0_0_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_2_random":   "results/eye_hand_angle/ehd_pscenelpc_s0_20_w0_0_1_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_3_oracle":   "results/eye_hand_angle/ehd_pscenelpc_s0_20_w_fp_jp_np_tp_sp_fs_mp_h_.parquet",
}

HAND_EYE_COLS = ["E_LxH_L", "E_LxH_R", "E_RxH_L", "E_RxH_R"]
FOV_HALF_ANGLE_DEG = 30.0  # adjust to your camera's actual half-FOV


# ------------------------------------------------------------------
# 2. Load + derive per-frame contingency signals
# ------------------------------------------------------------------
def load_and_derive(path: str, policy_name: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    # Best (closest) eye tracking each hand -- binocular "best case" foveation
    df["angle_hand_L"] = df[["E_LxH_L", "E_RxH_L"]].min(axis=1)
    df["angle_hand_R"] = df[["E_LxH_R", "E_RxH_R"]].min(axis=1)

    # Best-tracked hand overall (either hand, whichever is more foveated)
    df["angle_best_hand"] = df[["angle_hand_L", "angle_hand_R"]].min(axis=1)

    df["policy"] = policy_name
    return df


def load_all(dataset_paths: dict) -> pd.DataFrame:
    dfs = [load_and_derive(p, name) for name, p in dataset_paths.items()]
    return pd.concat(dfs, ignore_index=True)


# ------------------------------------------------------------------
# 3. Per-trajectory summary (equal weight per trajectory)
# ------------------------------------------------------------------
def per_trajectory_summary(df: pd.DataFrame, angle_col: str = "angle_best_hand") -> pd.DataFrame:
    def summarize(g):
        vals = g[angle_col].dropna()
        return pd.Series({
            "n_steps": len(vals),
            "mean_angle": vals.mean(),
            "median_angle": vals.median(),
            "std_angle": vals.std(),
            "pct_in_fov": (vals <= FOV_HALF_ANGLE_DEG).mean() * 100,
        })

    return (
        df.groupby(["policy", "traj_idx"])
        .apply(summarize)
        .reset_index()
    )


# ------------------------------------------------------------------
# 4. Dataset-level stats (aggregating trajectory summaries equally)
# ------------------------------------------------------------------
def dataset_level_stats(traj_summary: pd.DataFrame) -> pd.DataFrame:
    agg = traj_summary.groupby("policy").agg(
        n_trajectories=("traj_idx", "nunique"),
        mean_of_traj_means=("mean_angle", "mean"),
        std_of_traj_means=("mean_angle", "std"),
        median_of_traj_medians=("median_angle", "median"),
        mean_pct_in_fov=("pct_in_fov", "mean"),
        std_pct_in_fov=("pct_in_fov", "std"),
    )
    return agg.reset_index()


# ------------------------------------------------------------------
# 5. Pooled frame-level stats (for reference / sanity check only)
# ------------------------------------------------------------------
def frame_level_stats(df: pd.DataFrame, angle_col: str = "angle_best_hand") -> pd.DataFrame:
    def summarize(g):
        vals = g[angle_col].dropna()
        return pd.Series({
            "n_frames": len(vals),
            "mean": vals.mean(),
            "median": vals.median(),
            "std": vals.std(),
            "q25": vals.quantile(0.25),
            "q75": vals.quantile(0.75),
            "pct_in_fov": (vals <= FOV_HALF_ANGLE_DEG).mean() * 100,
        })

    return df.groupby("policy").apply(summarize).reset_index()


# ------------------------------------------------------------------
# 6. Pairwise distributional comparison across policies (KS test)
#    Run on per-trajectory means to respect independence of trajectories
# ------------------------------------------------------------------
def pairwise_ks_tests(traj_summary: pd.DataFrame, value_col: str = "mean_angle") -> pd.DataFrame:
    policies = traj_summary["policy"].unique()
    results = []
    for i in range(len(policies)):
        for j in range(i + 1, len(policies)):
            p1, p2 = policies[i], policies[j]
            v1 = traj_summary.loc[traj_summary.policy == p1, value_col].dropna()
            v2 = traj_summary.loc[traj_summary.policy == p2, value_col].dropna()
            ks_stat, p_val = stats.ks_2samp(v1, v2)
            results.append({
                "policy_a": p1, "policy_b": p2,
                "ks_stat": ks_stat, "p_value": p_val,
                "median_a": v1.median(), "median_b": v2.median(),
            })
    return pd.DataFrame(results)



def plot_hand_eye_stability(traj_summary: pd.DataFrame, dataset_stats: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Distribution of per-trajectory mean angle, by policy
    sns.violinplot(data=traj_summary, x="policy", y="mean_angle", ax=axes[0], cut=0, inner="quartile")
    sns.stripplot(data=traj_summary, x="policy", y="mean_angle", ax=axes[0],
                   color="black", alpha=0.4, size=3, jitter=True)
    axes[0].set_ylabel("Mean hand-eye angle (deg), per trajectory")
    axes[0].set_title("Foveation distance distribution")

    # % of frames in FOV, by policy
    sns.boxplot(data=traj_summary, x="policy", y="pct_in_fov", ax=axes[1])
    axes[1].set_ylabel("% frames hand within FOV")
    axes[1].set_title("Hand visibility proxy")

    plt.tight_layout()
    return fig

# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    df_all = load_all(DATASET_PATHS)

    traj_summary = per_trajectory_summary(df_all, angle_col="angle_best_hand")
    dataset_stats = dataset_level_stats(traj_summary)
    frame_stats = frame_level_stats(df_all, angle_col="angle_best_hand")
    ks_results = pairwise_ks_tests(traj_summary, value_col="mean_angle")

    print("=== Dataset-level (trajectory-weighted) stats ===")
    print(dataset_stats.to_string(index=False))

    print("\n=== Frame-level pooled stats (reference only) ===")
    print(frame_stats.to_string(index=False))

    print("\n=== Pairwise KS test on per-trajectory mean angle ===")
    print(ks_results.to_string(index=False))

    plot_hand_eye_stability(traj_summary, dataset_stats)

    plt.show()