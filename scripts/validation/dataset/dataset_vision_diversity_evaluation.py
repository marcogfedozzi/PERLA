import pandas as pd
import numpy as np
from scipy import stats

DATASET_PATHS = {
    "policy_1_saliency": "results/vision_diversity/vdiv_pscenelpc_s0_20_w1_0_0_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_2_random":   "results/vision_diversity/vdiv_pscenelpc_s0_20_w0_0_1_0_0_fp_jp_np_tp_sp_fs_mp_h_.parquet",
    "policy_3_oracle":   "results/vision_diversity/vdiv_pscenelpc_s0_20_w_fp_jp_np_tp_sp_fs_mp_h_.parquet",
}

JOINT_COLS = ["joint_0", "joint_1", "joint_2", "joint_3"]  # adjust to your DOF count
N_BOOTSTRAP = 200
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------
# 1. Load + reconstruct embedding matrix
# ------------------------------------------------------------------
def load_dataset(path: str, embed_prefix: str = "embed_") -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(path)
    embed_cols = [c for c in df.columns if c.startswith(embed_prefix)]
    if embed_cols:
        Z = df[embed_cols].to_numpy()
    else:
        # list<float> column case
        Z = np.stack(df["embedding"].to_numpy())
    return df, Z


# ------------------------------------------------------------------
# 2. Diversity metrics on a pooled sample
# ------------------------------------------------------------------
def effective_rank(Z: np.ndarray) -> float:
    """Participation ratio: (sum lambda)^2 / sum(lambda^2), on centered features."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = np.cov(Zc, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 0, None)
    return (eigvals.sum() ** 2) / (np.sum(eigvals ** 2) + 1e-12)


def entropy_effective_rank(Z: np.ndarray) -> float:
    """exp(Shannon entropy of normalized eigenvalue spectrum) -- alt. effective-dim estimator."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = np.cov(Zc, rowvar=False)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
    p = eigvals / eigvals.sum()
    H = -np.sum(p * np.log(p))
    return np.exp(H)


def joint_angle_entropy(df: pd.DataFrame, joint_cols: list, bins: int = 30,
                         ranges: dict = None) -> dict:
    """
    Histogram entropy per joint. `ranges` should be fixed globally (across datasets)
    for a fair comparison -- pass explicit (min, max) per joint if you have known limits.
    """
    out = {}
    for c in joint_cols:
        vals = df[c].dropna().to_numpy()
        rng = ranges.get(c) if ranges else (vals.min(), vals.max())
        hist, _ = np.histogram(vals, bins=bins, range=rng, density=True)
        hist = hist[hist > 0]
        bin_width = (rng[1] - rng[0]) / bins
        p = hist * bin_width
        p = p / p.sum()
        out[f"{c}_entropy"] = -np.sum(p * np.log(p))
    return out


# ------------------------------------------------------------------
# 3. Bootstrap over trajectories (respects non-independence within traj.)
# ------------------------------------------------------------------
def bootstrap_diversity(df: pd.DataFrame, Z: np.ndarray, joint_cols: list,
                         n_samples_per_draw: int, n_bootstrap: int = N_BOOTSTRAP,
                         joint_ranges: dict = None) -> pd.DataFrame:
    traj_ids = df["trajectory_id"].unique()
    idx_by_traj = {t: df.index[df["trajectory_id"] == t].to_numpy() for t in traj_ids}

    records = []
    for _ in range(n_bootstrap):
        # resample trajectories with replacement
        sampled_traj = RNG.choice(traj_ids, size=len(traj_ids), replace=True)
        pooled_idx = np.concatenate([idx_by_traj[t] for t in sampled_traj])

        # equalize N across datasets/draws by subsampling frames
        if len(pooled_idx) > n_samples_per_draw:
            pooled_idx = RNG.choice(pooled_idx, size=n_samples_per_draw, replace=False)

        Z_sub = Z[pooled_idx]
        df_sub = df.loc[pooled_idx]

        rec = {
            "eff_rank_participation": effective_rank(Z_sub),
            "eff_rank_entropy": entropy_effective_rank(Z_sub),
        }
        rec.update(joint_angle_entropy(df_sub, joint_cols, ranges=joint_ranges))
        records.append(rec)

    return pd.DataFrame(records)


# ------------------------------------------------------------------
# 4. Run across datasets, with N equalized
# ------------------------------------------------------------------
def compare_datasets(dataset_paths: dict, joint_cols: list = JOINT_COLS):
    loaded = {name: load_dataset(path) for name, path in dataset_paths.items()}

    # global fixed joint ranges (fair histogram comparison across datasets)
    all_df = pd.concat([df for df, _ in loaded.values()], ignore_index=True)
    joint_ranges = {c: (all_df[c].min(), all_df[c].max()) for c in joint_cols}

    # equalize sample budget per bootstrap draw to the smallest dataset's frame count
    min_frames = min(len(df) for df, _ in loaded.values())

    boot_results = {}
    for name, (df, Z) in loaded.items():
        boot_results[name] = bootstrap_diversity(
            df, Z, joint_cols, n_samples_per_draw=min_frames, joint_ranges=joint_ranges
        )
        boot_results[name]["policy"] = name

    all_boot = pd.concat(boot_results.values(), ignore_index=True)
    return all_boot, boot_results


def summarize_and_test(all_boot: pd.DataFrame, metric: str) -> pd.DataFrame:
    summary = all_boot.groupby("policy")[metric].agg(["mean", "std"])
    print(f"\n=== {metric} ===")
    print(summary)

    policies = all_boot["policy"].unique()
    for i in range(len(policies)):
        for j in range(i + 1, len(policies)):
            p1, p2 = policies[i], policies[j]
            v1 = all_boot.loc[all_boot.policy == p1, metric]
            v2 = all_boot.loc[all_boot.policy == p2, metric]
            ks_stat, p_val = stats.ks_2samp(v1, v2)
            print(f"  {p1} vs {p2}: KS={ks_stat:.3f}, p={p_val:.4f}")
    return summary


if __name__ == "__main__":
    all_boot, _ = compare_datasets(DATASET_PATHS)

    metrics = ["eff_rank_participation", "eff_rank_entropy"] + \
              [c for c in all_boot.columns if c.endswith("_entropy") and c != "eff_rank_entropy"]

    for m in metrics:
        summarize_and_test(all_boot, m)