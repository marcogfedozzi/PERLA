"""General evaluation pipeline for analysing 3D regression performances (with masking)."""

import os
from typing import Any

import arviz as az
import bambi as bmb
import hydra
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import seaborn as sns
from matplotlib.transforms import ScaledTranslation
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.distance import cdist
from scipy.stats import kruskal, wasserstein_distance

plt.style.use("./plot.mplstyle")


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEFAULT_PALETTE = {
    "Canalizing": "#0072B2",
    "Agnostic": "#009E73",
    "Oracle": "#D55E00",
    "Unimodal": "#7570B3",
    "Untrained": "#555533",
    "End2End": "#999933",
}

ABLATION_MARKERS = {"Full": "o", "No-PPC": "s", "No-Vis": "^"}

# Raw column names in the parquet file -> readable names
COLUMN_RENAMES = {
    "s": "Seed",
    "w": "Weights",
    "fp": "FieldParams",
    "jp": "JointParams",
    "np": "NoiseParam",
    "tp": "ToyPath",
    "sp": "SamplePeriod",
    "fs": "FrameSkip",
    "mp": "Pose",
    "h": "Handedness",
}

# Raw ablation names in the data -> display names
ABLATION_RENAMES = {"full": "Full", "novis": "No-Vis", "noppc": "No-PPC"}

# Column holding the run id of the backbone each probe run was trained on.
BACKBONE_COL = "Backbone_Run_ID"

IMG_MAX = 63.0  # largest valid pixel coordinate of a frame
FRAME_CENTER = 31.5  # pixel coordinate used as the center of the frame
VISIBILITY_TOLERANCE = 5.0  # px margin allowed outside the frame
FOVEA_RADIUS = 4.0  # px, boundary fovea / parafovea
PARAFOVEA_RADIUS = 8.0  # px, boundary parafovea / periphery

LOG_FLOOR = 1e-6  # lower clip before taking log of errors
EPS = 1e-12  # numerical safety for determinants / variance ratios


# ----------------------------------------------------------------------------
# Config helpers
# ----------------------------------------------------------------------------
def build_backbone_to_pretrain(
    backbones_by_pretrain: dict[str, list[str]],
) -> dict[str, str]:
    """Invert ``{pretrain_type: [backbone_ids]}`` into a backbone_id -> pretrain_type lookup."""
    backbone_to_pretrain: dict[str, str] = {}

    for pretrain_type, backbone_ids in backbones_by_pretrain.items():
        if not isinstance(backbone_ids, list):
            raise TypeError(
                f"backbones_by_pretrain['{pretrain_type}'] must be a list of backbone ids, "
                f"got {type(backbone_ids)}"
            )

        for backbone_id in map(str, backbone_ids):
            if backbone_id in backbone_to_pretrain:
                raise ValueError(
                    f"Backbone '{backbone_id}' is listed under both "
                    f"'{backbone_to_pretrain[backbone_id]}' and '{pretrain_type}'."
                )
            backbone_to_pretrain[backbone_id] = pretrain_type

    return backbone_to_pretrain


def build_palette(cfg: DictConfig, pretrain_types: list[str]) -> dict[str, str]:
    """Take the palette from the config (or the default) and add colours for any missing types."""
    palette_cfg = cfg.get("palette", None)
    if palette_cfg is None:
        palette = dict(DEFAULT_PALETTE)
    else:
        palette = OmegaConf.to_container(palette_cfg, resolve=True)

    missing = [pt for pt in pretrain_types if pt not in palette]
    if missing:
        fallback_colors = sns.color_palette("tab10", n_colors=len(missing)).as_hex()
        palette.update(zip(missing, fallback_colors))

    return palette


def build_eval_context(cfg: DictConfig) -> dict[str, Any]:
    """Collect everything the evaluation needs from the Hydra config into a plain dict."""
    backbones_by_pretrain = OmegaConf.to_container(cfg.backbones_by_pretrain, resolve=True)

    return {
        "pose": cfg.pose,
        "regr_type": cfg.regr_type,
        "traj_path": cfg.traj_path,
        "plot_path": cfg.plot_path,
        "real3d_label": cfg.real3d_label,
        "regr3d_label": cfg.regr3d_label,
        "real2d_label": cfg.real2d_label,
        "regr2d_label": cfg.regr2d_label,
        "backbones_by_pretrain": backbones_by_pretrain,
        "palette": build_palette(cfg, list(backbones_by_pretrain.keys())),
    }


# ----------------------------------------------------------------------------
# Small shared helpers
# ----------------------------------------------------------------------------
def xyz_cols(label: str) -> list[str]:
    return [f"{label}_x", f"{label}_y", f"{label}_z"]


def eccentricity_labels(d1: float, d2: float, as_int: bool = False) -> list[str]:
    """Names of the three eccentricity bins (fovea / parafovea / periphery)."""
    if as_int:
        d1, d2 = int(d1), int(d2)
    return [
        f"Fovea (<{d1}px)",
        f"Parafovea ({d1}-{d2}px)",
        f"Periphery (>{d2}px)",
    ]


def chamfer_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Symmetric squared Chamfer distance between two point clouds."""
    dist = cdist(points_a, points_b, metric="euclidean")
    return np.mean(np.min(dist, axis=1) ** 2) + np.mean(np.min(dist, axis=0) ** 2)


def significance_stars(p_value: float, alpha: float = 0.05) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < alpha:
        return "*"
    return "ns"


def format_pval(p_value: float, alpha: float = 0.05) -> str:
    """Fixed-width p-value string with significance stars, for console tables."""
    if pd.isna(p_value):
        return "---"
    stars = significance_stars(p_value, alpha)
    if p_value < 0.001:
        return f"<0.001 {stars}"
    return f"{p_value:.3f} {stars:<3}"


def save_figure(fig: plt.Figure, eval_ctx: dict[str, Any], filename: str) -> None:
    fig.savefig(os.path.join(eval_ctx["plot_path"], filename))


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def compute_visibility_mask(
    df: pd.DataFrame,
    mask_labels: list[str],
    tolerances: list[float],
    img_max: float,
) -> pd.Series:
    """True for rows where every masking label lies inside the frame (plus tolerance)."""
    visible = pd.Series(True, index=df.index)
    for label, tol in zip(mask_labels, tolerances):
        visible &= (
            (df[f"{label}_x"] >= -tol)
            & (df[f"{label}_x"] <= img_max + tol)
            & (df[f"{label}_y"] >= -tol)
            & (df[f"{label}_y"] <= img_max + tol)
        )
    return visible


def preprocess_dataframe(
    df: pd.DataFrame,
    real3d_label: str,
    regr3d_label: str,
    real2d_label: str,
    regr2d_label: str,
    mask_labels: str | list[str],
    k: float | list[float] = VISIBILITY_TOLERANCE,
    img_max: float = IMG_MAX,
    d1: float = FOVEA_RADIUS,
    d2: float = PARAFOVEA_RADIUS,
) -> pd.DataFrame:
    """
    Compute visibility filter, 2D/3D errors, distance from frame centre and
    eccentricity region once for the whole DataFrame.

    Expects a ``Pretraining_Type`` column (added by ``load_trajectories``).
    """
    df = df.copy()

    if "Step" not in df.columns:
        df["Step"] = df.groupby(["Run_ID", "Traj_ID", "Ablation"]).cumcount()

    # Global visibility filter
    if isinstance(mask_labels, str):
        mask_labels = [mask_labels]
    if isinstance(k, (int, float)):
        k = [k] * len(mask_labels)
    elif len(k) != len(mask_labels):
        raise ValueError(f"Got {len(mask_labels)} labels for masking but {len(k)} tolerances: {k}.")

    df = df[compute_visibility_mask(df, mask_labels, k, img_max)].copy()

    # Errors and distances
    xyz_real, xyz_regr = xyz_cols(real3d_label), xyz_cols(regr3d_label)
    df["Error_3D"] = np.linalg.norm(df[xyz_real].to_numpy() - df[xyz_regr].to_numpy(), axis=1)

    xy_real = [f"{real2d_label}_x", f"{real2d_label}_y"]
    xy_regr = [f"{regr2d_label}_x", f"{regr2d_label}_y"]
    df["Error_2D"] = np.linalg.norm(df[xy_real].to_numpy() - df[xy_regr].to_numpy(), axis=1)

    df["Distance_From_Center_2D"] = np.linalg.norm(df[xy_real].to_numpy() - FRAME_CENTER, axis=1)

    # Eccentricity binning
    dist = df["Distance_From_Center_2D"]
    df["Eccentricity_Region"] = np.select(
        [dist < d1, (dist >= d1) & (dist < d2), dist >= d2],
        eccentricity_labels(d1, d2),
        default="Unknown",
    )

    return df


# ----------------------------------------------------------------------------
# Ablation / eccentricity analysis
# ----------------------------------------------------------------------------
def compute_trajectory_metrics(df_vis: pd.DataFrame, eval_ctx: dict[str, Any]) -> pd.DataFrame:
    """Per-trajectory Chamfer distance, covariance-volume ratio and 3D error statistics."""
    real_cols = xyz_cols(eval_ctx["real3d_label"])
    regr_cols = xyz_cols(eval_ctx["regr3d_label"])
    group_cols = ["Pretraining_Type", "Ablation", "Run_ID", "Traj_ID"]

    rows = []
    for (pretrain, ablation, run_id, _traj_id), group in df_vis.groupby(group_cols):
        if len(group) < 2:
            continue

        real_pts = group[real_cols].to_numpy()
        regr_pts = group[regr_cols].to_numpy()

        det_real = np.linalg.det(np.cov(real_pts, rowvar=False))
        det_regr = np.linalg.det(np.cov(regr_pts, rowvar=False))

        rows.append({
            "Pretraining_Type": pretrain,
            "Ablation": ablation,
            "Run_ID": run_id,
            "Visible_Steps": len(group),
            "Chamfer_Distance": chamfer_distance(real_pts, regr_pts),
            "Volume_Ratio": (det_regr + EPS) / (det_real + EPS),
            "Mean_3D_Error": group["Error_3D"].mean(),
            "Median_3D_Error": group["Error_3D"].median(),
        })

    return pd.DataFrame(rows)


def summarize_trajectory_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    return (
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


def _shift_xticklabels(ax: plt.Axes, offsets_pt: list[list[float]]) -> None:
    """Nudge each x tick label by (dx, dy) points."""
    for label, (dx, dy) in zip(ax.get_xticklabels(), offsets_pt):
        shift = ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
        label.set_transform(label.get_transform() + shift)


def plot_error_by_eccentricity(
    df_vis: pd.DataFrame,
    eval_ctx: dict[str, Any],
    d1: float,
    d2: float,
) -> None:
    """Point plot of the median 3D error per eccentricity region, one panel per ablation."""
    n_ablations = df_vis["Ablation"].nunique()
    n_pretrains = df_vis["Pretraining_Type"].nunique()
    markers = ["o", "s", "D", "X", "^", "v"][:n_pretrains]
    estimator = "median"

    g = sns.catplot(
        data=df_vis,
        x="Eccentricity_Region",
        y="Error_3D",
        estimator=estimator,
        hue="Pretraining_Type",
        hue_order=eval_ctx["palette"].keys(),
        col="Ablation" if n_ablations > 1 else None,
        kind="point",
        order=eccentricity_labels(d1, d2),
        palette=eval_ctx["palette"],
        errorbar=("pi", 50),
        dodge=0.4,
        markers=markers,
        linestyle=":",
        err_kws={"linewidth": 1.5},
        capsize=0.03,
        height=5,
        aspect=1.2,
        sharey=True,
    )

    g.figure.suptitle(
        "Instantaneous 3D Prediction Error by Visual Eccentricity", y=1.05, fontweight="bold"
    )
    g.set_axis_labels("", "")
    g.legend.set_title("Condition")
    if n_ablations > 1:
        g.set_titles("Ablation: {col_name}")

    tick_label_offsets = [[7, 0], [0, -17], [-7, 0]]
    for ax in g.axes.flatten():
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.tick_params(labelsize=14)
        ax.set_xticklabels(eccentricity_labels(d1, d2, as_int=True))
        _shift_xticklabels(ax, tick_label_offsets)

        # Lengthen the central tick so it reaches the downward-shifted label
        ax.xaxis.get_major_ticks()[1].tick1line.set_markersize(21)

    g.figure.supxlabel("2D Distance from Frame Center", y=-0.1)
    g.figure.supylabel(f"{estimator.capitalize()} 3D Error (m)", x=0.005)

    filename = (
        f"{estimator}_distance_ablation_{eval_ctx['pose']}_{len(eval_ctx['real2d_label'])}.pdf"
    )
    save_figure(plt.gcf(), eval_ctx, filename)
    plt.close()


def analyze_ablation_and_eccentricity(
    df_vis: pd.DataFrame,
    eval_ctx: dict[str, Any],
    d1: float = FOVEA_RADIUS,
    d2: float = PARAFOVEA_RADIUS,
) -> pd.DataFrame:
    """Evaluate 3D tracking across ablation modes and plot error vs. eccentricity."""
    print("\n================ TOTAL VISIBLE STEPS ================")
    steps_summary = (
        df_vis.groupby(["Pretraining_Type", "Ablation"])
        .size()
        .reset_index(name="Valid_Visible_Frames")
    )
    print(steps_summary.to_string(index=False))

    metrics_df = compute_trajectory_metrics(df_vis, eval_ctx)
    summary_df = summarize_trajectory_metrics(metrics_df)

    print("\n================ ABLATION SUMMARY (VISIBLE FRAMES ONLY) ================")
    print(summary_df.to_string(index=False, float_format="%.4f"))

    plot_error_by_eccentricity(df_vis, eval_ctx, d1, d2)

    return summary_df


# ----------------------------------------------------------------------------
# Single-ablation violin plot
# ----------------------------------------------------------------------------
def _add_significance_brackets(
    ax: plt.Axes,
    df_ablation: pd.DataFrame,
    dunn_matrix: pd.DataFrame,
    policy_order: list[str],
    alpha: float,
) -> None:
    """Draw a bracket with stars above every significantly different pair of policies."""
    x_map = {policy: idx for idx, policy in enumerate(policy_order)}

    errors = df_ablation["Error_3D"]
    y_span = errors.max() - errors.min()
    bracket_h = y_span * 0.02
    step_h = y_span * 0.06
    current_y = errors.quantile(0.98) + y_span * 0.04

    policies = [p for p in dunn_matrix.columns if p in x_map]
    for i, p1 in enumerate(policies):
        for p2 in policies[i + 1:]:
            stars = significance_stars(dunn_matrix.loc[p1, p2], alpha)
            if stars == "ns":  # skip non-significant pairs to avoid clutter
                continue

            x1, x2 = sorted([x_map[p1], x_map[p2]])
            ax.plot(
                [x1, x1, x2, x2],
                [current_y, current_y + bracket_h, current_y + bracket_h, current_y],
                lw=1.2,
                c="black",
            )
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


def plot_single_ablation_3d_error(
    df_ablation: pd.DataFrame,
    eval_ctx: dict[str, Any],
    palette: dict | None = None,
    ablation: str = "Full",
    dunn_matrix: pd.DataFrame | None = None,
    alpha: float = 0.05,
    max_strip_points: int = 150,
) -> plt.Figure:
    """Violin plot of frame-level 3D error with trajectory-median points overlaid."""
    present = df_ablation["Pretraining_Type"].unique()
    if palette is not None:
        policy_order = [p for p in palette if p in present]
    else:
        policy_order = list(present)
        palette = sns.color_palette()

    # Trajectory-level medians for a clean stripplot
    traj_summary = (
        df_ablation.groupby(["Pretraining_Type", "Run_ID", "Traj_ID"])["Error_3D"]
        .median()
        .reset_index(name="median_traj_error")
    )
    if len(traj_summary) > max_strip_points * len(policy_order):
        traj_summary = traj_summary.groupby("Pretraining_Type", group_keys=True).apply(
            lambda x: x.sample(min(len(x), max_strip_points), random_state=42)
        )

    fig, ax = plt.subplots(figsize=(8, 5))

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

    ax.set_ylabel("Instantaneous 3D Error (m)", fontweight="bold")
    ax.set_xlabel("Pretraining Type", fontweight="bold")
    ax.set_title(
        f"3D Prediction Error Distribution (Ablation: {ablation})", fontweight="bold", pad=12
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center")

    if dunn_matrix is not None:
        _add_significance_brackets(ax, df_ablation, dunn_matrix, policy_order, alpha)

    plt.tight_layout()
    filename = f"median_overall_{ablation}_{eval_ctx['pose']}_{len(eval_ctx['real2d_label'])}.pdf"
    save_figure(fig, eval_ctx, filename)
    plt.close()

    return fig


# ----------------------------------------------------------------------------
# Spatial distribution statistics
# ----------------------------------------------------------------------------
def sample_matched_steps(
    df_ablation: pd.DataFrame,
    eval_ctx: dict[str, Any],
    n_samples: int,
) -> pd.DataFrame:
    """
    Trajectory-stratified sampling: pick random steps from every trajectory, and for
    each step one random run per pretraining type, recording real/regressed 3D coords.
    """
    real_cols = xyz_cols(eval_ctx["real3d_label"])
    regr_cols = xyz_cols(eval_ctx["regr3d_label"])
    pretrain_to_runs = df_ablation.groupby("Pretraining_Type")["Run_ID"].unique().to_dict()

    traj_ids = df_ablation["Traj_ID"].unique()
    steps_per_traj = max(1, n_samples // len(traj_ids))

    records = []
    for traj_id in traj_ids:
        traj_df = df_ablation[df_ablation["Traj_ID"] == traj_id]
        available_steps = traj_df["Step"].unique()
        if len(available_steps) == 0:
            continue

        sampled_steps = np.random.choice(
            available_steps, size=min(steps_per_traj, len(available_steps)), replace=False
        )

        for step in sampled_steps:
            step_df = traj_df[traj_df["Step"] == step]
            if step_df.empty:
                continue

            first_row = step_df.iloc[0]
            real_xyz = first_row[real_cols].to_numpy(dtype=float)

            for pretrain, runs in pretrain_to_runs.items():
                run_rows = step_df[step_df["Run_ID"] == np.random.choice(runs)]
                if run_rows.empty:
                    continue

                regr_xyz = run_rows.iloc[0][regr_cols].to_numpy(dtype=float)
                err_xyz = regr_xyz - real_xyz

                records.append({
                    "Pretraining_Type": pretrain,
                    "Distance_From_Center_2D": first_row["Distance_From_Center_2D"],
                    **dict(zip(["Real_X", "Real_Y", "Real_Z"], real_xyz)),
                    **dict(zip(["Regr_X", "Regr_Y", "Regr_Z"], regr_xyz)),
                    **dict(zip(["Error_X", "Error_Y", "Error_Z"], err_xyz)),
                    "Error_3D": np.linalg.norm(err_xyz),
                })

    return pd.DataFrame(records)


def run_posthoc_tests(
    df_ablation: pd.DataFrame,
    sampled_df: pd.DataFrame,
    ablation: str,
    pose: Any,
    alpha: float,
) -> pd.DataFrame | None:
    """Kruskal-Wallis omnibus test, followed by Dunn's test (Holm) if significant."""
    run_medians = (
        df_ablation.groupby(["Pretraining_Type", "Run_ID"])["Error_3D"].median().reset_index()
    )
    kw_stat, kw_pvalue = kruskal(
        *[group["Error_3D"].values for _, group in run_medians.groupby("Pretraining_Type")]
    )

    print("\n" + "=" * 65)
    print(f" OMNIBUS TEST: KRUSKAL-WALLIS ({ablation.upper()}) ({str(pose).upper()})")
    print("=" * 65)
    print(f"H-statistic: {kw_stat:.4f}")
    print(f"p-value    : {kw_pvalue:.4e}")

    if kw_pvalue >= alpha:
        print(
            f"Result     : NOT SIGNIFICANT (p >= {alpha}). "
            "Pretraining types do not differ significantly."
        )
        return None

    print(f"Result     : SIGNIFICANT (p < {alpha}). Proceeding to Dunn's post-hoc test.")
    print("=" * 65)

    dunn_matrix = sp.posthoc_dunn(
        sampled_df, val_col="Error_3D", group_col="Pretraining_Type", p_adjust="holm"
    )
    print("\n--- DUNN'S TEST WITH HOLM CORRECTION ---")
    print(dunn_matrix.map(lambda p: format_pval(p, alpha)).to_string())
    return dunn_matrix


def compute_fidelity_metrics(sampled_df: pd.DataFrame) -> pd.DataFrame:
    """Per-pretraining-type distribution fidelity between real and regressed 3D positions."""
    rows = []
    for pretrain, group in sampled_df.groupby("Pretraining_Type", sort=False):
        real_3d = group[["Real_X", "Real_Y", "Real_Z"]].values
        regr_3d = group[["Regr_X", "Regr_Y", "Regr_Z"]].values

        wasserstein = np.mean(
            [wasserstein_distance(real_3d[:, i], regr_3d[:, i]) for i in range(3)]
        )
        variance_ratio = np.mean(np.var(regr_3d, axis=0) / (np.var(real_3d, axis=0) + 1e-8))

        rows.append({
            "Pretraining_Type": pretrain,
            "Median_3D_Error": group["Error_3D"].median(),
            "Mean_3D_Error": group["Error_3D"].mean(),
            "Wasserstein_3D": wasserstein,
            "Variance_Ratio": variance_ratio,
            "Chamfer_Distance": chamfer_distance(real_3d, regr_3d),
        })

    return pd.DataFrame(rows).sort_values("Median_3D_Error")


def analyze_spatial_distributions_and_errors(
    df_ablation: pd.DataFrame,
    eval_ctx: dict[str, Any],
    palette: dict,
    s: int = 1000,
    random_seed: int = 42,
    alpha: float = 0.05,
    ablation: str = "full",
) -> pd.DataFrame | None:
    """Sampling, post-hoc tests and fidelity metrics for one ablation condition."""
    np.random.seed(random_seed)

    sampled_df = sample_matched_steps(df_ablation, eval_ctx, n_samples=s)
    if sampled_df.empty:
        print(f"Warning: No records sampled for ablation {ablation}.")
        return None

    dunn_matrix = run_posthoc_tests(df_ablation, sampled_df, ablation, eval_ctx["pose"], alpha)

    res_df = compute_fidelity_metrics(sampled_df)
    print(f"\nQUANTITATIVE DISTRIBUTION FIDELITY METRICS ({ablation.upper()})")
    print(res_df.to_string(index=False, float_format="%.4f"))
    print("=" * 70)

    return dunn_matrix


# ----------------------------------------------------------------------------
# Intraclass correlation
# ----------------------------------------------------------------------------
def icc1(df: pd.DataFrame, group_col: str, value_col: str) -> float:
    """One-way random-effects ICC(1) for (possibly unbalanced) groups."""
    groups = df.groupby(group_col)[value_col]
    avg_group_size = groups.size().mean()
    grand_mean = df[value_col].mean()

    ms_between = (
        groups.apply(lambda g: len(g) * (g.mean() - grand_mean) ** 2).sum() / (groups.ngroups - 1)
    )
    ms_within = (
        groups.apply(lambda g: ((g - g.mean()) ** 2).sum()).sum() / (len(df) - groups.ngroups)
    )

    return (ms_between - ms_within) / (ms_between + (avg_group_size - 1) * ms_within)


def per_group_icc(df: pd.DataFrame) -> None:
    """Print ICC(1) of run-level median errors across backbones, per pretraining type."""
    df_agg = (
        df.groupby(["Pretraining_Type", "Backbone_ID", "Run_ID"])["Error_3D"]
        .median()  # or mean, whichever matches the KW aggregation choice
        .reset_index()
    )
    print("*" * 5, " ICC1 ", "*" * 5)
    for pretrain, sub in df_agg.groupby("Pretraining_Type"):
        print(pretrain, icc1(sub, group_col="Backbone_ID", value_col="Error_3D"))
    print("-" * 20)


# ----------------------------------------------------------------------------
# Bayesian mixed models: plotting
# ----------------------------------------------------------------------------
def _plot_back_transformed_estimate(
    ax: plt.Axes,
    row: pd.Series,
    x: float,
    marker: str,
    color: str,
    **errorbar_kwargs,
) -> None:
    """Plot one posterior estimate (log scale in `row`) back on the linear scale."""
    y = np.exp(row["estimate"])
    y_err_lower = y - np.exp(row["lower_3.0%"])
    y_err_upper = np.exp(row["upper_97.0%"]) - y

    ax.errorbar(
        x=x,
        y=y,
        yerr=[[y_err_lower], [y_err_upper]],
        fmt=marker,
        color=color,
        ecolor=color,
        zorder=3,
        **errorbar_kwargs,
    )


def _marker_legend_handles(ablation_order: list[str], markersize: int) -> list[mlines.Line2D]:
    return [
        mlines.Line2D(
            [], [], color="gray", marker=ABLATION_MARKERS[ab],
            linestyle="None", markersize=markersize, label=ab,
        )
        for ab in ablation_order
    ]


def _color_legend_handles(
    pretrain_order: list[str], palette: dict[str, str], markersize: int
) -> list[mlines.Line2D]:
    return [
        mlines.Line2D(
            [], [], color=palette[pt], marker="o",
            linestyle="None", markersize=markersize, label=pt,
        )
        for pt in pretrain_order
    ]


def plot_lmm_model(model, results, conditional: list[str], palette: dict[str, str]):
    """Posterior estimate of the error for each (pretraining type, ablation) pair."""
    preds_df = bmb.interpret.predictions(model, results, conditional)

    # Plain strings avoid pandas categorical indexing issues
    preds_df["Pretraining_Type"] = preds_df["Pretraining_Type"].astype(str)
    preds_df["Ablation"] = preds_df["Ablation"].astype(str)

    pretrain_order = [pt for pt in DEFAULT_PALETTE if pt in preds_df["Pretraining_Type"].values]
    ablation_order = [ab for ab in ABLATION_MARKERS if ab in preds_df["Ablation"].values]

    # Horizontal offsets so ablations don't overlap within one x tick
    offsets = dict(zip(ablation_order, np.linspace(-0.18, 0.18, len(ablation_order))))

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, pt in enumerate(pretrain_order):
        color = palette.get(pt, "#333333")
        for ab in ablation_order:
            sub = preds_df[(preds_df["Pretraining_Type"] == pt) & (preds_df["Ablation"] == ab)]
            if sub.empty:
                continue

            _plot_back_transformed_estimate(
                ax, sub.iloc[0], x=i + offsets[ab], marker=ABLATION_MARKERS[ab], color=color,
                markersize=8, capsize=4, capthick=1.2, elinewidth=1.5,
            )

    ax.set_xticks(range(len(pretrain_order)))
    ax.set_xticklabels(pretrain_order)
    ax.set_xlabel("Condition", labelpad=8)
    ax.set_ylabel(r"$\Delta d_{\text{TH}}$")
    ax.set_title(r"Posterior $\Delta d_{\text{TH}}$ Distribution")
    ax.grid(True, linestyle=":", alpha=0.6, zorder=1)

    # Two exterior legends: marker shape = ablation, colour = condition
    ablation_legend = ax.legend(
        handles=_marker_legend_handles(ablation_order, markersize=8),
        title="Ablation",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
    )
    ax.add_artist(ablation_legend)
    ax.legend(
        handles=_color_legend_handles(pretrain_order, palette, markersize=8),
        title="Condition",
        bbox_to_anchor=(1.02, 0.58),
        loc="upper left",
        frameon=True,
    )

    return fig, ax


def _find_column(df: pd.DataFrame, keyword: str, default: str) -> str:
    """First column whose name contains `keyword`, else `default`."""
    return next((col for col in df.columns if keyword in col), default)


def _filter_contains(df: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    """Rows whose (stringified) `column` contains `value`, case-insensitively."""
    return df[df[column].astype(str).str.contains(value, case=False, na=False)]


def plot_lmm_spatial_facets(model, results, palette: dict[str, str]):
    """Posterior estimates per (pretraining type, ablation), one panel per eccentricity region."""
    preds_df = bmb.interpret.predictions(
        model,
        results,
        conditional=["Pretraining_Type", "Ablation", "Eccentricity_Region"],
    )

    # Debug output to verify the column names produced by this Bambi version
    print("Columns returned by predictions:", preds_df.columns)
    print(
        "Unique values in region column:",
        preds_df.select_dtypes(include=["object", "category"]).columns,
    )

    pretrain_order = ["Canalizing", "Agnostic", "Oracle", "Unimodal"]
    ablation_order = ["Full", "No-Vis", "No-PPC"]
    regions = ["Fovea", "Parafovea", "Periphery"]

    region_col = _find_column(preds_df, "Eccentricity", "Eccentricity_Region")
    pretrain_col = _find_column(preds_df, "Pretraining", "Pretraining_Type")
    ablation_col = _find_column(preds_df, "Ablation", "Ablation")

    offsets = dict(zip(ablation_order, np.linspace(-0.18, 0.18, len(ablation_order))))

    fig, axes = plt.subplots(1, len(regions), figsize=(16, 5.5), sharey=True)

    for ax, region in zip(axes, regions):
        region_df = _filter_contains(preds_df, region_col, region)

        for i, pt in enumerate(pretrain_order):
            color = palette.get(pt, "#333333")
            pt_df = _filter_contains(region_df, pretrain_col, pt)

            for ab in ablation_order:
                sub = _filter_contains(pt_df, ablation_col, ab)
                if sub.empty:
                    continue

                _plot_back_transformed_estimate(
                    ax, sub.iloc[0], x=i + offsets[ab], marker=ABLATION_MARKERS[ab], color=color,
                    markersize=7, capsize=3, elinewidth=1.2,
                )

        ax.set_xticks(range(len(pretrain_order)))
        ax.set_xticklabels(pretrain_order, fontsize=10, rotation=20)
        ax.set_xlabel("Condition", fontsize=11, fontweight="bold")
        ax.set_title(f"Region: {region}", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6, zorder=1)

    axes[0].set_ylabel(r"$\Delta d_{\text{HOA}} (m)$", fontsize=13, fontweight="bold")

    # Legends on the right-most panel: ablation on top, condition below
    ablation_legend = axes[-1].legend(
        handles=_marker_legend_handles(ablation_order, markersize=7),
        title="Ablation",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
    )
    axes[-1].add_artist(ablation_legend)
    axes[-1].legend(
        handles=_color_legend_handles(pretrain_order, palette, markersize=7),
        title="Condition",
        bbox_to_anchor=(1.02, 0.52),
        loc="upper left",
        frameon=True,
    )

    return fig, axes


# ----------------------------------------------------------------------------
# Bayesian mixed models: fitting
# ----------------------------------------------------------------------------
def aggregate_log_run_errors(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Median 3D error per run (within `group_cols`), plus its log for a Gaussian model."""
    df_agg = (
        df.groupby(group_cols)["Error_3D"]
        .median()  # or mean, whichever matches the KW aggregation choice
        .reset_index()
    )
    df_agg["log_Error_3D"] = np.log(df_agg["Error_3D"].clip(lower=LOG_FLOOR))
    return df_agg


def fit_bayesian_model(formula: str, data: pd.DataFrame, build_only_first: bool = False):
    """Build and sample a Gaussian Bambi model; returns (model, inference data)."""
    model = bmb.Model(formula, data=data, family="gaussian")
    model.build()
    if build_only_first:
        print(model)
        model.plot_priors()

    results = model.fit(draws=2000, tune=1500, chains=4, target_accept=0.99)
    return model, results


def linear_mixed_model(df: pd.DataFrame, eval_ctx: dict[str, Any]) -> None:
    """Pretraining_Type x Ablation model, with convergence diagnostics and plots."""
    df_agg = aggregate_log_run_errors(df, ["Pretraining_Type", "Backbone_ID", "Run_ID", "Ablation"])
    print(df_agg)

    formula = (
        "log_Error_3D ~ Pretraining_Type * Ablation + "
        "(1 | Pretraining_Type:Backbone_ID) + "
        "(1 | Pretraining_Type:Backbone_ID:Run_ID)"
    )
    model, results = fit_bayesian_model(formula, df_agg, build_only_first=True)

    # Convergence: r_hat ~ 1.00, ess_bulk / ess_tail comfortably large (> 400 rule of thumb)
    print("*" * 10)
    summary = az.summary(
        results,
        var_names=["Pretraining_Type", "Ablation", "1|Pretraining_Type:Backbone_ID"],
    )
    print(summary)
    print("*" * 10)

    # Visual check for divergences and mixing
    az.plot_trace(results, var_names=["Pretraining_Type", "Ablation"])

    # Number of divergent transitions (should be ~0)
    print(results.sample_stats.diverging.sum().item())
    model.predict(results, kind="pps")
    az.plot_ppc(results)

    fig, _ax = plot_lmm_model(model, results, ["Pretraining_Type", "Ablation"], eval_ctx["palette"])
    plt.tight_layout()
    save_figure(fig, eval_ctx, "gllm.pdf")

    # Pairwise contrasts between pretraining types, with credible intervals
    comparisons = bmb.interpret.comparisons(
        model, results, contrast="Pretraining_Type", conditional="Ablation"
    )
    print(comparisons)


def linear_mixed_model_regions(df: pd.DataFrame, eval_ctx: dict[str, Any]) -> None:
    """Pretraining_Type x Ablation x Eccentricity_Region model."""
    df_agg = aggregate_log_run_errors(
        df, ["Pretraining_Type", "Backbone_ID", "Run_ID", "Ablation", "Eccentricity_Region"]
    )

    formula = (
        "log_Error_3D ~ Pretraining_Type * Ablation * Eccentricity_Region + "
        "(1 | Pretraining_Type:Backbone_ID) + "
        "(1 | Pretraining_Type:Backbone_ID:Run_ID)"
    )
    model, results = fit_bayesian_model(formula, df_agg)

    fig, _axes = plot_lmm_spatial_facets(model, results, eval_ctx["palette"])
    plt.tight_layout()
    save_figure(fig, eval_ctx, "gllm_region.pdf")

    # Swap the contrast and conditionals to see how one factor depends on the other two
    comparisons = bmb.interpret.comparisons(
        model,
        results,
        contrast="Ablation",
        conditional=["Eccentricity_Region", "Pretraining_Type"],
    )
    print(comparisons)


# ----------------------------------------------------------------------------
# Pipeline entry points
# ----------------------------------------------------------------------------
def run_3d_evaluation_pipeline(df: pd.DataFrame, eval_ctx: dict[str, Any]) -> None:
    """Run all analyses on the preprocessed, visibility-filtered dataframe."""
    analyze_ablation_and_eccentricity(df, eval_ctx, d1=FOVEA_RADIUS, d2=PARAFOVEA_RADIUS)
    linear_mixed_model(df, eval_ctx)
    linear_mixed_model_regions(df, eval_ctx)


def load_trajectories(
    eval_ctx: dict[str, Any],
    backbone_to_pretrain: dict[str, str],
) -> pd.DataFrame:
    """
    Read the parquet file, keep the rows whose backbone is listed in the config
    (and the configured pose), and label each row with its pretraining type.
    """
    df = pd.read_parquet(eval_ctx["traj_path"]).rename(columns=COLUMN_RENAMES)

    if BACKBONE_COL not in df.columns:
        raise KeyError(f"Expected a '{BACKBONE_COL}' column in {eval_ctx['traj_path']}.")
    df[BACKBONE_COL] = df[BACKBONE_COL].astype(str)

    missing = set(backbone_to_pretrain) - set(df[BACKBONE_COL].unique())
    if missing:
        print(f"Warning: backbones in config but not in data: {sorted(missing)}")

    df = df[df[BACKBONE_COL].isin(backbone_to_pretrain)].reset_index(drop=True)

    if "Pose" in df.columns and eval_ctx["pose"] is not None:
        df = df[df["Pose"] == eval_ctx["pose"]].reset_index(drop=True)

    df = df.replace(ABLATION_RENAMES)

    # Always derived from the config, so it can't disagree with the backbone list
    df["Pretraining_Type"] = df[BACKBONE_COL].map(backbone_to_pretrain)

    return df


@hydra.main(
    version_base="1.3.2", config_path="config/evaluation", config_name="toy_regression_evaluation"
)
def main(cfg: DictConfig) -> None:
    eval_ctx = build_eval_context(cfg)
    backbone_to_pretrain = build_backbone_to_pretrain(eval_ctx["backbones_by_pretrain"])

    os.makedirs(eval_ctx["plot_path"], exist_ok=True)

    df = load_trajectories(eval_ctx, backbone_to_pretrain)

    print("Preprocessing dataframe...")
    df_vis = preprocess_dataframe(
        df,
        real3d_label=eval_ctx["real3d_label"],
        regr3d_label=eval_ctx["regr3d_label"],
        real2d_label=eval_ctx["real2d_label"],
        regr2d_label=eval_ctx["regr2d_label"],
        mask_labels=eval_ctx["real2d_label"],
        k=VISIBILITY_TOLERANCE,
        img_max=IMG_MAX,
        d1=FOVEA_RADIUS,
        d2=PARAFOVEA_RADIUS,
    )

    run_3d_evaluation_pipeline(df_vis, eval_ctx)


if __name__ == "__main__":
    main()