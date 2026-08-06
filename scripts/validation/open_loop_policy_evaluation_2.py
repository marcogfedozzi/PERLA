import numpy as np
from scipy import stats
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt

TRAJECTORY_DIR = "trajectories/"

JEPA_IDs = [
    "17c52c1d",
    "15a45581",
    "66a7e319",
    "924d3b45",
    "7177229c",
    "c489baf4",
    "72c9b561",
    "d677263b",
    "40724f8e",
    "4bc62fa1",
    "9a1da0ae",
    "dda90f49",
    "9f19dbd1",
    "3f92c71f",
    "eccff32b",

    "a1421a0b",
    "934694df",
    "0c4f38e9",
    "1621afd6",
    "8fc9c2c0",
	"9b6e33bf",
	"1a419581",
	"2fa1a144",
	"b31ab412",
	"5bc0be39",
	"7e719ef5",
	"c65a1b05",
	"31f9d0bc",
	"b6f073a0",
	"ddbad259",

    "446c0ec1",
    "9a95d6c3",
    "fa4d128f",
    "52dec9c6",
    "b6fc9136",
]

CLTT_IDs = [
    "722d50fa",
    "06b7e1d4",
    "fe19da3e",
    "ca3f287d",
    "196baf61",
	"da17f238",
	"58698cc9",
	"213720cb",
	"77711efa",
	"572385d9",
	"0a778b14",
	"02fac7d8",
	"121deefd",
	"54c169ce",
	"e11a870a",

    "12da192c",
    "cec1d402",
    "a42797ca",
    "04e203f4",
    "9eed4b27",
    "441ca0ca",
    "3360a5df",
    "7984c945",
    "63bd7c52",
    "3f2fdc2b",
    "09a18574",
    "c5c1c9b3",
    "dba9e203",
    "83bc4849",
    "93d3359a",

    "33fc7f6a",
    "4f8d5080",
    "2c01c07f",
    "f741fd3b",
    "8753d834",
]

NONE_IDs = [
    "446c0ec1",
    "9a95d6c3",
    "fa4d128f",
    "52dec9c6",
    "b6fc9136",

    "33fc7f6a",
    "4f8d5080",
    "2c01c07f",
    "f741fd3b",
    "8753d834",
]

CNLZD_IDs = [
    "17c52c1d",
    "15a45581",
    "66a7e319",
    "924d3b45",
    "7177229c",
    "c489baf4",
    "72c9b561",
    "d677263b",
    "40724f8e",
    "4bc62fa1",
    "9a1da0ae",
    "dda90f49",
    "9f19dbd1",
    "3f92c71f",
    "eccff32b",

    "722d50fa",
    "06b7e1d4",
    "fe19da3e",
    "ca3f287d",
    "196baf61",
	"da17f238",
	"58698cc9",
	"213720cb",
	"77711efa",
	"572385d9",
	"0a778b14",
	"02fac7d8",
	"121deefd",
	"54c169ce",
	"e11a870a",

]

AGNST_IDs = [
    "a1421a0b",
    "934694df",
    "0c4f38e9",
    "1621afd6",
    "8fc9c2c0",
    "9b6e33bf",
    "1a419581",
    "2fa1a144",
    "b31ab412",
    "5bc0be39",
    "7e719ef5",
    "c65a1b05",
    "31f9d0bc",
    "b6f073a0",
    "ddbad259",

    "12da192c",
    "cec1d402",
    "a42797ca",
    "04e203f4",
    "9eed4b27",
    "441ca0ca",
    "3360a5df",
    "7984c945",
    "63bd7c52",
    "3f2fdc2b",
    "09a18574",
    "c5c1c9b3",
    "dba9e203",
    "83bc4849",
    "93d3359a"
]
    
# --- Data shapes ---
# scripted_actions, net_actions: list of N trajectories, each (T_i, 44) array
# activations already in [-1, 1]

ACT_COL_PATTERN = r"^act_\d{2}_"

def plot_policy_scatter(
    agg_df: pd.DataFrame, x_metric="NRMSE_Active", y_metric="Pearson_Active"
):
    """Plots Pearson vs NRMSE for aggregated configurations.

    - Face color (Inner) -> Architecture (JEPA, CLTT)
    - Edge color (Outer) -> Pretraining Type (Canalized, Agnostic, Untrained)
    - Marker shape -> Ablation Mode (full, NoVel, etc.)
    """
    # Flatten MultiIndex columns if present (from .agg(['mean', 'std']))
    df = agg_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Extract mean values for plotting
        plot_df = pd.DataFrame({
            "Architecture": df.index.get_level_values("Architecture"),
            "Pretraining": df.index.get_level_values("Pretraining"),
            "Ablation_mode": df.index.get_level_values("Ablation_mode"),
            "x": df[(x_metric, "mean")].values,
            "y": df[(y_metric, "mean")].values,
        })
    else:
        plot_df = df.rename(columns={x_metric: "x", y_metric: "y"})

    # 1. Define Color & Shape Mappings
    architectures = plot_df["Architecture"].unique()
    pretrainings = plot_df["Pretraining"].unique()
    ablations = plot_df["Ablation_mode"].unique()

    # Inner Color (Fill) -> Architecture
    face_colors = ["#386cb0", "#f0027f", "#bf5b17"]  # Distinct fill colors
    arch_face_map = {
        arch: face_colors[i % len(face_colors)]
        for i, arch in enumerate(architectures)
    }

    # Outer Color (Border) -> Pretraining Type
    edge_colors = ["#000000", "#008837", "#7b3294"]  # High contrast borders
    pretrain_edge_map = {
        pre: edge_colors[i % len(edge_colors)]
        for i, pre in enumerate(pretrainings)
    }

    # Marker Shape -> Ablation Mode
    markers = ["o", "s", "^", "D", "v", "P", "*"]
    ablation_marker_map = {
        abl: markers[i % len(markers)] for i, abl in enumerate(ablations)
    }

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(10, 7), dpi=120)
    ax.grid(True, linestyle="--", alpha=0.5)

    # 3. Plot Data Points
    for _, row in plot_df.iterrows():
        ax.scatter(
            row["x"],
            row["y"],
            c=arch_face_map[row["Architecture"]],  # Inner color
            edgecolors=pretrain_edge_map[row["Pretraining"]],  # Outer color
            marker=ablation_marker_map[row["Ablation_mode"]],  # Shape
            s=160,  # Size
            linewidths=2.8,  # Thick border to make edge color pop
            alpha=0.85,
        )

    # 4. Axes & Labels
    ax.set_xlabel(f"{x_metric} (Lower is Better ←)", fontsize=12, fontweight="bold")
    ax.set_ylabel(
        f"{y_metric} (Higher is Better →)", fontsize=12, fontweight="bold"
    )
    ax.set_title(
        f"Policy Trade-off Analysis: {y_metric} vs {x_metric}",
        fontsize=14,
        pad=15,
    )

    # Highlight Ideal Region (Top-Left)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.annotate(
        "★ Ideal Zone\n(Low Error, High Correlation)",
        xy=(xlim[0] + 0.05 * (xlim[1] - xlim[0]), ylim[1] - 0.05 * (ylim[1] - ylim[0])),
        fontsize=10,
        fontweight="bold",
        color="darkgreen",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="green", alpha=0.1, edgecolor="darkgreen"),
    )

    # 5. Build Custom Legend
    legend_elements = []

    # Section 1: Inner Color (Architecture)
    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="--- ARCHITECTURE (Fill) ---",
            markersize=0,
        )
    )
    for arch, col in arch_face_map.items():
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=col,
                markeredgecolor="gray",
                markersize=10,
                label=arch,
            )
        )

    # Section 2: Outer Color (Pretraining)
    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="--- PRETRAINING (Border) ---",
            markersize=0,
        )
    )
    for pre, col in pretrain_edge_map.items():
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="white",
                markeredgecolor=col,
                markeredgewidth=2.5,
                markersize=10,
                label=pre,
            )
        )

    # Section 3: Marker Shape (Ablation)
    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="--- ABLATION (Shape) ---",
            markersize=0,
        )
    )
    for abl, m in ablation_marker_map.items():
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker=m,
                color="w",
                markerfacecolor="gray",
                markeredgecolor="black",
                markersize=9,
                label=abl,
            )
        )

    ax.legend(
        handles=legend_elements,
        bbox_to_anchor=(1.04, 1),
        loc="upper left",
        frameon=True,
        facecolor="#f9f9f9",
    )
    plt.tight_layout()
    plt.show()

def get_actuator_columns(df):
    return df.filter(regex=ACT_COL_PATTERN).columns.tolist()


def build_trajectory_list(df, act_cols, group_cols, sort_col="Step"):
    """
    Groups df by group_cols (e.g. ["Seed"]), sorts each group by sort_col,
    and returns a dict: group_key -> (T, n_joints) numpy array.
    """
    trajectories = {}
    for key, group in df.groupby(group_cols):
        ordered = group.sort_values(sort_col)
        trajectories[key] = ordered[act_cols].to_numpy()
    return trajectories


def classify_active_joints(scripted_trajs, act_cols, std_threshold=0.02):
    """
    scripted_trajs: dict seed -> (T, n_joints) array, pooled across seeds.
    Returns a boolean array of shape (n_joints,).
    """
    pooled = np.concatenate(list(scripted_trajs.values()), axis=0)
    joint_std = pooled.std(axis=0)
    return joint_std > std_threshold

def pick_active_joints(scripted_trajs, act_cols, *args, **kwargs):
    mask = np.zeros(list(scripted_trajs.values())[0].shape[-1])

    chosen_acts = ["head", "eye", "shoulder", "elbow"]

    for idx, act_name in enumerate(act_cols):
        for c_act in chosen_acts:
            if c_act in act_name:
                mask[idx] = 1
                break
    return np.ma.make_mask(mask)


# --- Metric Functions from previous step ---
def compute_nrmse(y_true, y_pred, eps=1e-8):
    mse = np.mean((y_true - y_pred) ** 2, axis=(0, 1))
    dynamic_range = np.ptp(y_true, axis=(0, 1))
    dynamic_range = np.where(dynamic_range < eps, 1.0, dynamic_range)
    return np.sqrt(mse) / dynamic_range

# 2. Updated NRMSE Function using the Global Operational Scale
def compute_nrmse_operational(
        y_true: np.ndarray, y_pred: np.ndarray, op_scale: np.ndarray
    ) -> np.ndarray:
    """Computes NRMSE normalized by the global operational scale of each joint.

    Parameters:
        y_true: Ground truth array (Seeds, Time, Joints)
        y_pred: Predicted array (Seeds, Time, Joints)
        op_scale: 1D array of shape (44,) containing the max operational scale
          per joint
    """
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=(0, 1)))
    return rmse / op_scale

def compute_pearson_r(y_true, y_pred, eps=1e-8):
    num_joints = y_true.shape[-1]
    r_per_joint = np.zeros(num_joints)
    y_true_flat = y_true.reshape(-1, num_joints)
    y_pred_flat = y_pred.reshape(-1, num_joints)
    
    for j in range(num_joints):
        t, p = y_true_flat[:, j], y_pred_flat[:, j]
        t_std, p_std = np.std(t), np.std(p)
        if t_std < eps or p_std < eps:
            r_per_joint[j] = 1.0 if np.allclose(t, p, atol=eps) else 0.0
        else:
            cov = np.mean((t - np.mean(t)) * (p - np.mean(p)))
            r_per_joint[j] = cov / (t_std * p_std)
    return r_per_joint

def compute_lagged_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_lag: int = 5,
    active_indices: list[int] | None = None,
    eps: float = 1e-8,
) -> tuple[float, int, dict[int, float]]:
    """Computes Pearson correlation across temporal lags k in [-max_lag,

    +max_lag].

    Sign Convention:
      - k > 0 (Positive Lag): y_pred is LAGGING behind y_true by k steps
      (y_pred[t+k] matches y_true[t])
      - k < 0 (Negative Lag): y_pred is LEADING ahead of y_true by |k| steps
      (y_pred[t-|k|] matches y_true[t])
      - k = 0: Zero-lag alignment
    """
    num_seeds, num_steps, num_joints = y_true.shape
    lag_profile = {}

    if active_indices is None:
        active_indices = list(range(num_joints))

    for k in range(-max_lag, max_lag + 1):
        if k > 0:
            # Positive k: y_pred is LAGGING (delayed)
            # Match y_true[0 : T-k] with y_pred[k : T]
            t_slice = y_true[:, :-k, active_indices]
            p_slice = y_pred[:, k:, active_indices]
        elif k < 0:
            # Negative k: y_pred is LEADING (anticipating)
            # Match y_true[|k| : T] with y_pred[0 : T-|k|]
            shift = abs(k)
            t_slice = y_true[:, shift:, active_indices]
            p_slice = y_pred[:, :-shift, active_indices]
        else:
            t_slice = y_true[:, :, active_indices]
            p_slice = y_pred[:, :, active_indices]

        t_flat = t_slice.reshape(-1)
        p_flat = p_slice.reshape(-1)

        t_std, p_std = np.std(t_flat), np.std(p_flat)
        if t_std < eps or p_std < eps:
            r = 0.0
        else:
            cov = np.mean((t_flat - np.mean(t_flat)) * (p_flat - np.mean(p_flat)))
            r = float(cov / (t_std * p_std))

        lag_profile[k] = r

    best_lag = max(lag_profile, key=lag_profile.get)
    best_r = lag_profile[best_lag]

    return best_r, best_lag, lag_profile

def compute_jitter_error(y_true, y_pred):
    diff_true = np.diff(y_true, axis=1)
    diff_pred = np.diff(y_pred, axis=1)
    return np.mean(np.abs(diff_true - diff_pred), axis=(0, 1))

def compute_lagged_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    global_op_scale: np.ndarray,
    max_lag: int = 25,
    active_indices: list[int] | None = None,
    eps: float = 1e-8,
) -> dict:
    """Computes per-joint Pearson r and NRMSE across temporal lags k in

    [-max_lag, +max_lag], then averages across active joints.

    Sign Convention:
      - k > 0 (Positive Lag): y_pred is LAGGING behind y_true by k steps
      - k < 0 (Negative Lag): y_pred is LEADING ahead of y_true by |k| steps
    """
    if active_indices is None:
        active_indices = list(range(y_true.shape[-1]))

    r_profile = {}
    nrmse_profile = {}

    for k in range(-max_lag, max_lag + 1):
        if k > 0:
            # Positive k: y_pred is LAGGING (delayed)
            t_slice = y_true[:, :-k, :]
            p_slice = y_pred[:, k:, :]
        elif k < 0:
            # Negative k: y_pred is LEADING (anticipating)
            shift = abs(k)
            t_slice = y_true[:, shift:, :]
            p_slice = y_pred[:, :-shift, :]
        else:
            t_slice = y_true
            p_slice = y_pred

        # 1. Compute Pearson PER JOINT across seeds & time (axis=(0,1))
        t_mean = np.mean(t_slice, axis=(0, 1), keepdims=True)
        p_mean = np.mean(p_slice, axis=(0, 1), keepdims=True)

        cov = np.mean(
            (t_slice - t_mean) * (p_slice - p_mean), axis=(0, 1)
        )  # Shape: (Joints,)
        t_std = np.std(t_slice, axis=(0, 1))
        p_std = np.std(p_slice, axis=(0, 1))

        r_per_joint = cov / (t_std * p_std + eps)

        # Average ONLY across active joints
        r_profile[k] = float(np.mean(r_per_joint[active_indices]))

        # 2. Compute Operational NRMSE PER JOINT, then average
        scale = global_op_scale[active_indices]
        rmse_per_joint = np.sqrt(
            np.mean(
                (t_slice[:, :, active_indices] - p_slice[:, :, active_indices])
                ** 2,
                axis=(0, 1),
            )
        )
        nrmse_per_joint = rmse_per_joint / (scale + eps)
        nrmse_profile[k] = float(np.mean(nrmse_per_joint))

    # Find lag shift k that maximizes per-joint average Pearson correlation
    best_lag = max(r_profile, key=r_profile.get)

    return {
        "Pearson_ZeroLag": r_profile[0],
        "Pearson_Max": r_profile[best_lag],
        "NRMSE_ZeroLag": nrmse_profile[0],
        "NRMSE_Shifted": nrmse_profile[best_lag],
        "Optimal_Lag_Steps": best_lag,
    }


def main():
    #pd.set_option('display.max_columns', None)
    # Prevent Pandas from wrapping broad tables onto multiple lines/pages
    pd.set_option('display.expand_frame_repr', False)

    # Tell Pandas your terminal width is arbitrarily wide (e.g., 1000 characters)
    pd.set_option('display.width', 1000)

    # Reduce floating-point precision to make numbers narrower (e.g., 0.180580 -> 0.181)
    pd.set_option('display.precision', 3)

    # Truncate long column header names if needed
    pd.set_option('display.max_colwidth', 15)

    # 1. Load Data
    all_df = pd.read_parquet(TRAJECTORY_DIR)
    act_cols = get_actuator_columns(all_df)

    # Select actuators subset
    #target_keywords = ["eye", "shoulder", "elbow", "head"]
    #selected_joints = [
    #    (idx, col)
    #    for idx, col in enumerate(act_cols)
    #    if any(kw in col.lower() for kw in target_keywords)
    #]

    #print(f"Selected {len(selected_joints)} matching joints: {[col for _, col in selected_joints]}")
    # Define actuator groups by their matching keywords
    group_definitions = {
        "Head": ["head"],
        "Eye": ["eye"],
        "Arm": ["shoulder", "elbow"],
    }

    # Map group names to their respective joint indices in act_cols
    group_indices = {}
    for group_name, keywords in group_definitions.items():
        indices = [
            idx
            for idx, col in enumerate(act_cols)
            if any(kw in col.lower() for kw in keywords)
        ]
        group_indices[group_name] = indices
        print(f"Group '{group_name}' mapped to {len(indices)} joints: {[act_cols[i] for i in indices]}")
    

    # 2. Filter out short runs safely



    step_count = all_df.groupby(["Run_ID", "Ablation_mode", "Seed"])["Step"].count()
    max_step_count = step_count.max()
    print(max_step_count)
    
    short_runs = step_count[step_count < max_step_count].index.tolist()
    if len(short_runs) > 0:
        print(f"Failed to collect enough data for: {short_runs}. Dropping from eval.")
        # Drop short runs by keeping only combinations with exactly 600 steps
        valid_runs = step_count[step_count == max_step_count].reset_index()
        all_df = pd.merge(all_df, valid_runs[["Run_ID", "Ablation_mode", "Seed"]], 
                          on=["Run_ID", "Ablation_mode", "Seed"], how="inner")
    else:
        seed_per_run_count = all_df.groupby(["Run_ID", "Ablation_mode"])["Seed"].count()/max_step_count
        max_seed = seed_per_run_count.max()
        print(f"Found a total of {max_seed} different seeds")

        missing_seed = seed_per_run_count[seed_per_run_count < max_seed].index.tolist()

        assert len(missing_seed) == 0, f"Failed to collect enough seed for {missing_seed}"

        print("All runs correctly collected")

    # 3. Build Metadata Dictionary (from your code)
    dataset_per_config = {}
    d_config_net = {"JEPA": JEPA_IDs, "CLTT": CLTT_IDs}
    d_config_data = {"Canalized": CNLZD_IDs, "Agnostic": AGNST_IDs, "Untrained": NONE_IDs} 

    run_info = defaultdict(lambda: {"architecture": "Unknown", "pretraining": "Unknown"})

    for arch_name, arch_ids in d_config_net.items():
        for traj_id in arch_ids:
            run_info[traj_id]["architecture"] = arch_name

    for ds_name, ds_ids in d_config_data.items():
        for traj_id in ds_ids:
            run_info[traj_id]["pretraining"] = ds_name

    # 4. Extract Ground Truth Tensor (Scripted Policy)
    scripted_df = all_df[all_df["Run_ID"] == "00000000"]
    # Sort strictly by Seed then Step to guarantee shape alignment
    scripted_df = scripted_df.sort_values(by=["Seed", "Step"])
    
    num_seeds = scripted_df["Seed"].nunique()
    num_steps = 600
    num_joints = len(act_cols)
    
    y_true_tensor = scripted_df[act_cols].to_numpy().reshape(num_seeds, num_steps, num_joints)

    # 1. Compute Global Operational Scale ONCE from the scripted policy tensor y_true_tensor (10, 600, 44)
    # Using 99th percentile prevents single noise spikes from distorting the scale
    global_op_scale = np.percentile(np.abs(y_true_tensor), 99, axis=(0, 1))
    #print({a: g for a, g in zip(act_cols, global_op_scale)})

    # Prevent division by zero if a joint is literally 100% frozen in the entire dataset
    eps = 1e-6
    global_op_scale = np.where(global_op_scale < eps, 1.0, global_op_scale)

    # 5. Evaluate all Networks against Ground Truth
    net_df = all_df[all_df["Run_ID"] != "00000000"]
    
    evaluation_records = []


    active_joint_indices =  pick_active_joints(build_trajectory_list(scripted_df, act_cols, ["Seed"]), act_cols)
    #active_joint_indices =  classify_active_joints(build_trajectory_list(scripted_df, act_cols, ["Seed"]), act_cols)

    #print(np.array(act_cols)[np.logical_not(active_joint_indices)])
    selected_joint_records = []

    # Group by both Run_ID and Ablation_mode to evaluate every ablation independently
    for (run_id, ablation), group in net_df.groupby(["Run_ID", "Ablation_mode"]):
        
        # Sort to match the scripted tensor order
        group = group.sort_values(by=["Seed", "Step"])
        
        # Guard clause: ensure seed count matches scripted policy seed count
        if group["Seed"].nunique() != num_seeds:
            print(f"Skipping {run_id} ({ablation}): Seed count mismatch.")
            continue
            
        y_pred_tensor = group[act_cols].to_numpy().reshape(num_seeds, num_steps, num_joints)

        # Compute Metrics
        nrmse_vals = compute_nrmse_operational(y_true_tensor, y_pred_tensor, global_op_scale)
        pearson_vals = compute_pearson_r(y_true_tensor, y_pred_tensor)
        jitter_vals = compute_jitter_error(y_true_tensor, y_pred_tensor)
        
        # Aggregate across Active Joints
        nrmse_active = np.mean(nrmse_vals[active_joint_indices])
        pearson_active = np.mean(pearson_vals[active_joint_indices])
        jitter_active = np.mean(jitter_vals[active_joint_indices])
        
        # Aggregate across All Joints (for reference)
        nrmse_all = np.mean(nrmse_vals)
        pearson_all = np.mean(pearson_vals)

        record = {
            "Run_ID": run_id,
            "Architecture": run_info[run_id]["architecture"],
            "Pretraining": run_info[run_id]["pretraining"],
            "Ablation_mode": ablation,
        }

        #for idx, joint_name in selected_joints:
        #    record[f"{joint_name}_NRMSE"] = nrmse_vals[idx]
        #    record[f"{joint_name}_Pearson"] = pearson_vals[idx]

        for group_name, indices in group_indices.items():
            if len(indices) > 0:
                record[f"{group_name}_NRMSE"] = float(np.mean(nrmse_vals[indices]))
                record[f"{group_name}_Pearson"] = float(
                    np.mean(pearson_vals[indices])
                )
                record[f"{group_name}_Jitter"] = float(
                    np.mean(jitter_vals[indices])
                )

        #record.update({
        #    "NRMSE_Active": nrmse_active,
        #    "Pearson_Active_ZeroLag": pearson_active,
        #    "Jitter_Active": jitter_active,
        #    "NRMSE_All": nrmse_all,
        #    "Pearson_All": pearson_all
        #})
        #max_r, optimal_lag, _ = compute_lagged_pearson(
        #    y_true_tensor,
        #    y_pred_tensor,
        #    max_lag=25,
        #    active_indices=active_joint_indices,
        #)
        #record.update({
        #    "Pearson_Active_Max": max_r,
        #    "P_Optimal_Lag": optimal_lag
        #})

        record.update(compute_lagged_metrics(
            y_true_tensor,
            y_pred_tensor,
            global_op_scale,
            max_lag=10,
            active_indices=active_joint_indices
        ))


        # Store results
        evaluation_records.append(record)

# 6. Final Evaluation DataFrame & Aggregation
    results_df = pd.DataFrame(evaluation_records)

    # Drop the individual Run_ID and aggregate over the configuration parameters
    #avg_cols = [
    #    col for col in results_df.columns
    #    if str(col).startswith("NRMSE") or str(col).startswith("Pearson") or str(col).startswith("Jitter")
    #]
    #act_cols = [
    #    col for col in results_df.columns
    #    if str(col).endswith("_NRMSE") or str(col).endswith("_Pearson")
    #]

    group_metric_cols = [
        col
        for col in results_df.columns
        if any(col.startswith(g) for g in group_definitions.keys())
    ]

    agg_results_df = results_df.drop(columns=["Run_ID"]+group_metric_cols).groupby(
        ["Architecture", "Pretraining", "Ablation_mode"]
    ).agg(["mean", "std"])

    # Sort the MultiIndex DataFrame by the mean of NRMSE_Active (lower is better)
    #agg_results_df = agg_results_df.sort_values(by=("NRMSE_Active", "mean"), ascending=True)

    print("\n--- Aggregated Evaluation Leaderboard ---")
    print(agg_results_df)

    print("*"*10)

    #act_results_df = results_df.drop(columns=["Run_ID"]+avg_cols).groupby(
    #    ["Architecture", "Pretraining", "Ablation_mode"]
    #).agg(["mean", "std"])
#
#
    #print("\n--- Per Joint Evaluation ---")
    #print(act_results_df)

    group_results_df = (
    results_df[
            ["Architecture", "Pretraining", "Ablation_mode"] + group_metric_cols
        ]
        .groupby(["Architecture", "Pretraining", "Ablation_mode"])
        .agg(["mean", "std"])
    )

    print("\n--- Grouped Actuator Evaluation ---")
    print(group_results_df)

    plot_policy_scatter(agg_results_df, x_metric="NRMSE_Shifted", y_metric="Pearson_Max")

    return agg_results_df
    
if __name__ == "__main__":
    main()