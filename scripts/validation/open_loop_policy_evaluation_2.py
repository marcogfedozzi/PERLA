import numpy as np
from scipy import stats
import pandas as pd
from collections import defaultdict

TRAJECTORY_DIR = "trajectories/"

JEPA_IDs = [
    "f0a6c082",
    "4418eb98",
    "c5cd4d51",
    "00bdef71",
    "20e56300",
    "dd2e54a5",
    "e73e4d11",
    "893cd333",
    "07f32093",
    "a2060011",
    "de437c65",
    "6c86f158",
    "c9ef35b6",
    "8746d5c2",
    "d12076af",

    "3999bf43",
    "99990126",
    "c7b26ea0",
    "ae23ea6b",
    "3edd106d",
    "7700fb9a",
    "44cff2b5",
    "c911c22e",
    "0fc48d30",
    "ab9c553b",
    "9861f342",
    "f46cdf66",
    "d8320378",
    "ce91d1df",
    "23e9146e",

    "80414154",
    "a5e380b4",
    "80852dc2",
    "8b3a63ec",
    "fb742c3b",
]

CLTT_IDs = [
    "ff4ce196",
    "9d732bb8",
    "551b489f",
    "b3b4fa31",
    "74dd3cd4",
    "fd44f76d",
    "6203fb26",
    "52b6d99a",
    "7dd4ccbc",
    "4668e4a7",
    "1f0955f6",
    "fc97ae13",
    "39e794d8",
    "fab59b3d",
    "79ec6fdc",

    "b294a0e2",
    "bde211a7",
    "df80a5b2",
    "8832be1b",
    "0eff1a75",
    "6b80a369",
    "05a46f79",
    "26cd6038",
    "f368c262",
    "08494e63",
    "52657fd2",
    "9993bd37",
    "07627f69",
    "08b0950f",
    "f42baf26",

    "fe0cd5c2",
    "5488a150",
    "90630adc",
    "b188e09e",
    "14638ec9",
]

NONE_IDs = [
    "fe0cd5c2",
    "5488a150",
    "90630adc",
    "b188e09e",
    "14638ec9",

    "80414154",
    "a5e380b4",
    "80852dc2",
    "8b3a63ec",
    "fb742c3b",
]

CNLZD_IDs = [
    "f0a6c082",
    "4418eb98",
    "c5cd4d51",
    "00bdef71",
    "20e56300",
    "dd2e54a5",
    "e73e4d11",
    "893cd333",
    "07f32093",
    "a2060011",
    "de437c65",
    "6c86f158",
    "c9ef35b6",
    "8746d5c2",
    "d12076af",

    "ff4ce196",
    "9d732bb8",
    "551b489f",
    "b3b4fa31",
    "74dd3cd4",
    "fd44f76d",
    "6203fb26",
    "52b6d99a",
    "7dd4ccbc",
    "4668e4a7",
    "1f0955f6",
    "fc97ae13",
    "39e794d8",
    "fab59b3d",
    "79ec6fdc",
]

AGNST_IDs = [
    "3999bf43",
    "99990126",
    "c7b26ea0",
    "ae23ea6b",
    "3edd106d",
    "7700fb9a",
    "44cff2b5",
    "c911c22e",
    "0fc48d30",
    "ab9c553b",
    "9861f342",
    "f46cdf66",
    "d8320378",
    "ce91d1df",
    "23e9146e",

    "b294a0e2",
    "bde211a7",
    "df80a5b2",
    "8832be1b",
    "0eff1a75",
    "6b80a369",
    "05a46f79",
    "26cd6038",
    "f368c262",
    "08494e63",
    "52657fd2",
    "9993bd37",
    "07627f69",
    "08b0950f",
    "f42baf26",
]
# --- Data shapes ---
# scripted_actions, net_actions: list of N trajectories, each (T_i, 44) array
# activations already in [-1, 1]

ACT_COL_PATTERN = r"^act_\d{2}_"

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

def compute_jitter_error(y_true, y_pred):
    diff_true = np.diff(y_true, axis=1)
    diff_pred = np.diff(y_pred, axis=1)
    return np.mean(np.abs(diff_true - diff_pred), axis=(0, 1))


def main():
    #pd.set_option('display.max_columns', None)

    # 1. Load Data
    all_df = pd.read_parquet(TRAJECTORY_DIR)
    act_cols = get_actuator_columns(all_df)
    

    # 2. Filter out short runs safely
    step_count = all_df.groupby(["Run_ID", "Ablation_mode", "Seed"])["Step"].count()
    short_runs = step_count[step_count < 600].index.tolist()
    
    if len(short_runs) > 0:
        print(f"Failed to collect enough data for: {short_runs}. Dropping from eval.")
        # Drop short runs by keeping only combinations with exactly 600 steps
        valid_runs = step_count[step_count == 600].reset_index()
        all_df = pd.merge(all_df, valid_runs[["Run_ID", "Ablation_mode", "Seed"]], 
                          on=["Run_ID", "Ablation_mode", "Seed"], how="inner")
    else:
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
    print({a: g for a, g in zip(act_cols, global_op_scale)})

    # Prevent division by zero if a joint is literally 100% frozen in the entire dataset
    eps = 1e-6
    global_op_scale = np.where(global_op_scale < eps, 1.0, global_op_scale)

    # 5. Evaluate all Networks against Ground Truth
    net_df = all_df[all_df["Run_ID"] != "00000000"]
    
    evaluation_records = []


    active_joint_indices =  pick_active_joints(build_trajectory_list(scripted_df, act_cols, ["Seed"]), act_cols)
    #active_joint_indices =  classify_active_joints(build_trajectory_list(scripted_df, act_cols, ["Seed"]), act_cols)

    print(np.array(act_cols)[np.logical_not(active_joint_indices)])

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

        # Store results
        evaluation_records.append({
            "Run_ID": run_id,
            "Architecture": run_info[run_id]["architecture"],
            "Pretraining": run_info[run_id]["pretraining"],
            "Ablation_mode": ablation,
            "NRMSE_Active": nrmse_active,
            "Pearson_Active": pearson_active,
            "Jitter_Active": jitter_active,
            "NRMSE_All": nrmse_all,
            "Pearson_All": pearson_all
        })
# 6. Final Evaluation DataFrame & Aggregation
    results_df = pd.DataFrame(evaluation_records)

    # Drop the individual Run_ID and aggregate over the configuration parameters
    agg_results_df = results_df.drop(columns=["Run_ID"]).groupby(
        ["Architecture", "Pretraining", "Ablation_mode"]
    ).agg(["mean", "std"])

    # Sort the MultiIndex DataFrame by the mean of NRMSE_Active (lower is better)
    #agg_results_df = agg_results_df.sort_values(by=("NRMSE_Active", "mean"), ascending=True)

    print("\n--- Aggregated Evaluation Leaderboard ---")
    print(agg_results_df)

    return agg_results_df
    
if __name__ == "__main__":
    main()