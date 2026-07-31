import numpy as np
from scipy import stats
import pandas as pd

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

def classify_joints(scripted_trajectories, std_threshold=0.02):
    """
    Determine which of the 44 joints are 'active' vs 'inactive'
    based on variance of the scripted (reference) signal.
    Pooling across all trajectories gives a stable estimate.
    """
    all_scripted = np.concatenate(scripted_trajectories, axis=0)   # (sum_T, 44)
    joint_std = np.std(all_scripted, axis=0)                       # (44,)
    active_mask = joint_std > std_threshold                        # bool (44,)
    return active_mask, joint_std


def per_trajectory_errors(scripted, net):
    """
    scripted, net: (T, 44) arrays, time-aligned (teacher-forced).
    Returns per-joint error arrays for this trajectory.
    """
    residual = net - scripted                      # (T, 44)
    abs_err = np.abs(residual)
    mae_per_joint  = abs_err.mean(axis=0)           # (44,)
    rmse_per_joint = np.sqrt((residual**2).mean(axis=0))  # (44,)
    return mae_per_joint, rmse_per_joint, residual


def r2_per_joint(scripted, net, active_mask, eps=1e-8):
    """
    Compute R^2 only for active joints; inactive joints -> NaN
    (denominator ~0 makes R^2 ill-defined there).
    """
    ss_res = np.sum((net - scripted) ** 2, axis=0)                  # (44,)
    ss_tot = np.sum((scripted - scripted.mean(axis=0)) ** 2, axis=0)
    r2 = np.full(44, np.nan)
    valid = active_mask & (ss_tot > eps)
    r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
    return r2


def evaluate_model(scripted_trajectories, net_trajectories, std_threshold=0.02):
    """
    Top-level evaluation for one trained model (one hyperparameter config).
    """
    active_mask, joint_std = classify_joints(scripted_trajectories, std_threshold)
    weights = joint_std / joint_std.sum()   # variance-weighting for scalar aggregate

    all_mae, all_rmse, all_r2, all_abserr_active = [], [], [], []

    for scripted, net in zip(scripted_trajectories, net_trajectories):
        mae, rmse, residual = per_trajectory_errors(scripted, net)
        r2 = r2_per_joint(scripted, net, active_mask)

        all_mae.append(mae)
        all_rmse.append(rmse)
        all_r2.append(r2)
        all_abserr_active.append(np.abs(residual)[:, active_mask].ravel())

    all_mae  = np.stack(all_mae)   # (N_traj, 44)
    all_rmse = np.stack(all_rmse)  # (N_traj, 44)
    all_r2   = np.stack(all_r2)    # (N_traj, 44)

    results = {
        # --- primary ranking metric: variance-weighted RMSE, all joints ---
        "weighted_rmse_scalar": np.average(all_rmse.mean(axis=0), weights=weights),

        # --- detailed breakdown, active joints only (the joints that matter) ---
        "active_mae_mean":   all_mae[:, active_mask].mean(),
        "active_rmse_mean":  all_rmse[:, active_mask].mean(),
        "active_r2_mean":    np.nanmean(all_r2[:, active_mask]),
        "active_p90_abserr": np.percentile(np.concatenate(all_abserr_active), 90),

        # --- leakage / sanity check on inactive joints ---
        "inactive_mae_mean":  all_mae[:, ~active_mask].mean(),
        "inactive_rmse_mean": all_rmse[:, ~active_mask].mean(),

        # keep per-joint arrays for plotting / debugging
        "per_joint_rmse": all_rmse,
        "per_joint_r2": all_r2,
        "active_mask": active_mask,
    }
    return results


def compare_configs(results_a, results_b, metric="active_rmse_mean", per_traj_values_a=None, per_traj_values_b=None):
    """
    Paired significance test across trajectories between two configs
    (e.g. baseline vs. ablation), using per-trajectory active-joint RMSE.
    per_traj_values_a/b: array of shape (N_traj,), one scalar per trajectory
    """
    stat, p_value = stats.wilcoxon(per_traj_values_a, per_traj_values_b)
    return {"statistic": stat, "p_value": p_value}

def main():

    df_all = pd.read_parquet(TRAJECTORY_DIR) # form a single dataset given a collection of trajectory files

    df_scripted = df_all[df_all["Run_ID"] == "00000000"]
    df_net = df_all[df_all["Run_ID"] != "00000000"]

    # TODO: split trajectories per Backbone Type and Pretraining Behavior 
    dataset_per_config = {}

    d_config_net = {
        "JEPA": JEPA_IDs,
        "CLTT": CLTT_IDs,
        }
    d_config_data = {
        "Canalized": CNLZD_IDs,
        "Agnostic": AGNST_IDs,
        "Untrained": NONE_IDs
    } 

    for arch_name, arch_ids in d_config_net.items():
        for ds_name, ds_ids in d_config_net.items():
            dataset_per_config["_".join((arch_name, ds_name))] = df_net[(df_net["Run_ID"] in arch_ids) & (df_net["Run_ID"] in ds_ids)]



    configs = {}  # name -> results dict
    for name, (scripted_trajs, net_trajs) in dataset_per_config.items():
        configs[name] = evaluate_model(scripted_trajs, net_trajs)

    # Rank by the single scalar
    ranked = sorted(configs.items(), key=lambda kv: kv[1]["weighted_rmse_scalar"])

    # For any pair you want to test for significance (e.g. full model vs. ablation),
    # recompute per-trajectory active_rmse_mean as a vector and feed to compare_configs.