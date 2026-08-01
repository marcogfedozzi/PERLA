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

def classify_joints(scripted_df, act_cols, std_threshold=0.02):
    """
    Determine which of the 44 joints are 'active' vs 'inactive'
    based on variance of the scripted (reference) signal.
    Pooling across all trajectories gives a stable estimate.
    """
    joint_std = scripted_df[act_cols].std()                      # (44,)
    active_mask = joint_std > std_threshold                        # bool (44,)
    return active_mask, joint_std

def compute_run_metrics(scripted_arr, net_arr, active_mask):
    """scripted_arr, net_arr: (T, 44) numpy arrays, same episode, time-aligned."""
    residual = net_arr - scripted_arr
    abs_err = np.abs(residual)

    active = active_mask.to_numpy()

    def r2_per_joint(scripted, net):
        ss_res = np.sum((net - scripted) ** 2, axis=0)
        ss_tot = np.sum((scripted - scripted.mean(axis=0)) ** 2, axis=0)
        r2 = np.full(scripted.shape[1], np.nan)
        valid = active & (ss_tot > 1e-8)
        r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
        return r2

    rmse_per_joint = np.sqrt((residual ** 2).mean(axis=0))
    mae_per_joint = abs_err.mean(axis=0)
    r2 = r2_per_joint(scripted_arr, net_arr)

    return {
        "active_rmse":   rmse_per_joint[active].mean(),
        "active_mae":    mae_per_joint[active].mean(),
        "active_r2":     np.nanmean(r2[active]),
        "active_p90":    np.percentile(abs_err[:, active], 90),
        "inactive_rmse": rmse_per_joint[~active].mean(),
        "inactive_mae":  mae_per_joint[~active].mean(),
    }

def build_metrics_df(net_df, scripted_df, act_cols, active_mask, run_info):
    """
    net_df: full dataframe of all net-policy runs (all run_ids, ablations, seeds)
    scripted_df: dataframe of scripted reference runs, keyed by seed
    run_info: dict run_id -> {"architecture": ..., "pretraining": ...}
    """
    rows = []

    grouped = net_df.groupby(["Run_ID", "Ablation_mode", "Seed"])
    for (run_id, ablation, seed), group in grouped:
        net_arr = group.sort_values("Step")[act_cols].to_numpy()

        scripted_group = scripted_df[scripted_df["Seed"] == seed].sort_values("Step")
        scripted_arr = scripted_group[act_cols].to_numpy()

        if len(scripted_arr) != len(net_arr):
            # mismatched episode length — skip or truncate, your call
            continue

        m = compute_run_metrics(scripted_arr, net_arr, active_mask)
        m.update({
            "Run_ID": run_id,
            "Ablation_mode": ablation,
            "Seed": seed,
            "architecture": run_info[run_id]["architecture"],
            "pretraining": run_info[run_id]["pretraining"],
        })
        rows.append(m)

    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df.set_index(["Run_ID", "Ablation_mode", "Seed"]).sort_index()
    return metrics_df

def compare_configs(results_a, results_b, metric="active_rmse_mean", per_traj_values_a=None, per_traj_values_b=None):
    """
    Paired significance test across trajectories between two configs
    (e.g. baseline vs. ablation), using per-trajectory active-joint RMSE.
    per_traj_values_a/b: array of shape (N_traj,), one scalar per trajectory
    """
    stat, p_value = stats.wilcoxon(per_traj_values_a, per_traj_values_b)
    return {"statistic": stat, "p_value": p_value}

def build_trajectory_list(df: pd.DataFrame, ablation_mode: str):
    """Returns a list of (T, 44) arrays, one per seed, for a given ablation mode."""
    sub = df[df["Ablation_mode"] == ablation_mode]
    act_cols = sub.filter(regex=r"^act_\d{2}_").columns.tolist()

    trajectories = []
    for seed, group in sub.groupby("Seed"):
        group = group.sort_values("Step")
        trajectories.append(group[act_cols].to_numpy())
    return trajectories

def main():

    df_all = pd.read_parquet(TRAJECTORY_DIR) # form a single dataset given a collection of trajectory files

    df_scripted = df_all[df_all["Run_ID"] == "00000000"]
    df_net = df_all[(df_all["Run_ID"] != "00000000")]

    step_count = df_all.groupby(["Run_ID", "Ablation_mode", "Seed"])["Step"].count()
    short_runs = step_count[step_count < 600].index.tolist()

    if len(short_runs) > 0:
        print(f"Failed to collect enough data for: {short_runs}")
    else:
        print("All runs correctly collected")
    
    act_cols = df_all.filter(regex=r"^act_\d{2}_").columns.tolist()

    active_mask, joint_std = classify_joints(df_scripted, act_cols, 0.1)

    # print(np.sum(active_mask.to_numpy())); return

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

    run_info = defaultdict(lambda: {})

    for arch_name, arch_ids in d_config_net.items():
            for traj_id in arch_ids:
                run_info[traj_id]["architecture"] = arch_name

    for ds_name, ds_ids in d_config_data.items():
            for traj_id in ds_ids:
                run_info[traj_id]["pretraining"] = ds_name

    metrics_df = build_metrics_df(df_net, df_scripted, act_cols, active_mask, run_info)

    #print(metrics_df)

    def pprint(msg):
        print(f"\n--- {msg} ---\n")

    pprint("(Run_ID x Ablation_type) mean and std")
    print(metrics_df.groupby(level=["Run_ID", "Ablation_type"]).agg(["mean", "std"]))

    pprint("(Ablation_type) mean and std")
    print(metrics_df.groupby(level="Ablation_type")["active_rmse"].agg(["mean", "std"]))

    pprint("Ranked performance by (active) RMSE")
    print(metrics_df.groupby(level="Run_ID")["active_rmse"].mean().sort_values())

    

if __name__ == "__main__":
    main()