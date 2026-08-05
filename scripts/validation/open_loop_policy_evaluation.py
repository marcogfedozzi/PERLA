import numpy as np
from scipy import stats
import pandas as pd
from collections import defaultdict

TRAJECTORY_DIR = "trajectories/"

OLD_JEPA_IDs = [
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

OLD_CLTT_IDs = [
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

OLD_NONE_IDs = [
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

OLD_CNLZD_IDs = [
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

OLD_AGNST_IDs = [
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
                       

def compute_ss_tot(scripted_trajs):
    """
    SS_tot per joint, pooled across ALL scripted episodes (ablation-independent
    reference statistic). Returns array shape (n_joints,).
    """
    pooled = np.concatenate(list(scripted_trajs.values()), axis=0)
    return np.sum((pooled - pooled.mean(axis=0)) ** 2, axis=0)


def evaluate_config(scripted_trajs, net_trajs, ss_tot, active_mask, eps=1e-8):
    """
    scripted_trajs, net_trajs: dicts keyed by seed, matched (same seeds in both).
    ss_tot: array (n_joints,), precomputed globally from all scripted data.
    active_mask: bool array (n_joints,).

    Returns a dict with per-joint arrays AND pooled scalar summaries.
    """
    common_seeds = sorted(set(scripted_trajs) & set(net_trajs))
    if not common_seeds:
        raise ValueError("No overlapping seeds between scripted and net trajectories.")

    scripted_pooled = np.concatenate([scripted_trajs[s] for s in common_seeds], axis=0)
    net_pooled = np.concatenate([net_trajs[s] for s in common_seeds], axis=0)
    residual = net_pooled - scripted_pooled

    ss_res_per_joint = np.sum(residual ** 2, axis=0)

    r2_per_joint = np.full(ss_tot.shape, np.nan)
    valid = active_mask & (ss_tot > eps)
    r2_per_joint[valid] = 1 - ss_res_per_joint[valid] / ss_tot[valid]

    # pooled / variance-weighted R2, active joints only
    r2_pooled = 1 - ss_res_per_joint[valid].sum() / ss_tot[valid].sum()

    mae_per_joint = np.abs(residual).mean(axis=0)
    rmse_per_joint = np.sqrt((residual ** 2).mean(axis=0))

    return {
        "r2_per_joint": r2_per_joint,
        "mae_per_joint": mae_per_joint,
        "rmse_per_joint": rmse_per_joint,
        "r2_pooled_active": r2_pooled,
        "mae_pooled_active": mae_per_joint[active_mask].mean(),
        "rmse_pooled_active": rmse_per_joint[active_mask].mean(),
        "n_seeds": len(common_seeds),
    }


def per_seed_diagnostics(scripted_trajs, net_trajs, active_mask, act_cols):
    """
    Diagnostic only (not a headline metric): MAE/RMSE per seed, active joints only,
    to identify individual episodes with outsized error. No R2 here on purpose —
    a single episode's SS_tot is too unstable a denominator to trust.
    """
    common_seeds = sorted(set(scripted_trajs) & set(net_trajs))

    
    def r2_per_joint(scripted, net, active_mask, eps = 1e-8):
        ss_res = np.sum((net - scripted) ** 2, axis=0)
        ss_tot = np.sum((scripted - scripted.mean(axis=0)) ** 2, axis=0)
        r2 = np.full(scripted.shape[1], np.nan)
        valid = active_mask & (ss_tot > eps)
        r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
        return r2

    rows = []
    for seed in common_seeds:
        residual = net_trajs[seed] - scripted_trajs[seed]
        r2 = r2_per_joint(scripted_trajs[seed], net_trajs[seed], active_mask)
        rows.append({
            "seed": seed,
            "mae_active": np.abs(residual)[:, active_mask].mean(),
            "rmse_active": np.sqrt((residual ** 2).mean(axis=0))[active_mask].mean(),
            "mean_r2_active_per_joint": np.nanmean(r2),
            "min_r2_active_per_joint": np.nanmin(r2),
            "max_r2_active_per_joint": np.nanmax(r2),
            "argmin_r2_active": act_cols[np.nanargmin(r2)],
            "argmax_r2_active": act_cols[np.nanargmax(r2)]
        })
    return pd.DataFrame(rows).sort_values("rmse_active", ascending=False)

#####
def run_full_evaluation(net_df, scripted_df, run_info):
    """
    net_df: all net-policy rows (all run_ids, ablation modes, seeds).
    scripted_df: all scripted reference rows.
    run_info: dict run_id -> {"architecture": ..., "pretraining": ...}
    """
    act_cols = get_actuator_columns(net_df)

    # global reference stats, computed once from all scripted data
    all_scripted_trajs = build_trajectory_list(scripted_df, act_cols, group_cols=["Seed"])
    #active_mask = classify_active_joints(all_scripted_trajs, act_cols)
    active_mask = pick_active_joints(all_scripted_trajs, act_cols)
    ss_tot = compute_ss_tot(all_scripted_trajs)

    results = []
    for (run_id, ablation), group in net_df.groupby(["Run_ID", "Ablation_mode"]):
        net_trajs = build_trajectory_list(group, act_cols, group_cols=["Seed"])

        scripted_sub = scripted_df[scripted_df["Ablation_mode"] == "full"]
        scripted_trajs = build_trajectory_list(scripted_sub, act_cols, group_cols=["Seed"])

        #print(net_trajs)
        #print(scripted_trajs)

        metrics = evaluate_config(scripted_trajs, net_trajs, ss_tot, active_mask)

        results.append({
            "run_id": run_id,
            "ablation_mode": ablation,
            "architecture": run_info[run_id]["architecture"],
            "pretraining": run_info[run_id]["pretraining"],
            "r2_pooled_active": metrics["r2_pooled_active"],
            "mae_pooled_active": metrics["mae_pooled_active"],
            "rmse_pooled_active": metrics["rmse_pooled_active"],
            "n_seeds": metrics["n_seeds"],
            "r2_per_joint": metrics["r2_per_joint"],     # kept for drill-down
            "mae_per_joint": metrics["mae_per_joint"],
            "rmse_per_joint": metrics["rmse_per_joint"],
        })

    results_df = pd.DataFrame(results).set_index(["run_id", "ablation_mode"])
    return results_df, active_mask
#####

def main():    # Prevent Pandas from wrapping broad tables onto multiple lines/pages
    pd.set_option('display.expand_frame_repr', False)

    # Tell Pandas your terminal width is arbitrarily wide (e.g., 1000 characters)
    pd.set_option('display.width', 1000)

    # Reduce floating-point precision to make numbers narrower (e.g., 0.180580 -> 0.181)
    pd.set_option('display.precision', 3)

    # Truncate long column header names if needed
    pd.set_option('display.max_colwidth', 15)

    all_df = pd.read_parquet(TRAJECTORY_DIR) # form a single dataset given a collection of trajectory files
    act_cols = get_actuator_columns(all_df)

    scripted_df = all_df[all_df["Run_ID"] == "00000000"]
    net_df = all_df[(all_df["Run_ID"] != "00000000")]

    step_count = all_df.groupby(["Run_ID", "Ablation_mode", "Seed"])["Step"].count()
    short_runs = step_count[step_count < 600].index.tolist()

    if len(short_runs) > 0:
        print(f"Failed to collect enough data for: {short_runs}")
    else:
        print("All runs correctly collected")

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

    results_df, active_mask = run_full_evaluation(net_df, scripted_df, run_info)

    # rank configs by the single pooled headline number
    ranking = results_df.sort_values("r2_pooled_active", ascending=False)
    print(ranking[["architecture", "pretraining", "r2_pooled_active", "mae_pooled_active", "rmse_pooled_active"]])

    # roll up to architecture level
    print(results_df.groupby(["architecture", "pretraining", "ablation_mode"])[
            ["r2_pooled_active", "mae_pooled_active", "rmse_pooled_active"]
        ].agg(["mean", "std", "count"]))

    # drill into a specific config that looks bad, per-joint
    """
    bad_run = results_df.loc[("net_v3_a", "full")]
    per_joint_r2 = pd.Series(bad_run["r2_per_joint"], index=act_cols)
    per_joint_r2.sort_values().head(10)   # worst joints for this config
    """

    # and drill further into per-seed outliers for a specific joint/config
    scripted_trajs = build_trajectory_list(scripted_df[scripted_df.Ablation_mode == "full"], act_cols, ["Seed"])
    net_trajs = build_trajectory_list(net_df[(net_df.Run_ID == "b188e09e") & (net_df.Ablation_mode == "full")], act_cols, ["Seed"])
    seed_df = per_seed_diagnostics(scripted_trajs, net_trajs, active_mask, act_cols)
    print(seed_df)

    

if __name__ == "__main__":
    main()