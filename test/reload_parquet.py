import numpy as np
from scipy import stats
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
from math import ceil

TRAJECTORY_DIR = "trajectories/"

def main():

    df_all = pd.read_parquet(TRAJECTORY_DIR) # form a single dataset given a collection of trajectory files
    step_count = df_all.groupby(["Run_ID", "Ablation_mode", "Seed"])["Step"].count().max()
    seed_count = df_all.groupby(["Run_ID", "Ablation_mode", "Step"])["Seed"].count().max()

    df_all = df_all.set_index(["Run_ID", "Ablation_mode", "Seed"]).sort_index()

    df_scripted = df_all.query('Run_ID == "00000000"')
    df_net = df_all.query('Run_ID == "00bdef71" and Ablation_mode == "full"')
    
    #df_scripted = df_all[(df_all["Run_ID"] == "00000000") & (df_all["Seed"] == 0)]
    #df_net = df_all[(df_all["Run_ID"] == "00bdef71") & (df_all["Seed"] == 0) and (df_all["Ablation_mode"] == "full")]

    act_cols = df_all.filter(regex=r"^act_\d{2}_").columns.tolist()
    #print(df_scripted)
    #print(df_net)

    net_arr = df_net[act_cols].to_numpy().reshape((-1, step_count, len(act_cols)))
    scripted_arr = df_scripted[act_cols].to_numpy().reshape((-1, step_count, len(act_cols)))

    #print(net_arr.shape); return


    #colors = ["steelblue", "sandybrown"]
    
    def r2_per_joint(scripted, net):
        #print(net)
        #print(scripted)
        ss_res = np.sum((net - scripted) ** 2, axis=0)
        ss_tot = np.sum((scripted - scripted.mean(axis=0)) ** 2, axis=0)
        r2 = np.full(scripted.shape[1], np.nan)
        #print(ss_res)
        #print(ss_tot)
        valid = ss_tot > 1e-8
        r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
        return r2

    def r2_pooled(scripted_list, net_list):
        """
        scripted_list, net_list: lists of (T, 44) arrays, one per seed/episode,
        all same ablation/run_id, time-aligned pairs.
        Returns per-joint R2 computed on pooled residuals across all episodes.
        """
        scripted_all = np.concatenate(scripted_list, axis=0)  # (sum_T, 44)
        net_all = np.concatenate(net_list, axis=0)

        ss_res = np.sum((net_all - scripted_all) ** 2, axis=0)
        ss_tot = np.sum((scripted_all - scripted_all.mean(axis=0)) ** 2, axis=0)

        r2 = np.full(scripted_all.shape[1], np.nan)
        valid = ss_tot > 1e-8
        r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
        return r2

    residual = net_arr.reshape((-1, len(act_cols))) - scripted_arr.reshape((-1, len(act_cols))) # [10*600, 44]
    abs_err = np.abs(residual)

    rmse_per_joint = np.sqrt((residual ** 2).mean(axis=0))
    mae_per_joint = abs_err.mean(axis=0)
    r2 = r2_pooled(scripted_arr, net_arr)

    df_metrics = pd.DataFrame([r2, mae_per_joint, rmse_per_joint], index=['r2', 'mae', 'rmse'], columns=act_cols)

    print(df_metrics.T)

    
    fig, axes = plt.subplots(ceil(seed_count/2),2, figsize=(10,10), dpi=100)
    
    t = np.asarray(range(600))

    p_sarr = scripted_arr.transpose((2,0,1)) # [44, 10, 600]
    p_narr = net_arr.transpose((2,0,1))

    act_idx = 15 # 4 # 21

    for ax, seed in zip(axes.flatten(),  range(seed_count)):
        for label, c_sig in zip(("Reflexive", "Trained"), (p_sarr, p_narr)):
            linestyle = '--' if "Trained" in label else '-'
            ax.plot(t, c_sig[act_idx, seed], linestyle=linestyle, label=label)

        ax.set_title(seed)
        ax.set_ylim([-1,1])

    axes[0,1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.5), ncol=2, fancybox=True)

    fig.suptitle(f"Reflexive vs Trained policy: {act_cols[act_idx]}")
    
    plt.plot()
    plt.show()

if __name__ == "__main__":
    main()