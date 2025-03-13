import gymnasium as gym
import numpy as np
import torchrl.envs

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.actors import ReflexivePolicy


import babybotreprise as bbr

from mimoEnv.utils import body_pos_to_world
from typing import Dict, List

import cv2 as cv
import matplotlib.pyplot as plt
import os
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import TensorDict
import torchrl
from numpy.typing import NDArray
import torch
import random
import mimoEnv.utils as me_utils


np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from babybotreprise.control.frames import Frame, iFrame, ControllableFrame
from babybotreprise.control.frames import Frame
import logging

def misalignment(eef: Frame, target_xpos: NDArray) -> float:
	xpos    = eef.xpos
	xmat    = eef.xmat
	k       = eef.k

	w_k_eef = xmat @ k
	d = target_xpos - xpos
	d_versor = d / np.linalg.norm(d)
	
	cp = np.cross(w_k_eef, d_versor)
	cp_norm = np.linalg.norm(cp)

	theta = np.arcsin(cp_norm)
	
	return theta

@hydra.main(version_base="1.3.2", config_path="../config", config_name="armreachtest")
def main(cfg: DictConfig):

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging(cfg.loglevel)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Figures -- #

	fig, ax = plt.subplots(1, 2, figsize=(12, 6))
	hand_xpos_err = np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	head_msln_err = np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)

	
	if cfg.video.record:
		logging.info("Starting video recording...")
		# Define the codec and create a VideoWriter object
		fourcc = cv.VideoWriter_fourcc(*'mp4v')
		out = cv.VideoWriter(os.path.join("videos", "arm_reach_"+cfg.logging.name+".mp4"), fourcc, int(1/(env.dt*cfg.simulation.frame_skip)), (500, 500))


	from tqdm import tqdm

	with tqdm(total=cfg.n_reps, desc="Trial num") as trial_pbar:
		for j in range(cfg.n_reps):
			print(f"Step {j}")
			td = env.reset()

			rand_target = np.random.normal(np.array([0.06, 0.06, 0.05]), np.array([0.03, 0.1, 0.05]))

			#rand_target[0] = np.clip(rand_target[0], 0.1, 0.3)
			#rand_target[2] = np.clip(rand_target[0], 0.03, 0.12)

			w_target = body_pos_to_world(env.data, rand_target, env.model.body('upper_body').id)

			w_target[2] = np.clip(w_target[2], 0.1, 0.5)

			policy.prereach_reflex._scheduler.fixed_tgt_pos = w_target

			policy.prereach_reflex._scheduler.reset()

			td = env.rollout(cfg.simulation.n_pre_steps)[-1]

			print(f"Target: {rand_target}")

			# Deactivate contacts to avoid self-collision
			geoms = me_utils.get_geoms_for_body_tree(env.model, env.model.body('left_hand').id)
			
			env.model.geom_contype[geoms] = 0
			env.model.geom_conaffinity[geoms] = 0

	
			with tqdm(total=cfg.simulation.n_steps, desc="Simulation step") as step_pbar:
				for i in range(cfg.simulation.n_steps):

					td_waction = policy(td)

					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					hand_xpos_err[j, i] = np.linalg.norm(rand_target - td["eef", "left_hand", "xpos"].numpy())
					head_msln_err[j, i] = misalignment(policy.prereach_reflex.eefs["left_hand"], rand_target)

					step_pbar.update()

					if cfg.video.record and i > cfg.video.start_after and i < cfg.video.start_after + cfg.video.record_for:
						img = env.render()
						img_bgr = cv.cvtColor(img, cv.COLOR_RGB2BGR)
						out.write(img_bgr)

					if env.env.render_mode == "human":
						env.render()

			ax[0].plot(hand_xpos_err[j], label=str(j))
			ax[1].plot(head_msln_err[j], label=str(j))

			trial_pbar.update()
					#env.render()
					
	
	# Release the VideoWriter object
	if cfg.video.record:
		out.release()
		logging.info(f"Video recording {cfg.logging.name} saved.")


	
	xpos_m = np.mean(hand_xpos_err, axis=0)
	xpos_std = np.std(hand_xpos_err, axis=0)

	ax[0].plot(xpos_m, label="Mean")
	ax[0].fill_between(np.arange(cfg.simulation.n_steps), np.clip(xpos_m - xpos_std, 0, None), xpos_m + xpos_std, alpha=0.5)

	# add labels to axes
	ax[0].set_title("Hand Translation Error")
	ax[0].set_xlabel("Steps")
	ax[0].set_ylabel("Error (m)")
	ax[0].set_ylim(0, 0.4)

	msln_m = np.mean(head_msln_err, axis=0)
	msln_std = np.std(head_msln_err, axis=0)

	ax[1].plot(msln_m, label="Mean")
	ax[1].fill_between(np.arange(cfg.simulation.n_steps), msln_m - msln_std, msln_m + msln_std, alpha=0.5)
	ax[1].set_title("Head Alignment Error")
	ax[1].set_xlabel("Steps")
	ax[1].set_ylabel("Error (rad)")

	fig.suptitle(f"Head and Hand Control Error (N_REP={cfg.n_reps})")

	fig.savefig(os.path.join("plots", f"ctrl_err_{cfg.logging.name}.png"))

	#plt.show()


if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()