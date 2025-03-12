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


np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from babybotreprise.control.frames import Frame, iFrame, ControllableFrame
from babybotreprise.control.eef_point import EEFPoint


def misalignment(eef: EEFPoint, target_xpos: NDArray) -> float:
	xpos    = eef.point.xpos
	xmat    = eef.point.xmat
	k       = eef.point.k

	w_k_eef = xmat @ k
	d = target_xpos - xpos
	d_versor = d / np.linalg.norm(d)
	
	cp = np.cross(w_k_eef, d_versor)
	cp_norm = np.linalg.norm(cp)

	theta = np.arcsin(cp_norm)
	
	return theta

@hydra.main(version_base="1.3.2", config_path="../config", config_name="armreachtest")
def main(cfg: DictConfig):

	np.random.seed(0)

	bbr.utils.set_logging()

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Init Env -- #

	if cfg.simulation.n_pre_steps > 0:
		with env.set_toy_control(False):
			td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)
		
		td = td[-1]
	
	else:
		td: TensorDict = env.reset()

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	fig, ax = plt.subplots(1, 2, figsize=(12, 6))
	hand_xpos_err = np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	head_msln_err = np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)

	# Deactivate contacts to avoid self-collision
	import mimoEnv.utils as me_utils
	geoms = me_utils.get_geoms_for_body_tree(env.model, env.model.body('left_hand').id)
	env.model.geom_contype[geoms] = 5
	env.model.geom_conaffinity[geoms] = 5

	#k = policy.prereach_reflex.eefs["left_hand"].k

	for j in range(cfg.n_reps):
		print(f"Step {j}")
		_ = env.reset()

		rand_target = np.random.normal(np.array([0.14, 0.06, 0.1]), np.array([0.04, 0.1, 0.04]))

		policy.prereach_reflex._scheduler.fixed_tgt_pos = body_pos_to_world(env.data, rand_target, env.model.body('upper_body').id)

		for i in range(cfg.simulation.n_steps):

			td_waction = policy(td)

			stepped_td = env.step(td_waction)

			td = torchrl.envs.step_mdp(stepped_td)

			hand_xpos_err[j, i] = np.linalg.norm(rand_target - td["eef", "left_hand", "xpos"].numpy())
			head_msln_err[j, i] = misalignment(policy.prereach_reflex.eefs["left_hand"], rand_target)

			# env.render()
	
	xpos_m = np.mean(hand_xpos_err, axis=0)
	xpos_std = np.std(hand_xpos_err, axis=0)

	ax[0].plot(xpos_m, label="Mean")
	ax[0].fill_between(np.arange(cfg.simulation.n_steps), np.clip(xpos_m - xpos_std, 0, None), xpos_m + xpos_std, alpha=0.5)

	# add labels to axes
	ax[0].set_title("Hand Translation Error")
	ax[0].set_xlabel("Steps")
	ax[0].set_ylabel("Error (m)")

	msln_m = np.mean(head_msln_err, axis=0)
	msln_std = np.std(head_msln_err, axis=0)

	ax[1].plot(msln_m, label="Mean")
	ax[1].fill_between(np.arange(cfg.simulation.n_steps), msln_m - msln_std, msln_m + msln_std, alpha=0.5)
	ax[1].set_title("Head Alignment Error")
	ax[1].set_xlabel("Steps")
	ax[1].set_ylabel("Error (rad)")

	fig.suptitle(f"Head and Hand Control Error (N_REP={cfg.n_reps})")

	fig.savefig(f"hand_head_control_error_{cfg.n_reps}.png")

	#plt.show()


if __name__ == "__main__":
	main()