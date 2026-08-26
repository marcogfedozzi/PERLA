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
from matplotlib.axes import Axes
import os
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import TensorDict
import torchrl
from numpy.typing import NDArray
import torch
import random
import mimoEnv.utils as me_utils
from scipy.spatial.transform import Rotation as R
from math import ceil
from babybotreprise.control.eef_point import EEFPoint
from collections import defaultdict

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from babybotreprise.control.frames import Frame, iFrame, ControllableFrame
from babybotreprise.control.frames import Frame
import logging
from functools import partial
from babybotreprise.visualizers import EnvRenderer

# DEBUG
from babybotreprise.control.id_control import Inv, Lambd
import mujoco

def misalignment(eef: EEFPoint, target_xpos: NDArray) -> float:
	xpos    = eef.point.xpos 	# world coords
	xmat    = eef.point.xmat 	# world coords
	k       = eef.point.k 	# frame coords

	w_k_eef = xmat @ k  
	d = target_xpos - xpos
	d_versor = d / np.linalg.norm(d)

	proj = np.dot(w_k_eef, d_versor)
	theta = np.arccos(proj)

	return theta

def hand_fovr_distance(env, td: TensorDict, dominant_hand="left", dominant_eye="left") -> float:
	"""Compute the distance between the hand and the 'Fovea Ray' """

	assert dominant_hand in ["left", "right"], "dominant_hand must be 'left' or 'right'"
	assert dominant_eye in ["left", "right"], "dominant_eye must be 'left' or 'right'"
	
	#p0 = td["eef", dominant_hand+"_hand", "xpos"]
	#p0 = me_utils.body_pos_to_world(env.data, p0, me_utils.get_body_id(env.model, body_name="upper_body"))
	#p0 = td["eef", "right_eye", "xpos"]
	#p0 = me_utils.world_pos_to_body(env.data, td["trgets", dominant_hand+"_hand", "xpos"], me_utils.get_body_id(env.model, body_name="upper_body"))
	p0 = td["targets", "head", "xpos"].numpy() # world pos
	
	p1 = td["eef", dominant_eye+"_eye", "xpos"]
	p1 = me_utils.body_pos_to_world(env.data, p1, me_utils.get_body_id(env.model, body_name="mimo_location"))

	p1_xquat = td["eef", dominant_eye+"_eye", "xquat"]
	p1_xmat = R.from_quat(me_utils.quat_wfirst_b(p1_xquat)).as_matrix()
	t = p1_xmat[..., 0]#
	return bbr.reflexes.utils.get_line_distance(p0, p1, t_line=t)


def cosine_distance(env, td: TensorDict, hand_side: str, eye_side: str):
	"""Find the projected target at the same distance from the head as the hand
	
	A target might be far away from the hand due to its depth, but might nevertheless
	be close in projected space. To verify that compute the distance of the hand from the head,
	and find the point along the head-target line that lies at that distance. 
	Then compute the distance between the hand and this projected target.
	"""

	eye_pos = td["eef", eye_side+"_eye", "xpos"].numpy()

	eye_xquat = td["eef", eye_side+"_eye", "xquat"]
	eye_xmat = R.from_quat(me_utils.quat_wfirst_b(eye_xquat)).as_matrix()
	t = eye_xmat[..., 0]#

	hand_pos = me_utils.body_pos_to_world(env.data,
		td["eef", hand_side+"_hand", "xpos"],
		me_utils.get_body_id(env.model, body_name="mimo_location"),
	)


	head_hand_vec 	= hand_pos - eye_pos

	hand_head_dist 	= np.linalg.norm(hand_pos - eye_pos)

	h_h_n = head_hand_vec / hand_head_dist

	alingment = (t * h_h_n).sum(-1)

	return alingment


def plot_mean_std_cartesian(x: NDArray, ax: Axes, n_steps: int, xlabel="Steps", ylabel="Error (m)", title="", ylim=None, clip_std=False):
	m = np.mean(x, axis=0)
	std = np.std(x, axis=0)

	ax.plot(m, label="Mean", color="tab:blue")
	low = np.clip(m - std, 0, None) if clip_std else m - std
	ax.fill_between(np.arange(n_steps), low, m + std, alpha=0.5)
	ax.set_title(title)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)
	if ylim is not None:
		ax.set_ylim(ylim)


def plot_mean_std_polar(x: NDArray, ax: Axes, n_steps: int, title=""):
	radius = np.arange(n_steps)
	m = np.mean(x, axis=0)
	std = np.std(x, axis=0)

	ax.plot(m, radius, label="Mean", color="tab:blue")
	ax.plot(np.clip(m - std, 0, np.pi), radius, color="tab:blue", alpha=0.35, ls="--")
	ax.plot(np.clip(m + std, 0, np.pi), radius, color="tab:blue", alpha=0.35, ls="--")
	ax.set_title(title)
	ax.set_xlabel("Error (rad)")
	ax.set_ylabel("Timestep")
	ax.set_thetamin(0)
	ax.set_thetamax(180)

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="armreachtest")
def main(cfg: DictConfig):

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging(cfg.loglevel)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	controllers = policy.prereach_reflex.controller.controllers
	EEFs = set()
	for c in controllers:
		eef : EEFPoint = getattr(c, 'eef', None)
		if eef is not None:
			EEFs.add(eef)
	EEFs = list(sorted(EEFs, key=lambda eef: eef.name))
	EEFs_dict = {eef.name: eef for eef in EEFs}

	# -- Figures -- #
	num_axes = len(EEFs) + 6
	fig = plt.figure(figsize=(16, 9))
	grid = fig.add_gridspec(2, ceil(num_axes / 2))
	ax = []
	polar_axes = {3, 4, 5} if cfg.plot_angle_polar else ()
	for idx in range(num_axes):
		row, col = divmod(idx, ceil(num_axes / 2))
		projection = "polar" if idx in polar_axes else None
		ax.append(fig.add_subplot(grid[row, col], projection=projection))
	#ax[3].set_axis_off()

	hand_xpos_err 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	hand_msln_err 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	#hand_fovr_err 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	#hand_fovr_alg 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	joint1_err	 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	joint2_err	 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)

	eye_msln_err 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	head_msln_err 	= np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64)
	eef_force		= {eef: np.zeros((cfg.n_reps, cfg.simulation.n_steps), dtype=np.float64) for eef in EEFs}
	
	handedness = cfg.policy.module.prereaching.handedness

	JOINT1_NAME = "robot:right_elbow"
	JOINT2_NAME = "robot:right_elbow"

	_side = 0
	keys = []
	if handedness != "right":
		_side += 1
		keys.append("left_hand")
	if handedness != "left":
		_side += -1 # if handedness == "both" then _side will continue being 0
		keys.append("right_hand")

	target_visibility = np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8)

	rgb_viewer = env.mujoco_renderer._viewers["rgb_array"]

	from tqdm import tqdm

	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=cfg.logging.name,
		frame_skip=cfg.simulation.frame_skip, 
		#dominant_eye=cfg.simulation.dominant_eye,
		dominant_eye=("left", "right"),
		codec='mp4v'
	)


	with EnvRenderer(**renderer_kwargs) as renderer:
		with tqdm(total=cfg.n_reps, desc="Trial num") as trial_pbar:
			for j in range(cfg.n_reps):
				print(f"Step {j}")


				td = env.reset()
				if cfg.simulation.n_pre_steps > 0:
					with env.set_toy_control(False):
						td = env.rollout(cfg.simulation.n_pre_steps)[-1]

				if cfg.fixed_target is None:
					rand_target = np.random.normal(np.array([0.3, _side*0.15, 0.1]), np.array([0.07, 0.07, 0.05]))
					#rand_target = np.random.normal(np.array([0.16, _side*0.08, 0.05]), np.array([0.03, 0.1, 0.05]))
					rand_target[0] = np.clip(rand_target[0], 0.1, 0.3)
					rand_target[2] = np.clip(rand_target[0], 0.03, 0.12)
				else:
					try:
						len(cfg.fixed_target[0]) # check if is an iterable
					except:
						# no, I have a single value
						rand_target = np.asarray(cfg.fixed_target)
					else:
						# yes, I have a range of values defined by the extrema
						assert len(cfg.fixed_target) == 2, "Expected a space defined by two extrema vertexes"
						rand_target = np.random.uniform(cfg.fixed_target[0], cfg.fixed_target[1])

				w_target = body_pos_to_world(env.data, rand_target, env.model.body('mimo_location').id)

				w_target[2] = np.clip(w_target[2], 0.1, 0.4)

				policy.prereach_reflex._scheduler.fixed_tgt_pos = w_target

				policy.prereach_reflex._scheduler.reset()

				# Deactivate contacts to avoid self-collision
				"""
				"""
				for k in keys:
					geoms = me_utils.get_geoms_for_body_tree(env.model, env.model.body(k).id)
				
					#orig_contype = env.model.geom_contype[geoms]
					#orig_conaff = env.model.geom_conaffinity[geoms]
					env.model.geom_contype[geoms] = 0
					env.model.geom_conaffinity[geoms] = 0

				rgb_viewer.vopt.geomgroup[:] = target_visibility
				rgb_viewer.vopt.sitegroup[:] = target_visibility
				rgb_viewer.vopt.jointgroup[:] = target_visibility
				rgb_viewer.vopt.tendongroup[:] = target_visibility
				rgb_viewer.vopt.actuatorgroup[:] = target_visibility
				rgb_viewer.vopt.skingroup[:] = target_visibility

				logging.info(f"Target placed at {rand_target} [{w_target}]")

		
				with tqdm(total=cfg.simulation.n_steps, desc="Simulation step") as step_pbar:
					for i in range(cfg.simulation.n_steps):
						# DEBUG Inertia
						"""
						M = np.zeros((env.model.nv, env.model.nv))
						mujoco.mj_fullM(env.model, M, env.data.qM)
						M_inv = Inv(M)
						Jp = EEFs_dict["right_eye"].point.jac[:3, :]
						Jr = EEFs_dict["right_eye"].point.jac[3:, :]
						L = Lambd(M_inv, Jr)
						I_eff = np.diag(L)
						I_scalar = np.max(np.linalg.eigvalsh(L))

						print(f"+++ {I_eff} [{I_scalar}] +++")
						"""

						"""
						M = np.zeros((env.model.nv, env.model.nv))
						mujoco.mj_fullM(env.model, M, env.data.qM)
						group_dofs = bbr.control.utils.IndexGetter(env.model)("legs")["dof_ids"]
						M_group = M[np.ix_(group_dofs, group_dofs)]

						print(f"+++ [{np.max(np.linalg.eigvalsh(M_group))}] {np.diag(M_group)} +++")
						"""
						
						"""
						for id in range(env.model.njnt):
							jnt_name = env.model.joint(id).name
							if "eye" in jnt_name:
								qpos = env.data.qpos[int(env.model.joint(id).qposadr)]
								jnt_range = env.model.joint(id).range
								if qpos >= jnt_range[1] or qpos <= jnt_range[0]:
									out_of_range[jnt_name] += 1
						"""

						#if i > cfg.simulation.n_steps * 0.3:
						#	env.model.geom_contype[geoms] = orig_contype
						#	env.model.geom_conaffinity[geoms] = orig_conaff

						# Compute forces

						for eef in eef_force:
							#wrench = eef.compute_effect(env.data.qvel)
							wrench = policy.prereach_reflex.controller.get_total_field_at_eff(eef)
							eef_force[eef][j, i] += np.linalg.norm(wrench)

						td_waction = policy(td)

						stepped_td = env.step(td_waction)


						td = torchrl.envs.step_mdp(stepped_td)

						if cfg.save_eye_every is not None and cfg.save_eye_every > 0 and i % cfg.save_eye_every == 0:
							plt.imsave(os.path.join(cfg.fig_savedir, f"{cfg.logging.name}_{handedness}_step_{i}.png"), td["eye_left"].numpy())


						for k in keys:
							real_target = policy.prereach_reflex.targets_xpos[k]
							side = k.split("_")[0]
							hand_xpos_err[j, i] += np.linalg.norm(real_target - policy.prereach_reflex.eefs[k].point.xpos)/len(keys)
							hand_msln_err[j, i] += misalignment(policy.prereach_reflex.eefs[k], real_target)/len(keys)
							#hand_fovr_err[j, i] += hand_fovr_distance(env, td, dominant_hand=side, dominant_eye=side)/len(keys)
							#hand_fovr_alg[j, i] += cosine_distance(env, td, hand_side=side, eye_side=side)/len(keys)


							#print(f'{td["eef", k, "xpos"].numpy()} - {rand_target}')
							#print('-'*10)
						joint1_err[j,i] = env.data.joint(JOINT1_NAME).qpos[0]
						joint2_err[j,i] = env.data.joint(JOINT2_NAME).qpos[0]

						real_target = policy.prereach_reflex.targets_xpos["head"]
						eye_msln_err[j, i]  += misalignment(policy.prereach_reflex.eefs["right_eye"],  real_target)
						head_msln_err[j, i] += misalignment(policy.prereach_reflex.eefs["head"], real_target)

						step_pbar.update()
						#step_pbar.write(str(hand_fovr_err[j, i]))

						renderer.render(td)

				ax[0].plot(joint1_err[j], label=str(j), alpha=0.2, ls="--")
				ax[1].plot(joint2_err[j], label=str(j), alpha=0.2, ls="--")
				ax[0].plot(np.ones_like(joint1_err[j])*policy.prereach_reflex.ref_qpos[JOINT1_NAME], label=str(j), alpha=0.2, ls=":")
				ax[1].plot(np.ones_like(joint2_err[j])*policy.prereach_reflex.ref_qpos[JOINT2_NAME], label=str(j), alpha=0.2, ls=":")
				ax[0].plot(hand_xpos_err[j], label=str(j), alpha=0.2, ls="--")

				if cfg.plot_angle_polar:
					ax[3].plot(hand_msln_err[j], range(cfg.simulation.n_steps), label=str(j), alpha=0.2, ls="--")
					ax[4].plot( eye_msln_err[j], range(cfg.simulation.n_steps), label=str(j), alpha=0.2, ls="--")
					ax[5].plot(head_msln_err[j], range(cfg.simulation.n_steps), label=str(j), alpha=0.2, ls="--")
				else:
					ax[3].plot(hand_msln_err[j], label=str(j), alpha=0.2, ls="--")
					ax[4].plot( eye_msln_err[j], label=str(j), alpha=0.2, ls="--")
					ax[5].plot(head_msln_err[j], label=str(j), alpha=0.2, ls="--")

				for _ax, eef in zip(ax[6:], eef_force):
					_ax.plot(eef_force[eef][j], label=str(j), alpha=0.2, ls="--")

				trial_pbar.update()

	#print('-'*10)
	#print(out_of_range)
	#print('-'*10)
	# -- Plotting -- #

	plot_mean_std_cartesian(joint1_err, ax[0], cfg.simulation.n_steps, ylabel="Angle (rad)", title=f"{JOINT1_NAME} Posture Error", ylim=(-3, 3))
	plot_mean_std_cartesian(joint2_err, ax[1], cfg.simulation.n_steps, ylabel="Angle (rad)", title=f"{JOINT2_NAME} Posture Error", ylim=(-3, 3))

	plot_mean_std_cartesian(hand_xpos_err, ax[2], cfg.simulation.n_steps, ylabel="Error (m)", title="Hand Translation Error", ylim=(0, 0.4), clip_std=True)

	if cfg.plot_angle_polar:
		plot_mean_std_polar(hand_msln_err, ax[3], cfg.simulation.n_steps, title="Hand Alignment Error")
		plot_mean_std_polar(eye_msln_err, ax[4], cfg.simulation.n_steps, title="Eye Alignment Error")
		plot_mean_std_polar(head_msln_err, ax[5], cfg.simulation.n_steps, title="Head Alignment Error")
	else:
		plot_mean_std_cartesian(hand_msln_err, 	ax[3], cfg.simulation.n_steps, ylabel="Angle (rad)", title="Hand Alignment Error", ylim=(-3, 3))
		plot_mean_std_cartesian(eye_msln_err, 	ax[4], cfg.simulation.n_steps, ylabel="Angle (rad)", title="Eye Alignment Error", ylim=(-3, 3))
		plot_mean_std_cartesian(head_msln_err, 	ax[5], cfg.simulation.n_steps, ylabel="Angle (rad)", title="Head Alignment Error", ylim=(-3, 3))
		

	for _ax, eef in zip(ax[6:], eef_force):
		eef_name_pretty = ' '.join(eef.name.split('_')).capitalize()
		plot_mean_std_cartesian(eef_force[eef], _ax, cfg.simulation.n_steps, ylabel="Wrench (N or Nm)", title=f"{eef_name_pretty} total Wrench")

	plt.subplots_adjust(hspace=0.5)

	fig.suptitle(f"Hand Control Error (N_REP={cfg.n_reps})")

	os.makedirs(cfg.fig_savedir, exist_ok=True)
	fig_save_name = os.path.join(cfg.fig_savedir, f"{cfg.logging.name}_{handedness}.png")
	fig.savefig(fig_save_name)
	logging.info(f"Saved figure at {fig_save_name}")

	# plt.show()


if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()