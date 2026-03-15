
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import random
import torch
import os
import logging
import torchrl.envs
from tqdm import tqdm

import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt

from tensordict import TensorDict

import torchrl
from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.visualizers import AttentionVisualizer
from babybotreprise.control.utils import IndexGetter

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

_PLOT_JOINT_OPTS = ['qpos', 'qvel', 'qacc', 'ctrl']

# TODO: test if the orientation avoidance works
# TODO: toggle arm target control only if an object is in view/ if saliency is higher than threshold
# 	NOTE: there are already instances in which the saliency is None, BUT they are treated as the scheduler hadn't fired yet, so the control will keep 
#		  trying to reach for it. I could simply multiply the control values by a constant (<1) with each timestep (with a lower limit, do not let it
#		  reach 0)


@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="test")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	if cfg.video.record or cfg.show_attention:
		import cv2 as cv

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)


	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	#return

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Init Env -- #

	if cfg.simulation.n_pre_steps > 0:
		with env.set_toy_control(False):
			td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)
		
		td = td[-1]
	
	else:
		td: TensorDict = env.reset()


	if cfg.plot_joints in _PLOT_JOINT_OPTS:
		target_joint_values = {}
		if cfg.plot_joints == 'qpos':
			from babybotreprise.visualizers.joint_plot import QposJointPlotter as QJointPlotter
			target_joint_values=env.target_joint_posture
		elif cfg.plot_joints == 'qvel':
			from babybotreprise.visualizers.joint_plot import QvelJointPlotter as QJointPlotter
		elif cfg.plot_joints == 'qacc':
			from babybotreprise.visualizers.joint_plot import QaccJointPlotter as QJointPlotter
		elif cfg.plot_joints == 'ctrl':
			from babybotreprise.visualizers.joint_plot import CtrlJointPlotter as QJointPlotter
	else:
		with open_dict(cfg):
			cfg.plot_joints = None

	if cfg.show_attention:
		visualizer = AttentionVisualizer(env.vision, policy.prereach_reflex._scheduler.attn.v1hs, 
								  normalization_thresh=0, vis_type=cfg.show_attention_type)
		plt.show(block=False)

	if cfg.plot_joints:
		jnt_plotter = QJointPlotter(env, 
						IndexGetter(env.model)(
							subtree_type='head'), 
							#joint_list=MIMo_POSE.target_joint_posture.keys(), check_constraints=False), 
						target_joint_values=target_joint_values, rangelim=30.0)

	
	indexes = IndexGetter(env.model)(subtree_type='head')

	env: MIMoCustomEnv

	logging.info("Starting simulation...")

	_vr = cfg.video.record

	if _vr:
		if isinstance(_vr, bool):
			_vr == "out"
		assert _vr in ("left", "right", "out"), "unrecognized value for video.record, expected either a boolean or one of 'left', 'right' or 'out'" 
		logging.info("Starting video recording...")
		# Define the codec and create a VideoWriter object
		if _vr == "out":
			_w, _h = 500, 500
		else:
			# _w, _h = env.vision.width["eye_"+_vr], env.vision.height["eye_"+_vr]
			_h = env.vision.height["eye_"+_vr]
			_w = _h

		fourcc = cv.VideoWriter_fourcc(*'mp4v')
		out = cv.VideoWriter(os.path.join("videos", cfg.logging.name+"_"+_vr+".mp4"), fourcc, int(1/(env.dt*cfg.simulation.frame_skip)), (_w, _h))
		
	pbar = tqdm(total=cfg.simulation.n_steps, desc="Simulation Progress", unit="step")

	for i in range(cfg.simulation.n_steps):
		#print("---")
		td_waction = policy(td)
		#if len(policy.prereach_reflex._scheduler.attn.attn_win) > 0 and i > 10:
		#	point = policy.prereach_reflex._scheduler.attn.attn_win[-1]
		#	print("Attn win: ", point)
		#	indexes = env.vision.get_2d_from_3d(point, 'eye_left')
		#	print("Inverse: ", indexes)

		stepped_td = env.step(td_waction)

		if stepped_td["next", "truncated"]:
			td = env.reset()
			with env.set_toy_control(False):
				td = env.rollout(cfg.simulation.n_pre_steps)[-1]
			
			policy.prereach_reflex._scheduler.reset()
		else:
			td = torchrl.envs.step_mdp(stepped_td)

		if cfg.plot_joints:
			jnt_plotter.plot()
			plt.show(block=False)

		if cfg.show_attention and len(policy.prereach_reflex._scheduler.attn.attn_win) > 0 and i % cfg.show_every == 0:
			#point = np.median(policy.prereach_reflex._scheduler.attn.attn_win, axis=0)
			point = policy.prereach_reflex.targets["head"].xpos
			indexes = env.vision.get_2d_from_3d(point, 'eye_left')

			superimg = policy.prereach_reflex._scheduler.attn.superimg

			visualizer.show(td["eye_left_trsf"], superimg, "eye_left", indexes)
			plt.show(block=False)
			plt.pause(1e-4)

		if _vr and i > cfg.video.start_after and i < cfg.video.start_after + cfg.video.record_for:
			if _vr == "out":
				img = env.render()
			else:       
				img = env.vision.get_cartesian_image(td["eye_"+_vr].numpy(), "eye_"+_vr)     
			img_bgr = cv.cvtColor(img, cv.COLOR_RGB2BGR)
			out.write(img_bgr)
	
		else:
			env.render()
		

		pbar.update(1)

		if td["done"]:
			break
		
	
	# Release the VideoWriter object
	if cfg.video.record:
		out.release()
		logging.info(f"Video recording {cfg.logging.name}_{_vr} saved.")

	if cfg.output_scene_file:
		with open(cfg.output_scene_file, 'w') as file:
			file.write(env.scene_composer.scene)
			file.flush()

	pbar.close()


if __name__ == "__main__":
	bbr.utils.register_resolvers()

	main()