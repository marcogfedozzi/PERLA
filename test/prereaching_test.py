
import hydra
from omegaconf import DictConfig, OmegaConf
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
from tensordict.nn import TensorDictModule

import torchrl
from torchrl.data import TensorDictReplayBuffer, ReplayBuffer, LazyMemmapStorage, TED2Flat
from torchrl.data import Binary, UnboundedContinuous, Composite, Categorical
from torchrl.collectors import SyncDataCollector
from torchrl.envs import GymEnv, TransformedEnv, ToTensorImage, ExcludeTransform, default_info_dict_reader, Compose, RenameTransform

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.visualizers import AttentionVisualizer
from babybotreprise.control.utils import IndexGetter

from torchrl.envs.gym_like import BaseInfoDictReader

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

SHOW_ATTENTION 	= 	False
_PLOT_JOINT_OPTS = ['qpos', 'qvel', 'qacc', 'ctrl']

RECORD_VIDEO 	= False
if RECORD_VIDEO or SHOW_ATTENTION:
	import cv2 as cv

rand_gen = False

# TODO: test if the orientation avoidance works
# TODO: toggle arm target control only if an object is in view/ if saliency is higher than threshold
# 	NOTE: there are already instances in which the saliency is None, BUT they are treated as the scheduler hadn't fired yet, so the control will keep 
#		  trying to reach for it. I could simply multiply the control values by a constant (<1) with each timestep (with a lower limit, do not let it
#		  reach 0)

@hydra.main(version_base="1.3.2", config_path="../config/dataset", config_name="default")
def main(cfg: DictConfig):

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging()

	# -- Environment -- #

	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)
	
	env: MIMoToysEnv = TransformedEnv(
			GymEnv("MIMoToysEnv-v0",
				init_pose=cfg.env.pose,
				toys_path=cfg.env.toys_path,
				vision_params=vision_params.params, 
				vision_class=vision_params.vision_class, 
				proprio_params={'components': cfg.env.proprio}, 
				touch_params=touch_params.params,
				render_mode="rgb_array",
				scene_params=dict(cfg.scene),
				is_toy_control_active=True,
				goals_in_observation=False,
				frame_skip=cfg.simulation.frame_skip,
				toys_return_to_start_time=cfg.env.toys_return_to_start_time,),
			ToTensorImage(from_int=True, 
				 in_keys=["eye_left", "eye_right"], 
				 out_keys=["eye_left_trsf", "eye_right_trsf"],
				 dtype=torch.float32)
	)
	env.set_seed(cfg.simulation.seed)
	env.auto_register_info_dict()
	orig_keys, split_keys = env.split_keys(env.fake_tensordict())
	env.append_transform(RenameTransform(orig_keys, split_keys))

	# -- Reflexive Policy -- #

	policy: bbr.actors.reflexive_actor.ReflexivePolicy = TensorDictModule(
		ReflexivePolicy(env,
			cfg.prereaching_reflex, cfg.env.control, cfg.grasp_reflex, 
			vision_params, touch_params, 
			vis_device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
		),
		in_keys=["eye_left_trsf", "eye_right_trsf"],
		out_keys=["action", "targets"]
	)


	# -- Init Env -- #

	#with env.set_toy_control(False):
	#	td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)

	PLOT_JOINTS = 'none' #'qpos'
	if PLOT_JOINTS in _PLOT_JOINT_OPTS:
		target_joint_values = {}
		if PLOT_JOINTS == 'qpos':
			from babybotreprise.visualizers.joint_plot import QposJointPlotter as QJointPlotter
			target_joint_values=env.target_joint_posture
		elif PLOT_JOINTS == 'qvel':
			from babybotreprise.visualizers.joint_plot import QvelJointPlotter as QJointPlotter
		elif PLOT_JOINTS == 'qacc':
			from babybotreprise.visualizers.joint_plot import QaccJointPlotter as QJointPlotter
		elif PLOT_JOINTS == 'ctrl':
			from babybotreprise.visualizers.joint_plot import CtrlJointPlotter as QJointPlotter
	else:
		PLOT_JOINTS = None

	if SHOW_ATTENTION:
		visualizer = AttentionVisualizer(env.vision, policy.prereach_reflex._scheduler.attn.v1hs, 
								  normalization_thresh=0, vis_type="rect")
		plt.show(block=False)

	if PLOT_JOINTS:
		jnt_plotter = QJointPlotter(env, 
						IndexGetter(env.model)(
							subtree_type='head'), 
							#joint_list=MIMo_POSE.target_joint_posture.keys(), check_constraints=False), 
						target_joint_values=target_joint_values, rangelim=30.0)

	imgs = []

	indexes = IndexGetter(env.model)(subtree_type='head')

	td = td[-1]

	env: MIMoCustomEnv

	logging.info("Starting simulation...")

	for i in range(cfg.simulation.n_steps):

		td_waction = policy(td)

		stepped_td = env.step(td_waction)

		if stepped_td["next", "truncated"]:
			td = env.reset()
			with env.set_toy_control(False):
				td = env.rollout(cfg.simulation.n_pre_steps)[-1]
			
			policy.prereach_reflex._scheduler.reset()
		else:
			td = torchrl.envs.step_mdp(stepped_td)

		if PLOT_JOINTS:
			jnt_plotter.plot()
			plt.show(block=False)

		if SHOW_ATTENTION and len(policy.prereach_reflex._scheduler.attn.attn_win) > 0:
			#point = np.median(policy.prereach_reflex._scheduler.attn.attn_win, axis=0)
			point = policy.prereach_reflex.targets["head"].xpos
			indexes = env.vision.get_2d_from_3d(point, 'eye_left')
			superimg = policy.prereach_reflex._scheduler.attn.superimg

			visualizer.show(td["eye_left_trsf"], superimg, "eye_left", indexes)
			plt.show(block=False)
			plt.pause(1e-4)

		if RECORD_VIDEO:
			img = env.render()
			img_bgr = cv.cvtColor(img, cv.COLOR_RGB2BGR)
			imgs.append(img_bgr)
	
		else:
			env.render()

		if td["done"]:
			break
		
	if RECORD_VIDEO:
		logging.info("Saving video recording...")
		# Define the codec and create a VideoWriter object
		fourcc = cv.VideoWriter_fourcc(*'mp4v')
		out = cv.VideoWriter('output.mp4', fourcc, int(1/env.dt), (imgs[0].shape[1], imgs[0].shape[0]))

		# Write the frames to the video file
		for img in imgs:
			out.write(img)

		# Release the VideoWriter object
		out.release()


if __name__ == "__main__":
	main()