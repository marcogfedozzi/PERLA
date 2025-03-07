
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
from torchrl.collectors import SyncDataCollector
from torchrl.envs import GymEnv, TransformedEnv, ToTensorImage, RenameTransform

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams
from babybotreprise.reflexes.utils import get_line_distance

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.visualizers import AttentionVisualizer
from babybotreprise.control.utils import IndexGetter
from torchrl.envs.libs.gym import GymWrapper
from numpy.typing import NDArray

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)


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
				render_mode="human",
				scene_params=dict(cfg.scene),
				is_toy_control_active=True,
				goals_in_observation=False,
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
		out_keys=["action", "targets_xpos", "targets_xquat"]
	)
	
	# -- Init Env -- #

	with env.set_toy_control(False):
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)

	td = td[-1]

	env: MIMoCustomEnv

	logging.info("Starting simulation...")

	for i in range(cfg.simulation.n_steps):

		# TODO:
		# [] get the EEFs xpos and xquat
		# [] get the direction of dominant_eye EEF x axis
		# [] compute the distance between FR and hand

		for name, eef in policy.prereach_reflex.eefs.items():
			print(f"{name}: xpos: {eef.xpos}, xmat: {eef.xmat}")

		p0 = policy.prereach_reflex.eefs["left_hand"].xpos
		p1 = policy.prereach_reflex.eefs[cfg.prereaching_reflex.dominant_eye+"_eye"].xpos
		t =  policy.prereach_reflex.eefs[cfg.prereaching_reflex.dominant_eye+"_eye"].xmat[:, 0]

		print(get_line_distance(p0, p1, t_line=t))

		td_waction = policy(td)

		stepped_td = env.step(td_waction)

		if stepped_td["next", "truncated"]:
			td = env.reset()
			with env.set_toy_control(False):
				td = env.rollout(cfg.simulation.n_pre_steps)[-1]
			
			policy.prereach_reflex._scheduler.reset()
		else:
			td = torchrl.envs.step_mdp(stepped_td)

		env.render()
		
if __name__ == "__main__":
	main()

