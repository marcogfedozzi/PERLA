"""
A script for running a trajectory with a scripted policy, collecting the 3D pose regressed by a pretrained net and
optionally plotting it in a collected video.
"""


import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import logging
from tqdm import tqdm
import torchrl
import torchrl.envs.transforms as T

import numpy as np
from tensordict import TensorDict, NestedKey
from tensordict.nn import TensorDictModule
from typing import Dict, Tuple

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

from babybotreprise.analysis import DataStoring
from babybotreprise.visualizers import EnvRenderer
from babybotreprise.training.utils import ObjectVisibleChecker, get_trained_module

import cv2 as cv
from contextlib import nullcontext

class AblateModality:
    """
    Context manager to temporarily zero-out the output of a specific neural network module.
    """
    def __init__(self, target_module: TensorDictModule):
        self.target_module = target_module
        self.handle = None

    def __enter__(self):
        # This hook intercepts the output of the module and replaces it with zeros
        def zero_hook(module, args, output):
            return torch.zeros_like(output)
            
        # Register the hook
        self.handle = self.target_module.register_forward_hook(zero_hook)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Safely remove the hook when the 'with' block ends
        self.handle.remove()

class FakeActionAnalyzer():
	def update(self, *args, **kwargs):
		pass

class ToyPos3DStorage():
	def __init__(self, 
				env: MIMoToysEnv, 
				run_id: str,
				seed: int,
				real_toy_pos_key: str,
				regr_toy_pos_key: str
			  ):
		self.model, self.data = env.model, env.data
		self.init_pose = env.env.init_pose.name
		self.run_id = run_id

		self.toy_keys = {
			"real": real_toy_pos_key,
			"regr": regr_toy_pos_key
		}

		self.seed = seed
	
	def __call__(self, td: TensorDict, step: int, real_2d_pos, regr_2d_pos, ablation_mode="full") -> Dict:
		td = td.detach().cpu()

		out = {
			"Run_ID": self.run_id,
			"Seed": self.seed,
			"Step": step,
			"Pose": self.init_pose,
			"Ablation": ablation_mode
		}

		for is_real, k in self.toy_keys.items():
			for k, f in zip(('x', 'y', 'z'), td[k].tolist()):
				out[is_real+'_toy3d_'+k] = f

		for is_real, pos2d in zip(self.toy_keys, (real_2d_pos, regr_2d_pos)):
			for k, f in zip(('x', 'y'), pos2d):
				out[is_real+'_toy2d_'+k] = f


		return out

def compute_toy3d_from_distance(td: TensorDict, hand_key: NestedKey, distance_key: NestedKey, regr_toy_key: NestedKey):
	toy_3d = td[hand_key] + td[distance_key]


REAL_COLOR = (0,255,0)
REGR_COLOR = (255,0,0)

REAL_TOY_KEY = ("input","toy","xpos")
REGR_TOY_KEY = ("output","toy","xpos")

HAND_KEY = ("eef","left_hand","xpos")
DIST_KEY = ("output","distance","toy")

IMG_H, IMG_W = 64, 64

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="toy_regression_visualization")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Scripted Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Pretrained Net -- #

	trsfs_names = [
		"extract_proprio_transform",
		"compute_distance_transform",
		"rename_transform_vis_target" ,
		"rename_transform_vis",
		"rename_transform_ppc",
		"rename_transform",
		"rename_transform_distance",
		"to_tensor_image",
		"ppcaug_angle2sincos",
		"double_to_float_transform",
		"double_to_float_transform",
		"select_transform",
	]

	toy_regression_module, transform = get_trained_module(
		cfg.module.project_name, cfg.module.run_id, cfg.module.entity_name,
		cfg.module.checkpoint_path,
		transforms_name=trsfs_names,
		freeze_module=True
	)

	if cfg.collect.regression_target == "dist":
		
		REAL_TOY_KEY = ("toy","xpos")
		REGR_TOY_KEY = ("derived","toy","xpos")


	ablation_context = {"full": nullcontext()}
	
	if OmegaConf.select(cfg, "collect.ablation", default=False):
		# TODO: think about using th keys instead of module names for more robust and clearer operation

		#LABELS += ["Trained-NoVis", "Trained-NoPPC", "Trained-NoVel"]
		vis_net, ppc_net = None, None

		for mod_name, submodule in toy_regression_module.module.named_modules():
			name_suffix = mod_name.split('.')[-1]
			if name_suffix == "vis_encoder":
				vis_net = list(submodule.modules())[-1]
				ablation_context["novis"] = AblateModality(vis_net)

			elif name_suffix ==  "ppc_encoder":
				ppc_net = list(submodule.modules())[-1]
				ablation_context["noppc"] = AblateModality(ppc_net)


	# -- VisChecker for projecting to 2d -- #

	vis_checker = ObjectVisibleChecker(img_h = IMG_H, img_w = IMG_W)

	def get_2d_pos(td: TensorDict, toy_key: str):
		vis_checker.reset()

		vis_checker.target_pos 	= td[toy_key]
		vis_checker.eye_pos 	= td["eef", "left_eye", "xpos"]
		vis_checker.eye_quat 	= td["eef", "left_eye", "xquat"]

		vis_checker.compute_plane_projection()

		return vis_checker.target_pos_2d.squeeze().to(dtype=torch.int32).tolist()


	# - Storage -- #
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")

		action_analyzer = ToyPos3DStorage(
			env, 
			run_id=cfg.module.run_id,
			seed=cfg.simulation.seed,
			real_toy_pos_key=REAL_TOY_KEY,
			regr_toy_pos_key=REGR_TOY_KEY,
		)

	else:
		logging.info("Skipping trajectory storage")
		action_analyzer = FakeActionAnalyzer()

	# -- Renderer operation -- #

	def _draw_eyes_projection(img, real_pos_2d, regr_pos_2d):
		img = cv.drawMarker(
			img,
			position=real_pos_2d,
			color=REAL_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=10,
			thickness=1
		)

		img = cv.drawMarker(
			img,
			position=regr_pos_2d,
			color=REGR_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=10,
			thickness=1
		)

		return img


	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=cfg.logging.name,
		frame_skip=cfg.simulation.frame_skip, dominant_eye=cfg.simulation.dominant_eye,s=2,
		img_eye_func=_draw_eyes_projection
	)
	
	# -- Run simulation -- #

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)[-1]

	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
		with EnvRenderer(**renderer_kwargs) as renderer:
			with DataStoring(storage_datapath, action_analyzer) as storage:
				for step in range(cfg.simulation.n_steps):

					#print(transform)
					#print(transform(td))
					#for abl_mode, abl_cntxt in ablation_context.items():
					#	with abl_cntxt:
					#		
					#		td_toy = toy_regression_module(transform(td.copy().unsqueeze(0))).squeeze()
#
					#		real_pos_2d = get_2d_pos(td_toy, REAL_TOY_KEY)
					#		regr_pos_2d = get_2d_pos(td_toy, REGR_TOY_KEY)
#
					#		storage.add(td_toy, step, real_pos_2d, regr_pos_2d, abl_mode)

					td_toy = toy_regression_module(transform(td.copy().unsqueeze(0))).squeeze()

					if cfg.collect.regression_target == "dist":
						td_toy[REGR_TOY_KEY] = td_toy[HAND_KEY] + td_toy[DIST_KEY]

					
					real_pos_2d = get_2d_pos(td_toy, REAL_TOY_KEY)
					regr_pos_2d = get_2d_pos(td_toy, REGR_TOY_KEY)

					td_waction = policy(td)
					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					renderer.render(td_waction, img_eye_func_kwargs=dict(real_pos_2d=real_pos_2d, regr_pos_2d=regr_pos_2d))
					step_bar.update()


	logging.info("Completed run")
	
	del policy
	del env
	

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()