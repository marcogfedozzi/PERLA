# This is a script that runs the simulation with a standard policy and, at the same time, uses a pretrained net
# to generate the action profile given the input, to compare the evolution of the two

import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.actors.trained_actor import TrainedPolicy
from babybotreprise.envs import MIMoToysEnv
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import os
import matplotlib.pyplot as plt
from math import ceil
from typing import Dict

import torch
import mujoco
from omegaconf.errors import ConfigAttributeError
from babybotreprise.analysis import DataStoring
from babybotreprise.control.id_control import cruxT, RegInv
from babybotreprise.visualizers import EnvRenderer
from babybotreprise.training.utils import ObjectVisibleChecker
from contextlib import nullcontext


FAKE_RUN_ID = "00000000"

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

class ClosedLoopActionAnalyzer():
	def __init__(self, env: MIMoToysEnv, run_id: str, 
			  vis_checker: ObjectVisibleChecker,
			  seed: int | None,
			  ablation_mode: str = "full"):
		self.model, self.data = env.model, env.data

		self.run_id = run_id


		self.seed = seed

		self.step = None
		self.init_pose = env.env.init_pose.name

		self.vis_checker = vis_checker
		self.ablation_mode = ablation_mode


	
	def __call__(self, td: TensorDict) -> Dict:
		td = td.detach().cpu()

		# Force at end effector = J x M_inv x ctrl
		# note that M should be the same for both all policies (scripted, trained, ablated)
		# and should therefore be passed to this class before any stepping of the env.


		out = {
			"Run_ID": self.run_id,
			"Ablation_mode": self.ablation_mode,
			"Seed": self.seed,
			"Step": self.step,
			"Pose": self.init_pose
		}


		# 1. compute euclidean distance between toy and hands

		toy_pos = td["toy", "xpos"]
		for hand in ("left", "right"):

			hand_3d_pos = td["eef", f"{hand}_hand", "xpos"]

			dist = torch.linalg.vector_norm(toy_pos - hand_3d_pos, dim=-1)
			out[f"ToyxH_{hand[0].capitalize()}"] = dist.tolist()

		# 2. Compute angle distance between hand and eye (ipsilateral and contralateral)
		
		for eye in ("left", "right"):
			for hand in ("left", "right"):
				self.vis_checker.reset()
				
				hand_3d_pos = td["eef", f"{hand}_hand", "xpos"]
				eye_pos = td["eef", f"{eye}_eye", "xpos"]
				eye_quat = td["eef", f"{eye}_eye", "xquat"]

				self.vis_checker.target_pos = hand_3d_pos
				self.vis_checker.eye_pos = eye_pos
				self.vis_checker.eye_quat = eye_quat

				self.vis_checker.compute_radial_distance()

				hand_eye_angle = self.vis_checker.projection_angle

				out[f"E_{eye[0].capitalize()}xH_{hand[0].capitalize()}"] = hand_eye_angle.tolist()

		# 3. Compute angle dstance between toy and eye (left, right)
		# TODO: remember to consider only the 90% percentile of this, as there will be large instantaneous
		# jumps when the object changes


		for eye in ("left", "right"):
			self.vis_checker.reset()
			
			eye_pos = td["eef", f"{eye}_eye", "xpos"]
			eye_quat = td["eef", f"{eye}_eye", "xquat"]

			self.vis_checker.target_pos = toy_pos
			self.vis_checker.eye_pos = eye_pos
			self.vis_checker.eye_quat = eye_quat

			self.vis_checker.compute_radial_distance()

			toy_eye_angle = self.vis_checker.projection_angle

			out[f"E_{eye[0].capitalize()}xToy"] = toy_eye_angle.tolist()

		return out

IMG_H = IMG_W = 64

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="closed_loop_policy_collection")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	env: MIMoToysEnv = bbr.utils.make_env(cfg)
	#print(env.scene_composer.scene); return

	# -- Scripted Policy -- #



	run_id = OmegaConf.select(cfg, "trained_policy.run_id")


	if run_id is None:

		policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env, policy_key="scripted_policy")
		policy_label = "Reflexive"
		ablation = "full"
		subnet = None
	else:
		policy: TrainedPolicy = bbr.utils.make_policy(cfg, env, policy_key="trained_policy")
		policy_label = "Trained"

		ablation = OmegaConf.select(cfg, "collect.ablation", default="full")
		subnet = None
		
		if ablation and ablation != "full":

			for mod_name, submodule in policy.module.named_modules():
				name_suffix = mod_name.split('.')[-1]
				if ablation == "novis" and name_suffix == "vis_encoder":
					subnet = list(submodule.modules())[-1]

				elif ablation == "noppc" and name_suffix ==  "ppc_encoder":
					subnet = list(submodule.modules())[-1]


	run_id = run_id or cfg.scripted_run_id

	act_names = []
	act_indexes = []
	for i in range(env.model.nu):
		jn = env.model.actuator(i).name
		if jn.startswith("act:"):
			act_names.append(jn.split("act:")[1])
			act_indexes.append(i)


	# - Storage -- #
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")


		vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
					heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
					img_h = IMG_H, img_w = IMG_W
				)
		
		action_analyzer = ClosedLoopActionAnalyzer(
			env, run_id,
			vis_checker,
			seed=cfg.simulation.seed,
			ablation_mode=ablation
		)

	else:
		logging.info("Skipping trajectory storage")
		action_analyzer = FakeActionAnalyzer()

	
	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=cfg.logging.name,
		frame_skip=cfg.simulation.frame_skip, dominant_eye=cfg.simulation.dominant_eye,s=2
	)

	# -- Run simulation -- #

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)[-1]

	dist = {side: np.empty(cfg.simulation.n_steps) for side in ("left","right")}

	_maybe_ablate = AblateModality(subnet) if subnet is not None else nullcontext()
	
	with torch.no_grad():
		with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
			with _maybe_ablate:
				with EnvRenderer(**renderer_kwargs) as renderer:
					with DataStoring(storage_datapath, action_analyzer) as storage:
						for step in range(cfg.simulation.n_steps):

							td_waction = policy(td)

							stepped_td = env.step(td_waction)
							renderer.render(td_waction)
							storage.add(td_waction)


							td = torchrl.envs.step_mdp(stepped_td)

							step_bar.update()

	logging.info("Completed run")

	del policy
	del env

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()