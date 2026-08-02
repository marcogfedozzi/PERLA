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

FAKE_RUN_ID = "00000000"

def get_clean_action(td: TensorDict, idxs):
	return td["action"].detach().cpu().numpy()[idxs]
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

class OpenLoopActionAnalyzer():
	def __init__(self, env: MIMoToysEnv, run_id: str, 
			  lhand_site_name: str, rhand_site_name: str, 
			  seed: int | None,
			  dof_indexes, actuator_names):
		self.model, self.data = env.model, env.data

		self.M = np.zeros((self.model.nv, self.model.nv))
		self.M_inv = np.zeros_like(self.M)

		self.lJ = np.zeros((6, self.model.nv))
		self.rJ = np.zeros((6, self.model.nv))

		self.run_id = run_id

		self.lname = lhand_site_name
		self.rname = rhand_site_name

		self.seed = seed

		self.step = None
		self.dof_indexes = dof_indexes

		self.act_names = [f"act_{i:02d}_{act}" for i, act in enumerate(actuator_names)]
		self.init_pose = env.env.init_pose.name

	def update(self, step: int):
		# Code from ik_control: IKController
		self.step = step

		# -- Update Inertial Mass matrix -- #
		mujoco.mj_fullM(self.model, self.M, self.data.qM)

		# -- Update hands Jacobian -- #

		mujoco.mj_jacSite(m=self.model, d=self.data, 
			jacp=self.lJ[:3], jacr=self.lJ[3:], 
			site=int(self.model.site(self.lname).id))
		
		mujoco.mj_jacSite(m=self.model, d=self.data,
			jacp=self.rJ[:3], jacr=self.rJ[3:], 
			site=int(self.model.site(self.rname).id))

	
	def __call__(self, td: TensorDict, ablation_mode: str = "full") -> Dict:
		td = td.detach().cpu()

		# Force at end effector = J x M_inv x ctrl
		# note that M should be the same for both all policies (scripted, trained, ablated)
		# and should therefore be passed to this class before any stepping of the env.

		ctrl = td["action"].numpy()
		tau = np.zeros(self.model.nv)
		tau[self.dof_indexes] = ctrl

		M_inv = RegInv(self.M)

		# F = \bar{J}^T \tau # Khatib dynamically consistent pseudo-inverse
		lF = cruxT(self.lJ, M_inv) @ tau
		rF = cruxT(self.rJ, M_inv) @ tau

		out = {
			"Run_ID": self.run_id,
			"Ablation_mode": ablation_mode,
			"Seed": self.seed,
			"Step": self.step,
			"Pose": self.init_pose
		}

		for act_name, act in zip(self.act_names, ctrl):
			out[act_name] = act

		for side, screw in zip(('L', 'R'), (lF, rF)):
			for k, f in zip(('fx', 'fy', 'fz', 'wx', 'wy', 'wz'), screw):
				out[side+'_'+k] = f

		return out



@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="open_loop_policy_comparison")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	env: MIMoToysEnv = bbr.utils.make_env(cfg)
	#print(env.scene_composer.scene); return

	# -- Scripted Policy -- #

	scripted_policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)


	run_id = OmegaConf.select(cfg, "trained_policy.run_id")

	run_func = run_without_trained if run_id is None else run_with_trained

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

		action_analyzer = OpenLoopActionAnalyzer(
			env, run_id,
			lhand_site_name="eef:left_hand",
			rhand_site_name="eef:right_hand",
			seed=cfg.simulation.seed,
			dof_indexes=scripted_policy.prereach_reflex.controller._indexes["dof_ids"],
			actuator_names=act_names
		)

	else:
		logging.info("Skipping trajectory storage")
		action_analyzer = FakeActionAnalyzer()

	
	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=f"open_loop_comparison_{cfg.simulation.seed}_{run_id}_{cfg.simulation.n_steps}",
		frame_skip=cfg.simulation.frame_skip, dominant_eye=cfg.simulation.dominant_eye,s=2
	)

	
	# -- Run simulation -- #

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)[-1]

	run_func(cfg, env, scripted_policy, storage_datapath, action_analyzer, td, act_names, act_indexes, renderer_kwargs)
	
	del scripted_policy
	del env
	
	print("# ---------------- #")

def run_without_trained(cfg: DictConfig, 
						env, 
						scripted_policy, 
						storage_datapath, 
						action_analyzer,
						td,
						act_names, act_indexes,
						renderer_kwargs,
						*args, **kwargs):

	if OmegaConf.select(cfg, "collect.all_actuators", default=False):
		act_indexes_subsample = np.asarray(act_indexes)

	else:
		act_indexes_subsample = np.asarray([
			act_names.index(n) for n in [
				"head_swivel","head_tilt","head_tilt_side",
				"right_shoulder_horizontal", "right_shoulder_abduction", "right_shoulder_internal",
				"left_shoulder_horizontal", "left_shoulder_abduction", "left_shoulder_internal"
			]
		])
	
	ctrl = np.empty((len(act_indexes_subsample), cfg.simulation.n_steps))
	
	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
		with EnvRenderer(**renderer_kwargs) as renderer:
			with DataStoring(storage_datapath, action_analyzer) as storage:
				for step in range(cfg.simulation.n_steps):

					action_analyzer.update(step)

					td_waction = scripted_policy(td)
					ctrl[:, step] = get_clean_action(td_waction,act_indexes_subsample)

					storage.add(td_waction)

					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					step_bar.update()
					renderer.render(td_waction )

	to_plot = OmegaConf.select(cfg, "collect.plot", default=False)
	
	if to_plot:
		fig, axes = plt.subplots(ceil(len(act_indexes_subsample)/3),3, figsize=(10,10), dpi=100)

		t = np.asarray(range(cfg.simulation.n_steps))

		#colors = ["steelblue", "sandybrown"]

		for idx, (ax, act_idx) in enumerate(zip(axes.flatten(),  act_indexes_subsample)):
			
			ax.plot(t, ctrl[idx], linestyle='-', label="Reflexive")

			ax.set_title(act_names[act_idx])
			ax.set_ylim([-1,1])

		axes[0,1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.5), ncol=1, fancybox=True)

		fig.suptitle(f"Reflexive policy")
		img_path = os.path.join("plots_local/policy/", f"open_loop_comparison_{cfg.simulation.seed}_reflexive_{cfg.simulation.n_steps}.pdf")
		fig.savefig(img_path)
		logging.info(f"Saved imaged at {img_path}")
	

	logging.info("Completed run")
	

def run_with_trained(cfg: DictConfig,
					env, 
					scripted_policy, 
					storage_datapath, 
					action_analyzer,
					td,
					act_names, act_indexes,
					renderer_kwargs):

	# -- Trained Policy -- #

	trained_policy: TrainedPolicy = bbr.utils.make_policy(cfg, env, policy_key="trained_policy")
	
	if OmegaConf.select(cfg, "collect.all_actuators", default=False):
		act_indexes_subsample = np.asarray(act_indexes)

	else:
		act_indexes_subsample = np.asarray([
			act_names.index(n) for n in [
				"head_swivel","head_tilt","head_tilt_side",
				"right_shoulder_horizontal", "right_shoulder_abduction", "right_shoulder_internal",
				"left_shoulder_horizontal", "left_shoulder_abduction", "left_shoulder_internal"
			]
		])

	LABELS = ["Reflexive", "Trained"]

	if OmegaConf.select(cfg, "collect.ablation", default=False):
		# TODO: think about using th keys instead of module names for more robust and clearer operation

		#LABELS += ["Trained-NoVis", "Trained-NoPPC", "Trained-NoVel"]
		vis_net, ppc_net, extra_input_module = None, None, None

		for mod_name, submodule in trained_policy.module.named_modules():
			name_suffix = mod_name.split('.')[-1]
			if name_suffix == "vis_encoder":
				vis_net = list(submodule.modules())[-1]
				LABELS.append("Trained-NoVis")

			elif name_suffix ==  "ppc_encoder":
				ppc_net = list(submodule.modules())[-1]
				LABELS.append("Trained-NoPPC")

			elif name_suffix == "extra_input_norm":
				extra_input_module = list(submodule.modules())[-1]
				LABELS.append("Trained-NoVel")

	ctrl = {l: np.empty((len(act_indexes_subsample), cfg.simulation.n_steps)) for l in LABELS}


	with torch.no_grad():
		with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
			with DataStoring(storage_datapath, action_analyzer) as storage:
				for step in range(cfg.simulation.n_steps):

					t_td = td.copy()

					action_analyzer.update(step)

					td_waction = scripted_policy(td)
					ctrl["Reflexive"][:, step] = get_clean_action(td_waction, act_indexes_subsample)

					trained_td_waction = trained_policy(t_td)
					ctrl["Trained"][:, step] = get_clean_action(trained_td_waction, act_indexes_subsample)
					storage.add(trained_td_waction)

					# --- Ablation --- #
					# This could be made more compact but I prefer the extra readibilty
					if vis_net is not None:
						with AblateModality(vis_net):
							td_novis_waction = trained_policy(td.copy())
							ctrl["Trained-NoVis"][:, step] = get_clean_action(td_novis_waction, act_indexes_subsample)
							storage.add(td_novis_waction, "NoVis")


					if ppc_net is not None:
						with AblateModality(ppc_net):
							td_noppc_waction = trained_policy(td.copy())
							ctrl["Trained-NoPPC"][:, step] = get_clean_action(td_noppc_waction, act_indexes_subsample)
							storage.add(td_noppc_waction, "NoPPC")


					if extra_input_module is not None:
						with AblateModality(extra_input_module):
							td_novel_waction = trained_policy(td.copy())
							ctrl["Trained-NoVel"][:, step] = get_clean_action(td_novel_waction, act_indexes_subsample)
							storage.add(td_novel_waction, "NoVel")


					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					step_bar.update()

	logging.info("Completed run")

	to_plot = OmegaConf.select(cfg, "collect.plot", default=False)
	print_r2 = OmegaConf.select(cfg, "collect.print_r2", default=False)

	if print_r2:

		def r2_per_joint(scripted, net):
			ss_res = np.sum((net - scripted) ** 2, axis=0)
			ss_tot = np.sum((scripted - scripted.mean(axis=0)) ** 2, axis=0)
			r2 = np.full(scripted.shape[1], np.nan)
			valid = ss_tot > 1e-8
			r2[valid] = 1 - ss_res[valid] / ss_tot[valid]
			return r2

		for label, c_sig in ctrl.items():
			if label == "Reflexive":
				continue

			r2 = r2_per_joint(ctrl["Reflexive"], c_sig)

			print(f"R2-{label}: {r2.mean()} +- {r2.std()}")

	if to_plot:
		fig, axes = plt.subplots(ceil(len(act_indexes_subsample)/3),3, figsize=(10,10), dpi=100)

		t = np.asarray(range(cfg.simulation.n_steps))

		#colors = ["steelblue", "sandybrown"]

		for idx, (ax, act_idx) in enumerate(zip(axes.flatten(),  act_indexes_subsample)):
			for label, c_sig in ctrl.items():
				linestyle = '--' if "Trained" in label else '-'
				ax.plot(t, c_sig[idx], linestyle=linestyle, label=label)

			ax.set_title(act_names[act_idx])
			ax.set_ylim([-1,1])

		axes[0,1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.5), ncol=len(LABELS), fancybox=True)

		fig.suptitle(f"Reflexive vs Trained [{cfg.trained_policy.run_id}] policy")
		img_path = os.path.join("plots_local/policy/", f"open_loop_comparison_{cfg.simulation.seed}_{cfg.trained_policy.run_id}_{cfg.simulation.n_steps}.pdf")
		fig.savefig(img_path)
		logging.info(f"Saved imaged at {img_path}")
	
	del trained_policy

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()