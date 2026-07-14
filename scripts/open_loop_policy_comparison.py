# This is a script that runs the simulation with a standard policy and, at the same time, uses a pretrained net
# to generate the action profile given the input, to compare the evolution of the two

import hydra
from omegaconf import DictConfig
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

import torch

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

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="open_loop_policy_comparison")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Scripted Policy -- #

	scripted_policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Scripted Policy -- #

	trained_policy: TrainedPolicy = bbr.utils.make_policy(cfg, env, policy_key="trained_policy")

	
	act_names = []
	act_indexes = []
	for i in range(env.model.nu):
		jn = env.model.actuator(i).name
		if jn.startswith("act:"):
			act_names.append(jn.split("act:")[1])
			act_indexes.append(i)

	interesting_indexes = np.asarray([
		act_names.index(n) for n in [
			"head_swivel","head_tilt","head_tilt_side",
			"right_shoulder_horizontal", "right_shoulder_abduction", "right_shoulder_internal",
			"left_shoulder_horizontal", "left_shoulder_abduction", "left_shoulder_internal"
		]
	])

	fig, axes = plt.subplots(ceil(len(interesting_indexes)/3),3, figsize=(10,10), dpi=100)

	LABELS = ["Reflexive", "Trained"]

	run_ablation = cfg.get('ablation', False)

	if run_ablation:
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

	ctrl = {l: np.empty((len(interesting_indexes), cfg.simulation.n_steps)) for l in LABELS}

	def get_clean_action(td: TensorDict):
		return td["action"].detach().cpu().numpy()[interesting_indexes]
	
	# -- Run simulation -- #

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)[-1]

	with torch.no_grad():
		with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
			for step in range(cfg.simulation.n_steps):

				t_td = td.copy()

				td_waction = scripted_policy(td)
				ctrl["Reflexive"][:, step] = get_clean_action(td_waction)

				trained_td_waction = trained_policy(t_td)
				ctrl["Trained"][:, step] = get_clean_action(trained_td_waction)

				# --- Ablation --- #
				# This could be made more compact but I prefer the extra readibilty
				if run_ablation:
					if vis_net is not None:
						with AblateModality(vis_net):
							td_novis_waction = trained_policy(td.copy())
							ctrl["Trained-NoVis"][:, step] = get_clean_action(td_novis_waction)

					if ppc_net is not None:
						with AblateModality(ppc_net):
							td_noppc_waction = trained_policy(td.copy())
							ctrl["Trained-NoPPC"][:, step] = get_clean_action(td_noppc_waction)

					if extra_input_module is not None:
						with AblateModality(extra_input_module):
							td_novel_waction = trained_policy(td.copy())
							ctrl["Trained-NoVel"][:, step] = get_clean_action(td_novel_waction)

				stepped_td = env.step(td_waction)

				td = torchrl.envs.step_mdp(stepped_td)

				step_bar.update()

	logging.info("Completed run")

	t = np.asarray(range(cfg.simulation.n_steps))

	colors = ["steelblue", "sandybrown"]

	for idx, (ax, act_idx) in enumerate(zip(axes.flatten(),  interesting_indexes)):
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
	
	del scripted_policy
	del trained_policy
	del env
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()