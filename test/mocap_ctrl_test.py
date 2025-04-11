# make a new scene file with some mocap bodies
# when simulation start move the mocap bodies to the hands and head EEFs
# move the mocap around and see how MIMo moves
# how to obtain the ctrl before simulation steps?


import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import numpy as np
import torchrl
import torchrl.envs
import tensordict


import babybotreprise as bbr
from babybotreprise.envs import MIMoToysEnv
from babybotreprise.control.frames import ControllableFrame
from mimoEnv import utils as me_utils


@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="mocap_ctrl")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)


	body_names = ("head",) #, "left_hand", "right_hand")

	mocap_frames = {}
	init_poses = {}

	td: tensordict.TensorDict = env.rollout(cfg.simulation.n_pre_steps//2)[-1]

	for bn in body_names:

		mcn = bn+"_mocap"
		eqn = bn+"_ctrl"

		body_id = env.model.body(bn).id
		
		# Wrap the mocap in a Frame for easier management and position it on its controlled object
		mocap_frames[mcn] = ControllableFrame(env, mcn)

		mocap_frames[mcn].xpos = env.data.xpos[body_id]
		mocap_frames[mcn].xmat = env.data.xmat[body_id]

		init_poses[mcn] = env.data.xpos[body_id].copy()


	env.step(td)
	
	for bn in body_names:

		eq_id = env.model.eq(eqn).id
		env.model.eq_obj2id[eq_id] = body_id

		# Activate the constraint (and therefore the control)	
		env.model.eq_obj2id[eq_id] = body_id
		env.model.eq_active[eq_id] = 1

	goal = me_utils.body_pos_to_world(env.data, np.asarray([0.3, 0, 0.1]), env.model.body("mimo_location").id)
	

	for i in range(cfg.simulation.n_steps):

		alpha = i / cfg.simulation.n_steps
		#
		#for mcn, frame in mocap_frames.items():
		#	frame.xpos = alpha*goal + (1-alpha)*init_poses[mcn]

		ctrl = env.data.ctrl

		td.set("action", np.zeros_like(ctrl))

		print(ctrl)
		print(env.data.qfrc_smooth)
		print(env.data.actuator_force)
		print(env.data.qfrc_applied)
		print("############")

		stepped_td = env.step(td)

		td = torchrl.envs.step_mdp(stepped_td)
		env.render()

	  
	


if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()