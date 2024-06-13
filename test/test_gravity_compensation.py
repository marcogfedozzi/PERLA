import os

import gymnasium as gym
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoEnv.envs.dummy import MIMoDummyEnv
import mimoEnv.utils as env_utils

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "selfbody_scene.xml")

def main():
	env: MIMoDummyEnv = gym.make(
		"MIMoSelfBody-v0", model_path=SELFBODY_XML, 
		vision_params=DEFAULT_VISION_PARAMS, 
		proprio_params={'components': ['torque',]},
		render_mode="human")

	_ = env.reset()
	
	n_steps = 5000

	actuated_dofs = []

	for i in env.mimo_actuators:
		joint_id = env.model.actuator(i).trnid[0]
		actuated_dofs.append(env.model.joint(joint_id).dofadr[0])

	for _ in range(n_steps):

		ctrl = env.data.qfrc_bias[actuated_dofs]  / env.model.actuator_gear[env.mimo_actuators, 0] 

		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()
	

if __name__ == "__main__":
	main()