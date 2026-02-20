# This is a script for the simple visualization of the simulation, without data collection,
# to ease with the quick checking of the environment setup or other similar tasks.

import hydra
from omegaconf import DictConfig

import numpy as np

import babybotreprise as bbr
from babybotreprise.envs import MIMoToysEnv

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="dataset_cnlzd_lpc")
def main(cfg: DictConfig):
	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)
	#print(env.proprioception.joint_names, len(env.proprioception.joint_names))
	#print(env.proprioception.joint_ids, len(env.proprioception.joint_ids))
	#print(env.proprioception.joint_qpos.flatten(), len(env.proprioception.joint_qpos))

	indexes = []
	torque_indexes = []
	act_indexes = []

	print(env.proprioception.sensor_addrs, len(env.proprioception.sensor_addrs))

	print("###########")

	for i, n in enumerate(env.proprioception.joint_names):
		if "head" in n or "eye" in n:
			print(n)
			indexes.append(i)
	for i, n in enumerate(env.proprioception.sensor_names["torque"]):
		if "head" in n or "eye" in n or "neck" in n	:
			print(f"Torque {i}: {n}")
			torque_indexes += list(env.proprioception.sensor_addrs[i])
			# no, these are the indexes of the sensors, I actually want to find the  indexes of the _data_
			# returned by the sensors (as each can be multidimensional)

	for i in range(env.model.nu):
		n = env.model.actuator(i).name
		if "head" in n or "eye" in n:
			print(f"Actuator {i}: {n}")
			act_indexes.append(i)
		
	# qpos, qvel and limits are aligned with joints
	# torques not necessary, as the sensors can be placed anywhere, must be retrieved by name
	print(env.model.nu)
	print(indexes)
	print(torque_indexes)
	print(act_indexes)

	print("--------")

	for sensor_type, sensor_names in env.proprioception.sensor_names.items():
		if sensor_type in ['qpos', 'qvel', 'limit']:
			print(f"{sensor_type}:", np.array(sensor_names)[indexes])
		elif sensor_type == 'torque':
			print(f"{sensor_type}:", np.array(sensor_names)[torque_indexes])
		else:
			print(f"{sensor_type}:", sensor_names)
		print("--------")
	
	print("--------")

	return

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()
