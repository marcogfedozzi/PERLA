import torch
import tensordict
import torchrl
import argparse
import hydra
import os

import torchrl.collectors
import torchrl.data
import babybotreprise as bbr
from omegaconf import DictConfig
import logging


def check(scene_path, cfg):
	 
	expected_entries	= cfg.expected_entries
	expected_keys       = cfg.expected_keys

	for ee in expected_entries:
		if not os.path.exists(os.path.join(scene_path, ee)):
			logging.error(f"Missing entry {ee} in {scene_path}")
			
			return False
		
	file_dir = os.path.dirname(os.path.abspath(__file__))
	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with hydra.initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		try:
			cfg_scene = hydra.compose(config_name="config")
		except hydra.errors.MissingConfigException as e:
			logging.error(f"No config file found for {scene_path}")
			raise e
	buffer: torchrl.data.ReplayBuffer = hydra.utils.instantiate(cfg_scene.buffer)

	expected_length = cfg_scene.collector.total_frames
	buffer.load(scene_path)

	if len(buffer) != expected_length:
		logging.error(f"Buffer length {len(buffer)} does not match expected length {expected_length} in {scene_path}")
		return False
	
	try:
		td = buffer.sample()
	except Exception as e:
		logging.error(f"Error sampling from buffer in {scene_path}: {e}")
		return False
	
	for ek in expected_keys:
		if ek not in td.keys():
			logging.error(f"Missing key {ek} in {scene_path}")
			return False
		
	if len(buffer) != cfg_scene.simulation.n_steps:
		logging.error(f"Buffer length {len(buffer)} does not match expected length {cfg_scene.simulation.n_steps} in {scene_path}")
		return False

	return True


@hydra.main(version_base="1.3.2", config_path="./config", config_name="dataset_sanity_check")
def main(cfg: DictConfig):
	err_list = []

	#scene_list = sorted(filter(lambda x: os.path.isdir(os.path.join(ds_path, x)), os.listdir(ds_path)))


	scene_list, pattern = bbr.utils.get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))
	logging.info(f"Found {len(scene_list)} scenes in {cfg.datadir} matching pattern {pattern}")


	for scene in scene_list:
		scene_path = os.path.join(cfg.datadir, scene)
		logging.info(f"Checking scene {scene_path}")

		ok = check(scene_path, cfg)
		
		if not ok:
			logging.error(f"Scene {scene_path} failed the sanity check")
			err_list.append(scene_path)
	
	logging.info(f"Sanity check completed. {len(err_list)} scenes failed the check.")

	logging.info(f"#############\n{err_list}\n#############")


if __name__ == "__main__":
	bbr.utils.register_resolvers()  

	main()