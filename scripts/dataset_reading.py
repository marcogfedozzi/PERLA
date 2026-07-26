"""Plots the images collected in a trajectory, given the path to its storage."""

import babybotreprise as bbr

import torch
import os
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import cv2 as cv

from hydra import compose, initialize
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from mimoVision.vision import LogPolarVision

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
import hydra

import tqdm

from functools import partial
from babybotreprise.utils import get_scene_name
from omegaconf import DictConfig
import logging

def unwrap_lp(img, eye, vision_params=None):
	img = img.squeeze().numpy()
	vp = vision_params[eye]
	img = cv.warpPolar(img,
						maxRadius=vp["maxRadius"],
						dsize=(vp["width"], vp["height"]),
						center=(vp["width"] / 2, vp["height"] / 2),
						flags=cv.WARP_POLAR_LOG + cv.WARP_INVERSE_MAP + cv.WARP_FILL_OUTLIERS
					)
	return img


# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions


@hydra.main(version_base="1.3.2", config_path="./config", config_name="dataset_read")
def main(cfg: DictConfig):
	file_dir = os.path.dirname(os.path.abspath(__file__))

	if "scene_name" in cfg and cfg.scene_name is not None:
		scene_name = [cfg.scene_name]
		save_name = cfg.scene_name
	else:
		scene_name, save_name = get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))

	print(len(scene_name))

	dirpath = os.path.join(file_dir, "..",  cfg.datadir)

	scenepath = os.path.join(dirpath, scene_name[0])

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with initialize(version_base="1.3.2", config_path=os.path.relpath(scenepath, file_dir), job_name="config"):
		cfg_env = compose(config_name="config")

	
	assert os.path.exists(scenepath), f"Directory {scenepath} does not exist"

	# aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

	# Load using the same replay buffer used for dumping

	buffer: ReplayBuffer = hydra.utils.instantiate(cfg_env.buffer, batch_size=1)

	is_tmpdir = False

	if os.path.ismount(dirpath) and cfg.download_nonlocal:
		import tempfile, shutil

		remote_scenepath = scenepath

		is_tmpdir = True

		tmp_scenepath = tempfile.mkdtemp()
		tmp_scenepath = os.path.join(tmp_scenepath, scene_name[0])
		logging.info(f"Creating temporary directory {tmp_scenepath} to store downloaded data")

		shutil.copytree(remote_scenepath, tmp_scenepath)
		logging.info("Data correctly stored in temporary folder")
		scenepath = tmp_scenepath


	logging.info(f"Loading from {scenepath}")
	buffer.load(scenepath)

	buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))
	buffer._batch_size = cfg.plot_params.step

	print(f"Buffer size: {len(buffer)}")

	is_lp = "eye_left_lp" in buffer[0].keys() and "eye_right_lp" in buffer[0].keys()

	# Create a figure and axes
	fig, axes = plt.subplots(2, 2 if is_lp else 1)
	fig.suptitle("Frame 0")

	axes_lp = axes[0] if is_lp else None
	axes_cart = axes[1] if is_lp else axes

	func = partial(unwrap_lp, vision_params=dict(cfg_env.env.env.vision_params)) if cfg_env.env.env.vision_class==LogPolarVision else lambda x: x

	# Initialize the two image plots
	imgs = [[None, None], [None, None]]
	if is_lp:
		for i, eye in enumerate(("eye_left_lp", "eye_right_lp")):
			imgs[0][i] = axes_lp[i].imshow(unwrap_lp(buffer[eye][0], eye, cfg_env.env.env.vision_params))


	for i, eye in enumerate(("eye_left", "eye_right")):
		imgs[1][i] = axes_cart[i].imshow(buffer[eye][0].numpy())



	for ax in axes.flatten():
		ax.set_xticks([])
		ax.set_yticks([])

	fig.tight_layout()

	pbar = tqdm.tqdm(total=len(buffer), desc="Processing frames")

	def update(frame):
		idx, batch = frame
		pbar.update(buffer._batch_size)
		if is_lp:
			for i, eye in enumerate(("eye_left_lp", "eye_right_lp")):
				imgs[0][i].set_array(unwrap_lp(batch[eye][0], eye, cfg_env.env.env.vision_params))

		for i, eye in enumerate(("eye_left", "eye_right")):
			imgs[1][i].set_array(batch[eye][0].numpy())


		fig.suptitle(f"Frame {idx*buffer._batch_size}")
		return imgs
	

	
	os.makedirs(cfg.video.path, exist_ok=True)
	ani = FuncAnimation(fig, update, frames=enumerate(buffer), interval=5*cfg.scene_params.fs*buffer._batch_size, cache_frame_data=False)
	ani.save(os.path.join(cfg.video.path, "eyes_"+save_name+".gif"), writer=cfg.video.writer) #, fps=200//(buffer._batch_size*cfg.scene_params.fs*10))

	logging.info(f"Video saved to {os.path.join(cfg.video.path, 'eyes_'+save_name+'.gif')}")

	if is_tmpdir:
		try:
			shutil.rmtree(tmp_scenepath)
			logging.info(f"Temporary directory at {tmp_scenepath} removed.")
		except Exception as e:
			logging.warning(f"Failed to remote temporary directory at {tmp_scenepath}: {e}")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()