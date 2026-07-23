"""
An utility to recreate the scene from a previous run, ideally identical to the original one, for investigative purposes.
"""
import os

import hydra
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf, open_dict
import random
import torch
import os
import logging
import torchrl.envs
from tqdm import tqdm
import cv2 as cv
from numpy.typing import NDArray

import numpy as np
import math

from tensordict import TensorDict

import torchrl

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy

from babybotreprise.envs import MIMoToysEnv
from collections.abc import Mapping
from babybotreprise.training.utils import ObjectVisibleChecker
from babybotreprise.visualizers import EnvRenderer

import matplotlib.pyplot as plt
from functools import partial

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

def angle_distance(P: NDArray, Q: NDArray):
	"""
	Return the angle distance (in rad) between rotation matrices P and Q.
	
	See: http://www.boris-belousov.net/2016/12/01/quat-dist/
	"""

	R = P @ Q.T
	theta = np.arccos(np.clip((np.trace(R) - 1)/2, -1.0, 1.0))

	return theta

def wxyz_to_rot_mat(q):
	# q is shape [Batch, 4] in (w, x, y, z) format
	w, x, y, z = q[0], q[1], q[2], q[3]
	R = np.array([
			[1 - 2*(y**2 + z**2), 2*(x*y - z*w),     	2*(x*z + y*w)		],
			[2*(x*y + z*w),       1 - 2*(x**2 + z**2), 	2*(y*z - x*w)		],
			[2*(x*z - y*w),       2*(y*z + x*w),       	1 - 2*(x**2 + y**2)	]
		])
	
	return R

def nested_update(d, u):
		for k, v in u.items():
				if isinstance(v, Mapping):
						d[k] = nested_update(d.get(k, {}), v)
				else:
						d[k] = v
		return d

def get_2d_from_3d_local(point: np.typing.NDArray, camera_matrix: np.typing.NDArray):

	point_homogeneus = np.ones(4, dtype=np.float64)
	point_homogeneus[:3] = point

	xs, ys, s = camera_matrix @ point_homogeneus
	x = xs / s
	y = ys / s
	
	return np.array([round(x), round(y)], dtype=np.int32)
    
def compute_camera_matrix(pos, rot_mat, fov, h, w):
	"""Returns the 3x4 camera matrix."""
	# FROM: https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb#scrollTo=sDYwClpxaxab
	# If the camera is a 'free' camera, we get its position and orientation
	# from the scene data structure. Note: we call `self.update()` in order to
	# ensure that the contents of `scene.camera` are correct.
	
	if hasattr(pos, "detach"): # tensor or similar
		pos = pos.detach().cpu().numpy().squeeze()

	if hasattr(rot_mat, "detach"): # tensor or similar
		rot_mat = rot_mat.detach().cpu().numpy().squeeze()

	rot = rot_mat.T

	# Translation matrix (4x4).
	translation = np.eye(4)
	translation[0:3, 3] = -pos

	# Rotation matrix (4x4).
	rotation = np.eye(4)
	rotation[0:3, 0:3] = rot

	# Focal transformation matrix (3x4).
	focal_scaling = (1./np.tan(np.deg2rad(fov)/2)) * h / 2.0
	focal = np.diag([-focal_scaling, focal_scaling, 1.0, 0])[0:3, :]

	# Image matrix (3x3).
	image = np.eye(3)
	image[0, 2] = w  / 2.0
	image[1, 2] = h  / 2.0
	return image @ focal @ rotation @ translation

def are_pixels_valid(x, y, w, h):
	return 0 <= x < w and 0 <= y < h

IMG_H, IMG_W = 64, 64

@hydra.main(version_base="1.3.2", config_path="./config", config_name="prereach")
def main(cfg: DictConfig):

	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(cfg.scene_dir, cfg.scene_name)

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		scene_cfg = compose(config_name="config")

	# Update the original scene with parameters from the current config
	if cfg.scene_overwrite is not None:
		with open_dict(scene_cfg):
			nested_update(scene_cfg, cfg.scene_overwrite)

	bbr.utils.set_logging(scene_cfg.loglevel)

	np.random.seed(scene_cfg.simulation.seed)
	torch.manual_seed(scene_cfg.simulation.seed)
	random.seed(scene_cfg.simulation.seed)

	# -- Environment -- #
	#fovy = 60 # deg
	#FPS = round(1.0 / (5e-3 * scene_cfg.simulation.frame_skip))

	vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
				heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
				img_h = IMG_H, img_w = IMG_W
			)

	env: MIMoToysEnv = bbr.utils.make_env(scene_cfg)
	logging.info("Env created")
	#return

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(scene_cfg, env)
	logging.info("Policy created")

	# -- Init Env -- #

	if scene_cfg.simulation.n_pre_steps > 0:
		with env.set_toy_control(False):
			td: TensorDict = env.rollout(scene_cfg.simulation.n_pre_steps)
		
		td = td[-1]
	
	else:
		td: TensorDict = env.reset()
	logging.info("TD initialized")

	if not env.mujoco_renderer._viewers.get("rgb_array"):
		env.mujoco_renderer.render(render_mode="rgb_array")

	rgb_viewer = env.mujoco_renderer._viewers["rgb_array"]

	eye_name = "eye_" + scene_cfg.simulation.dominant_eye

	#env: MIMoCustomEnv

	logging.info("Starting simulation...")

	print(f"{scene_cfg.simulation.n_steps=}")

	# Set visualization options

	print(f"###\nNum groups: {len(rgb_viewer.vopt.geomgroup)}\n###")
	
	#target_visibility = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
	target_visibility = np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8)

	rgb_viewer.vopt.geomgroup[:] = target_visibility
	rgb_viewer.vopt.sitegroup[:] = target_visibility
	rgb_viewer.vopt.jointgroup[:] = target_visibility
	rgb_viewer.vopt.tendongroup[:] = target_visibility
	rgb_viewer.vopt.actuatorgroup[:] = target_visibility
	rgb_viewer.vopt.skingroup[:] = target_visibility


	# rgb_viewer.vopt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 0

	dists_2d = []
	dists_3d = []
	dists_anglecam = []

	seen_pts = 0

	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=scene_cfg.logging.name,
		frame_skip=scene_cfg.simulation.frame_skip, dominant_eye=scene_cfg.simulation.dominant_eye,
		img_eye_func=partial(cv.drawMarker,
						color=(255, 0, 0),
						markerType=cv.MARKER_CROSS,
						markerSize=15,
						thickness=2
					)
	)

	with EnvRenderer(**renderer_kwargs) as renderer:
		for i in tqdm(range(scene_cfg.simulation.n_steps), desc="Simulation Progress", unit="step"):

			td_waction = policy(td) # here the action and the new targets are computed and added to the td

			if i > cfg.video.start_after:
				
				# Third POV
				# img_out = env.render() # Check not None (render_mode=rgb_array)

				# First POV 
				# img_eye = env.vision.get_cartesian_image(td[eye_name].detach().cpu().numpy().squeeze(), eye_name)#.numpy()

				# Project 3D to 2D
				#point_3d = policy.prereach_reflex.targets["head"].xpos
				#point_3d = env.toy_ctrl.toy_xpos
#
				#if hasattr(point_3d, "detach"): # tensor or similar
				#	point_3d = point_3d.detach().cpu().numpy().squeeze()

				#idx_2d = env.vision.get_2d_from_3d(point_3d, eye_name)

				# -- Toy Pos 2D -- #
				vis_checker.reset()

				toy_3d_pos 	= td_waction["toy", "xpos"]
				eye_pos 	= td_waction["eef", "left_eye", "xpos"]
				eye_quat 	= td_waction["eef", "left_eye", "xquat"]

				#print(eye_quat.unsqueeze(0))

				vis_checker.target_pos 	= toy_3d_pos.unsqueeze(0)
				vis_checker.eye_pos 	= eye_pos.unsqueeze(0)
				vis_checker.eye_quat 	= eye_quat.unsqueeze(0)

				vis_checker.compute_plane_projection()

				toy_2d_pos = vis_checker.target_pos_2d.squeeze().to(dtype=torch.int32).tolist()

				vis_checker.compute_mask()
				#h_out, w_out = img_out.shape[:2]
				#h_eye, w_eye = img_eye.shape[:2]
#
				#scale = h_out / h_eye
				#new_w_eye = int(w_eye * scale)
#
				#img_eye_resized = cv.resize(img_eye, (new_w_eye, h_out), interpolation=cv.INTER_NEAREST)
				#is_point_visible = vis_checker.mask.squeeze()
				is_point_visible = toy_2d_pos[0] > IMG_W and toy_2d_pos[1] > IMG_H
				renderer.render(td_waction, img_eye_func_kwargs=dict(position=toy_2d_pos if is_point_visible else None))
				#renderer.render(td_waction, img_eye_func_kwargs=dict(position=toy_2d_pos))
				
				#seen_pts += 1
				#px = int(toy_2d_pos[0] * scale)
				#py = int(toy_2d_pos[1] * scale)
#
				#cv.drawMarker(
				#	img_eye_resized,
				#	(px, py),
				#	color=(255, 0, 0),
				#	markerType=cv.MARKER_CROSS,
				#	markerSize=15,
				#	thickness=2
				#)

				# Compare point_3d and the targets pose present in the batch

				#r_tgt_pos = td_waction[("targets", "head", "xpos")].detach().cpu().numpy() # toy pose in root_frame coordinates
				#r_tgt_quat = td_waction[("targets", "head", "xquat")].detach().cpu().numpy() # toy pose in root_frame coordinates
				#r_tgt_pos = td_waction[("toy", "xpos")].detach().cpu().numpy() # toy pose in root_frame coordinates
				#r_tgt_quat = td_waction[("toy", "xquat")].detach().cpu().numpy() # toy pose in root_frame coordinates
				#w_mimo_pos = env.scene_data["mimo_pos"]
				#w_mimo_quat = env.scene_data["mimo_quat"]
	#
	#
	#
				#w_mimo_mat = wxyz_to_rot_mat(w_mimo_quat)
	#
				#w_tgt_pos = w_mimo_mat @ r_tgt_pos + w_mimo_pos
	#
				#dists_3d.append(np.linalg.norm(point_3d-w_tgt_pos))
				#
				##print(f"World coords target 3D batch : {w_tgt_pos}")
				#r_eye_pos 	= td_waction[("eef", scene_cfg.simulation.dominant_eye+"_eye", "xpos")].detach().cpu().numpy()
				#r_eye_quat 	= td_waction[("eef", scene_cfg.simulation.dominant_eye+"_eye", "xquat")].detach().cpu().numpy()
				#r_eye_mat 	= wxyz_to_rot_mat(r_eye_quat)
	#
				## w_mimo_mat := how mimo root is rotated wrt world, aka w_R_r (rotate from w to r)
				## r_eye_mat := how eye is rotated wrt root, aka r_R_e
				## w_eye_mat : = how eye is rotated wrt the world, aka w_R_e := w_R_r r_R_e
	#
				#w_eye_pos	= w_mimo_mat @ r_eye_pos + w_mimo_pos
				#w_eye_mat 	= w_mimo_mat @ r_eye_mat
				##w_eye_mat = env.eefs[scene_cfg.simulation.dominant_eye+"_eye"].xmat
	#
				#e_cam_pos = np.array([0.02, 0, 0]) # camera pose in the eye frame
				##w_cam_pos = me_utils.body_pos_to_world(env.data, e_cam_pos, me_utils.get_body_id(env.model, body_name=scene_cfg.simulation.dominant_eye+"_eye")) # works, great
				#
				## camera is in eye coordinate frame
				## 1. rotate offset vector in world coords
				## 2. add this vector to the eye world coordinates
	#
				#w_cam_offset = w_eye_mat @ e_cam_pos 
				#w_cam_pos = w_cam_offset + w_eye_pos
	#
				## note that camera is rotated [90 -90 0] wrt the eye frame
				## x = -z, y = -x, z = y
				#e_cam_mat = np.array([
				#	[0,  0, -1],
				#	[-1, 0,  0],
				#	[0,  1,  0]			
				#])
				#w_cam_mat = w_eye_mat @ e_cam_mat 
	#
				#w_direct_cam_mat = env.data.cam_xmat[env.model.camera('eye_'+scene_cfg.simulation.dominant_eye).id].reshape(3,3)
	#
				#dists_anglecam.append(abs(angle_distance(w_cam_mat, w_direct_cam_mat)))
	#
				#camera_matrix = compute_camera_matrix(w_cam_pos, w_cam_mat, fovy, h_eye, w_eye)
				#idx_2d_cm = get_2d_from_3d_local(w_tgt_pos, camera_matrix)
	#
				##print(idx_2d_cm)
	#
				#if are_pixels_valid(idx_2d_cm[0], idx_2d_cm[1], w_eye, h_eye):
	#
				#	if are_pixels_valid(idx_2d[0], idx_2d[1], w_eye, h_eye):
				#		dists_2d.append(math.sqrt((idx_2d[0]-idx_2d_cm[0])**2 + (idx_2d[1]-idx_2d_cm[1])**2))
	#
				#	px_cm = int(idx_2d_cm[0] * scale)
				#	py_cm = int(idx_2d_cm[1] * scale)
				#	
				#	cv.drawMarker(
				#		img_eye_resized,
				#		(px_cm, py_cm),
				#		color=(0, 0, 255),
				#		markerType=cv.MARKER_CROSS,
				#		markerSize=15,
				#		thickness=2
				#	)

				#combined_img = cv.cvtColor(np.concatenate([img_out, img_eye_resized], axis=1), cv.COLOR_RGB2BGR)
#
				#if out_video is None:
				#	fourcc = cv.VideoWriter_fourcc(*'mp4v')
				#	height, width = combined_img.shape[:2]
				#	out_video = cv.VideoWriter(videopath, fourcc, FPS, (width, height))
				#	logging.info(f"Starting to record video at {videopath}")
#
				#out_video.write(combined_img)


			stepped_td = env.step(td_waction)
			
			if stepped_td["next", "truncated"]:
				td = env.reset()
				with env.set_toy_control(False):
					td = env.rollout(scene_cfg.simulation.n_pre_steps)[-1]
				
				policy.prereach_reflex._scheduler.reset()
			else:
				td = torchrl.envs.step_mdp(stepped_td)
			
			if i >= cfg.video.start_after + cfg.video.record_for:
				logging.info("Reached max recording len, exiting")
				break

			if td["done"]:
				logging.info("Simulation ended, exiting")
				break
		
	# Release the VideoWriter object
	#if out_video is not None:
	#	out_video.release()
	#	logging.info(f"Video recording {videopath} saved.")
#
	if cfg.plot:
		
		dists_2d = np.array(dists_2d)
		print(f"Pixels")
		print(f"In frame {len(dists_2d)}/{seen_pts} ({len(dists_2d)/seen_pts})")
		if len(dists_2d) > 0:
			print(f"Max distance: {dists_2d.max()}")
			print(f"Mean distance: {dists_2d.mean()}")
			print(f"Std distance: {dists_2d.std()}")

		print(f"3D position")
		dists_3d = np.array(dists_3d)
		print(f"Max distance: {dists_3d.max()}")
		print(f"Mean distance: {dists_3d.mean()}")
		print(f"Std distance: {dists_3d.std()}")

		print(f"Camera angle")
		dists_anglecam = np.array(dists_anglecam)
		print(f"Max distance: {dists_anglecam.max()}")
		print(f"Mean distance: {dists_anglecam.mean()}")
		print(f"Std distance: {dists_anglecam.std()}")

		fig, ax = plt.subplots(1, 3, figsize=(24, 8))

		ax[0].hist(dists_2d, bins=10, range=[0, math.sqrt(IMG_H**2+IMG_W**2)])
		ax[1].hist(dists_3d, bins=10, range=[0, 1])
		ax[2].hist(dists_anglecam, bins=10, range=[0, math.pi])

		ax[0].set_title("2D distance")
		ax[1].set_title("3D distance")
		ax[2].set_title("Camera angle distance")

		plt.show()

if __name__ == "__main__":
	bbr.utils.register_resolvers()

	main()