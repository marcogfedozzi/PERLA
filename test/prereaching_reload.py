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

import numpy as np
import math

from tensordict import TensorDict

import torchrl

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy

from babybotreprise.envs import MIMoToysEnv
from collections.abc import Mapping

import mujoco.viewer as mv
import mujoco

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

def wxyz_to_rot_mat(q):
	# q is shape [Batch, 4] in (w, x, y, z) format
	w, x, y, z = q[0], q[1], q[2], q[3]
	R = torch.stack([
			1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w),
			2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w),
			2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)
	], dim=0).reshape(3, 3)
	return R

def get_2d_from_camera_matrix(batch: TensorDict, eye: str, ray_scale: float, heading: torch.Tensor):
	#r_toy_pos, r_toy_quat = batch[("toy", "xpos")].to(dtype=torch.float32), batch[("toy", "xquat")].to(dtype=torch.float32) # toy pose in root_frame coordinates

	# Checking with target pos
	r_toy_pos, r_toy_quat = batch[("targets", "head", "xpos")].to(dtype=torch.float32), batch[("targets", "head", "xquat")].to(dtype=torch.float32) # toy pose in root_frame coordinates
	r_eye_pos, r_eye_quat = batch[("eef", eye+"_eye", "xpos")].to(dtype=torch.float32), batch[("eef", eye+"_eye", "xquat")].to(dtype=torch.float32) # eye pose in root_frame coordinates
	#r_head_pos, r_head_quat = batch[("eef", "head", "xpos")].to(dtype=torch.float32), batch[("eef", "head", "xquat")].to(dtype=torch.float32) # eye pose in root_frame coordinates
 

	r_toy_vector = r_toy_pos - r_eye_pos

	toy_distance = torch.linalg.norm(r_toy_vector, dim=-1, keepdim=True)

	r_toy_direction = r_toy_vector / (toy_distance + 1e-8)


	#r_eye_quat = cleanup_quat(r_eye_quat)
	valid_quat_map = torch.BoolTensor(torch.where(torch.linalg.norm(r_eye_quat, axis=0) > 1e-6, True, False))
	r_eye_quat[valid_quat_map.logical_not()] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=r_eye_quat.dtype)
	r_eye_quat = torch.nn.functional.normalize(r_eye_quat, p=2.0, dim=0)

	#r_eye_mat = torch.tensor(R.from_quat(me_utils.quat_wlast_b(r_eye_quat)).as_matrix(), dtype=torch.float32) # (N,3,3)
	
	# Replace your r_eye_mat line with:
	r_eye_mat = wxyz_to_rot_mat(r_eye_quat)

	r_heading = torch.matmul(r_eye_mat, heading.view(3, 1)) # (N,3) heading of the eye in root coordinates
	
	e_toy_direction = torch.matmul(r_eye_mat.T, r_toy_direction)

	cos_angle = (r_heading * r_toy_direction).sum(dim=-1) # scalar product (projection) between the heading and the toy direction

	#print(e_toy_vector[:, 0]/toy_distance, cos_angle)

	rad_angle = torch.acos(cos_angle.clamp(-1.0, 1.0)) # clamping just for extra safety?
	deg_angle = rad_angle * 180.0 / torch.pi

	imgs = batch["eye_"+eye]
	#imgs = batch["next", "eye_"+eye]
	H, W, _ = imgs.shape # H, W, C format for storing
	cx = W / 2.0
	cy = H / 2.0

	e_toy_vector = e_toy_direction*toy_distance

	e_toy_x = e_toy_vector[0]
	e_toy_y = e_toy_vector[1]
	e_toy_z = e_toy_vector[2]
	focal_length = ray_scale * H  

	cam_offset_body_frame = torch.tensor([0.02, 0.0, 0.0])

	e_toy_vector -= cam_offset_body_frame
	# 2. Convert from Body Frame (X-fwd, Y-left, Z-up) to Camera Frame (-Z fwd, X-right, Y-up)
	# This matrix is the exact mathematical inverse of MuJoCo's euler="90 -90 0"
	R_body_to_cam = torch.tensor([
		[ 0.0, -1.0,  0.0],  # Cam X (Right) = -Body Y (Left)
		[ 0.0,  0.0,  1.0],  # Cam Y (Up)    = +Body Z (Up)
		[-1.0,  0.0,  0.0]   # Cam Z (Back)  = -Body X (Forward)
	], dtype=torch.float32)

	# Apply the rotation
	# e_toy_vector is [Batch, 3, 1]. R is [3, 3].
	cam_toy_vector = torch.matmul(R_body_to_cam, e_toy_vector)

	# 3. Extract the new Camera-Frame coordinates
	# In Camera Frame: Z is depth (negative is forward), X is right, Y is up
	cam_x = cam_toy_vector[0] # Right
	cam_y = cam_toy_vector[1] # Up
	cam_z = cam_toy_vector[2] # Depth (Forward is negative!)

	# 4. Pinhole Projection
	# Only project if it's in front of the camera (Forward means cam_z < 0 in standard camera space)
	denom = torch.clip(-cam_z, min=1e-6) 

	# Pinhole equations for standard Camera Frame:
	# Pixel X goes right (+cam_x)
	# Pixel Y goes DOWN (-cam_y)
	x_end = cx + focal_length * (cam_x / denom)  
	y_end = cy - focal_length * (cam_y / denom)

	in_front = e_toy_x > 0.05
	in_frame_x = (x_end >= 0) & (x_end < W)
	in_frame_y = (y_end >= 0) & (y_end < H)

	if in_front and in_frame_x and in_frame_y:
		return x_end, y_end

	return None, None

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
	fovy = 60 # deg

	ray_scale = 0.5 / math.tan( math.radians(fovy)/2)
	
	heading = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32) # x axis forward
	FPS = round(1.0 / (5e-3 * scene_cfg.simulation.frame_skip))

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

	videopath = os.path.join("videos", scene_cfg.logging.name+"_mocap.mp4")
	
	out_video = None

	#with mv.launch_passive(env.model, env.data) as viewer:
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


	# 3. Disable Shadows and Reflections to kill the "Ghost Textures"
	rgb_viewer.vopt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 0

	for i in tqdm(range(scene_cfg.simulation.n_steps), desc="Simulation Progress", unit="step"):
		print("World coords target 3D policy0: ", policy.prereach_reflex.targets["head"].xpos)

		td_waction = policy(td) # here the action and the new targets are computed and added to the td
		print("World coords target 3D policy1: ", policy.prereach_reflex.targets["head"].xpos)

		stepped_td = env.step(td_waction)
		# For some reason the target pos gets updated here, even tho it should be updated inside the "step" of the policy
		print("World coords target 3D policy2: ", policy.prereach_reflex.targets["head"].xpos)

		if i > cfg.video.start_after:
			
			# Third POV
			img_out = env.render() # Check not None (render_mode=rgb_array)

			# First POV 
			img_eye = env.vision.get_cartesian_image(td[eye_name], eye_name).numpy()

			# Project 3D to 2D
			point_3d = policy.prereach_reflex.targets["head"].xpos
			#point_3d = env.toy_ctrl.toy_xpos
			if hasattr(point_3d, "detach"): # tensor or similar
				point_3d = point_3d.detach().cpu().numpy().squeeze()

			idx_2d = env.vision.get_2d_from_3d(point_3d, eye_name)

			h_out, w_out = img_out.shape[:2]
			h_eye, w_eye = img_eye.shape[:2]

			scale = h_out / h_eye
			new_w_eye = int(w_eye * scale)

			img_eye_resized = cv.resize(img_eye, (new_w_eye, h_out), interpolation=cv.INTER_NEAREST)

			px = int(idx_2d[0] * scale)
			py = int(idx_2d[1] * scale)

			cv.drawMarker(
				img_eye_resized,
				(px, py),
				color=(255, 0, 0),
				markerType=cv.MARKER_CROSS,
				markerSize=15,
				thickness=2
			)


			# Debug

			# Compare point_3d and the targets pose present in the batch
			print(f"World coords target 3D reflex: {point_3d}")

			r_tgt_pos = stepped_td[("targets", "head", "xpos")].to(dtype=torch.float32) # toy pose in root_frame coordinates
			r_tgt_xmat = stepped_td[("targets", "head", "xquat")].to(dtype=torch.float32) # toy pose in root_frame coordinates
			w_mimo_pos = torch.as_tensor(env.scene_data["mimo_pos"], dtype=torch.float32)
			w_mimo_quat = torch.as_tensor(env.scene_data["mimo_quat"], dtype=torch.float32)

			w_mimo_mat = wxyz_to_rot_mat(w_mimo_quat)

			w_tgt_pos = w_mimo_mat @ r_tgt_pos + w_mimo_pos
			

			print(f"World coords target 3D batch : {w_tgt_pos}")
			r_eye_pos 	= stepped_td[("eef", scene_cfg.simulation.dominant_eye+"_eye", "xpos")].to(dtype=torch.float32)
			r_eye_quat 	= stepped_td[("eef", scene_cfg.simulation.dominant_eye+"_eye", "xquat")].to(dtype=torch.float32)
			r_eye_mat 	= wxyz_to_rot_mat(r_eye_quat)

			w_eye_pos		= w_mimo_mat @ r_eye_pos + w_mimo_pos
			w_eye_mat 	= w_mimo_mat @ r_eye_mat


			camera_matrix = compute_camera_matrix(w_eye_pos, w_eye_mat, fovy, h_eye, w_eye)
			#px_cm, py_cm = get_2d_from_3d_local(w_tgt_pos, camera_matrix)
			px_cm, py_cm = get_2d_from_3d_local(point_3d, camera_matrix)

			print(idx_2d[0], px_cm)
			print(idx_2d[1], py_cm)

			#px_cm, py_cm  = get_2d_from_camera_matrix(stepped_td, scene_cfg.simulation.dominant_eye, ray_scale, heading)

			if px_cm is not None:

				#print(f"Camera matrix v direct ratio: {px_cm/px}, {py_cm/py}") # ratio not fixed, scale is not the issue

				px_cm = int(px_cm * scale)
				py_cm = int(py_cm * scale)
				
				cv.drawMarker(
					img_eye_resized,
					(px_cm, py_cm),
					color=(0, 0, 255),
					markerType=cv.MARKER_CROSS,
					markerSize=15,
					thickness=2
				)


			combined_img = cv.cvtColor(np.concatenate([img_out, img_eye_resized], axis=1), cv.COLOR_RGB2BGR)

			if out_video is None:
				fourcc = cv.VideoWriter_fourcc(*'mp4v')
				height, width = combined_img.shape[:2]
				out_video = cv.VideoWriter(videopath, fourcc, FPS, (width, height))
				logging.info(f"Starting to record video at {videopath}")

			out_video.write(combined_img)
		
		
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
	if out_video is not None:
		out_video.release()
		logging.info(f"Video recording {videopath} saved.")



if __name__ == "__main__":
	bbr.utils.register_resolvers()

	main()