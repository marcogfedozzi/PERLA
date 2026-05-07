import babybotreprise as bbr
import torch
import lightning.pytorch as pl
import os

import hydra
from hydra import compose, initialize
from omegaconf import DictConfig

from scipy.spatial.transform import Rotation as R
import mimoEnv.utils as me_utils
from tensordict import TensorDict

import logging
import matplotlib.pyplot as plt
import numpy as np
import math
import random

from torchrl.data import TensorDictReplayBuffer, SamplerWithoutReplacement

def plot_imgs(imgs, nrows, ncols, dirs, titles=None):
	try:
		n = min(nrows * ncols, imgs.shape[0])
		perm = torch.randperm(imgs.shape[0])[:n]
		#_, perm = torch.sort(titles, descending=True)[:n]
		imgs = imgs[perm]
		dirs = dirs[perm]
		titles = titles[perm]             

		if n > 0:
			fig, axes = plt.subplots(nrows, ncols, figsize=(20, 10))
			for i, ax in enumerate(axes.flatten()):
				ax.axis('off')
				if i < n:
					img = imgs[i].detach().cpu().numpy()
					# Convert (C,H,W) to (H,W,C) if needed
					if img.ndim == 3 and img.shape[0] in (1, 3):
						img = np.transpose(img, (1, 2, 0))
						if img.shape[2] == 1:
							img = img[:, :, 0]
					# Clip values to [0,1] if floats
					if img.dtype != np.uint8:
						img = np.clip(img, 0.0, 1.0)

					H = img.shape[0]
					W = img.shape[1]
					cx = W / 2.0
					cy = H / 2.0

					ax.imshow(img, cmap='gray' if img.ndim == 2 or (img.ndim == 3 and (img.shape[2] == 1)) else None)

					# Draw a red line from image center towards the camera-space direction
					# dirs expected as camera coords (x forward, y left, z up)
					d = dirs[i]
					# support both torch tensors and numpy arrays
					if isinstance(d, torch.Tensor):
						d = d.detach().cpu().numpy()
					# ensure length 3
					#ax.plot([cx, dirs[i,0]], [cy, dirs[i,1]], color='red', linewidth=2)
					px, py = round(d[0]), round(d[1])
					ax.plot(px, py, marker='*', color='red', linewidth=2)

					if titles is not None:
						t = titles[i]
						if isinstance(t, torch.Tensor):
							t = f"{t.item():.2f}"
						t = f"{t} [x{px}, y{py}]"
						ax.set_title(t, fontsize=10)
			plt.tight_layout()
			plt.show()
	except Exception as e:
		logging.warning(f"Could not plot images: {e}")

def wxyz_to_rot_mat(q):
	# q is shape [Batch, 4] in (w, x, y, z) format
	w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
	R = torch.stack([
			1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w),
			2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w),
			2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)
	], dim=1).reshape(-1, 3, 3)
	return R


def main():

	# TODO: change from datamodule to using replaybuffers and parsing all items

	#scene_dir = os.path.join(os.getcwd(), "data_local")
	#scene_name = "scenelpc_s313_w1_0_0_0_0_fpl_jps_npc_tpe_sp10_fs10_mpsit"
	scene_dir = os.path.join(os.getcwd(), "data")
	scene_name = "scenelpc_s100_w1_0_0_0_0_fpl_jpw_npc_tpe_sp1_fs100_mpsit" 

	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(scene_dir, scene_name)

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		cfg = compose(config_name="config")
	
	bbr.utils.set_logging(cfg.loglevel)


	eye = "left"

	camera_ref = False
	deg_threshold = 30
	fovy = 60 # deg
	
	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# sample only from one scene (for now)
	#datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, 
	#	shuffle_scenes=False, randomize_batch_order=False, train_size=1, val_size=1, test_size=1)
	

	dirpath = os.path.join(scene_dir, scene_name)
	buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, batch_size=10)
	
	buffer.load(dirpath)
	buffer._batch_size = 10
	buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))

	#datamodule.prepare_data()
	#datamodule.setup("fit")
	#print(datamodule.scene_names)

	heading = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32) # x axis forward

	nrows, ncols = 7, 14
	ray_scale = 0.5 / math.tan( math.radians(fovy)/2)

	# 1. test
	# Parse all images in the datamodule
	# for each one compute the angle from the eye
	# set a threshold angle, e.g. pi/6
	# if angle less then threshold, add image to list
	# plot the full list at the end (or the first N images if too long)

	visible, visible_dirs, visible_text = [], [], []
	#for idx, batch in enumerate(datamodule.train_dataloader()):
	nonvisible, nonvisible_dirs, nonvisible_text = [], [], []

	vis_checker = bbr.training.utils.ObjectVisibleChecker(fovy, deg_threshold, heading, 0.02, 64, 64)

	use_vis_checker = False

	for idx, batch in enumerate(buffer):

		if idx >= len(buffer):
			break
		batch: TensorDict
		batch = batch.reshape(-1)
		r_toy_pos, r_toy_quat = batch[("toy", "xpos")].to(dtype=torch.float32), batch[("toy", "xquat")].to(dtype=torch.float32) # toy pose in root_frame coordinates

		# Checking with target pos
		#r_toy_pos, r_toy_quat = batch[("targets", "head", "xpos")].to(dtype=torch.float32), batch[("targets", "head", "xquat")].to(dtype=torch.float32) # toy pose in root_frame coordinates
		r_eye_pos, r_eye_quat = batch[("eef", eye+"_eye", "xpos")].to(dtype=torch.float32), batch[("eef", eye+"_eye", "xquat")].to(dtype=torch.float32) # eye pose in root_frame coordinates

		if not use_vis_checker:
			r_toy_vector = r_toy_pos - r_eye_pos

			toy_distance = torch.linalg.norm(r_toy_vector, dim=-1, keepdim=True)

			r_toy_direction = r_toy_vector / (toy_distance + 1e-8)


			#r_eye_quat = cleanup_quat(r_eye_quat)
			valid_quat_map = torch.BoolTensor(torch.where(torch.linalg.norm(r_eye_quat, axis=1) > 1e-6, True, False))
			r_eye_quat[valid_quat_map.logical_not()] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=r_eye_quat.dtype)
			r_eye_quat = torch.nn.functional.normalize(r_eye_quat, p=2.0, dim=1)

			#r_eye_mat = torch.tensor(R.from_quat(me_utils.quat_wlast_b(r_eye_quat)).as_matrix(), dtype=torch.float32) # (N,3,3)
			
			# Replace your r_eye_mat line with:
			r_eye_mat = wxyz_to_rot_mat(r_eye_quat)

			r_heading = torch.bmm(r_eye_mat, heading.view(1, 3,1).expand(int(batch.batch_size[0]), 3, 1)).squeeze() # (N,3) heading of the eye in root coordinates
			
			e_toy_direction = torch.bmm(r_eye_mat.permute(0,2,1), r_toy_direction[..., None])

			cos_angle = (r_heading * r_toy_direction).sum(dim=-1) # scalar product (projection) between the heading and the toy direction

			#print(e_toy_vector[:, 0]/toy_distance, cos_angle)

			rad_angle = torch.acos(cos_angle.clamp(-1.0, 1.0)) # clamping just for extra safety?
			deg_angle = rad_angle * 180.0 / torch.pi

			imgs = batch["eye_"+eye]
			#imgs = batch["next", "eye_"+eye]
			_, H, W, _ = imgs.shape # B, H, W, C format for storing
			cx = W / 2.0
			cy = H / 2.0

			e_toy_vector = e_toy_direction*toy_distance[...,None]

			e_toy_x = e_toy_vector[:, 0]
			e_toy_y = e_toy_vector[:, 1]
			e_toy_z = e_toy_vector[:, 2]
			focal_length = ray_scale * H  


			cam_offset_body_frame = torch.tensor([0.02, 0.0, 0.0])
		
			if camera_ref:

				# 1. The e_toy_vector is currently in the Eye Body Frame.
				# We must also account for the camera's 2cm forward offset: pos="0.02 0 0"

				# [B, 3, 1] x [B, 1, 1] - [1, 3, 1]
				e_toy_vector -= cam_offset_body_frame.view(1, 3, 1)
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
				cam_x = cam_toy_vector[:, 0, 0] # Right
				cam_y = cam_toy_vector[:, 1, 0] # Up
				cam_z = cam_toy_vector[:, 2, 0] # Depth (Forward is negative!)

				
				#center_mask = (torch.abs(cam_y) < 0.01) & (torch.abs(cam_x) < 0.01)
				#if center_mask.any():
				#		print(f"Angle for physically centered object: {deg_angle[center_mask][0].item():.2f}")

				# 4. Pinhole Projection
				# Only project if it's in front of the camera (Forward means cam_z < 0 in standard camera space)
				denom = torch.clip(-cam_z, min=1e-6) 

				# Pinhole equations for standard Camera Frame:
				# Pixel X goes right (+cam_x)
				# Pixel Y goes DOWN (-cam_y)
				x_end = cx + focal_length * (cam_x / denom)  
				y_end = cy - focal_length * (cam_y / denom)
			else:
				denom = torch.clip(e_toy_x-cam_offset_body_frame[0], 1e-6)
				x_end = (cx - focal_length * (e_toy_y / denom)).squeeze()  # y goes left -> negative pixel x
				y_end = (cy - focal_length * (e_toy_z / denom)).squeeze()  # z goes up -> negative pixel y

			in_front = e_toy_x.squeeze() > 0.05
			in_frame_x = (x_end >= 0) & (x_end < W)
			in_frame_y = (y_end >= 0) & (y_end < H)


			#x_end = np.clip(x_end, 0, W-1)
			#y_end = np.clip(y_end, 0, H-1)

			dirs = torch.stack([x_end, y_end], dim=1).squeeze()
			#visible_toy_map = (in_front & in_frame_x & in_frame_y).squeeze()
			visible_toy_map = (deg_angle < deg_threshold) & in_front


			is_visible = visible_toy_map & valid_quat_map
			not_visible = visible_toy_map.logical_not() & valid_quat_map
			#not_valid = valid_quat_map.logical_not()
		
		else:
			vis_checker.target_pos = r_toy_pos
			vis_checker.eye_pos = r_eye_pos
			vis_checker.eye_quat = r_eye_quat

			vis_checker.compute_mask()
			
			is_visible = vis_checker.mask
			not_visible = is_visible.logical_not()
			#dirs = vis_checker.target_pos_2d
			dirs = (vis_checker.normalized_target_pos_2d +1) /2
			dirs = dirs*64
			deg_angle = vis_checker.projection_angle

		visible.append(imgs[is_visible])
		nonvisible.append(imgs[not_visible])
		
		visible_dirs.append(dirs[is_visible])
		nonvisible_dirs.append(dirs[not_visible])

		visible_text.append(deg_angle[is_visible])
		nonvisible_text.append(deg_angle[not_visible])
		#visible_text.append(toy_distance[is_visible].squeeze())
		#nonvisible_text.append(toy_distance[not_visible].squeeze())

	visible = torch.cat(visible)
	visible_dirs = torch.cat(visible_dirs)
	visible_text = torch.cat(visible_text)
	nonvisible = torch.cat(nonvisible)
	nonvisible_dirs = torch.cat(nonvisible_dirs)
	nonvisible_text = torch.cat(nonvisible_text)


	print(len(visible))
	print(len(nonvisible))

	#print(toy_distance[visible_toy_map.logical_and(valid_quat_map)])
	plot_imgs(visible, nrows, ncols, visible_dirs, visible_text) #e_toy_vector[is_visible])

	#print(toy_distance[visible_toy_map.logical_not().logical_and(valid_quat_map)])
	plot_imgs(nonvisible, nrows, ncols, nonvisible_dirs, nonvisible_text) # e_toy_vector[not_visible])

	#print(toy_distance[not_valid][:nrows*ncols])
	#plot_imgs(batch[not_valid]["eye_"+eye], nrows, ncols, e_toy_vector[not_valid])
	




if __name__ == "__main__":
	
	bbr.utils.register_resolvers()

	main()