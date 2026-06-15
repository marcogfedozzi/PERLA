import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
import numpy as np
import babybotreprise as bbr
import hydra
from omegaconf import DictConfig, open_dict, OmegaConf
import omegaconf
import lightning as pl
import os
from collections import OrderedDict
from tensordict import TensorDict
from babybotreprise.training.utils import ObjectVisibleChecker
from typing import Dict
from numpy.typing import NDArray

class RegressionCAM:
	"""
	Extracts Grad-CAM activation maps for continuous regression tasks.
	"""
	def __init__(self, model, target_layer):
		self.model = model
		self.target_layer = target_layer
		self.feature_maps = None
		self.gradients = None
		
		# Register hooks to intercept the forward and backward passes
		self.target_layer.register_forward_hook(self.save_feature_maps)
		self.target_layer.register_full_backward_hook(self.save_gradients)
		
	def save_feature_maps(self, module, input, output):
		self.feature_maps = output.detach()
		
	def save_gradients(self, module, grad_input, grad_output):
		self.gradients = grad_output[0].detach()
		
	def generate(self, batch_tensor_dict, coordinate_idx=0):
		"""
		coordinate_idx: 0 for X-axis, 1 for Y-axis
		"""
		self.model.zero_grad()
		
		# 1. Forward pass
		output_td = self.model(batch_tensor_dict) 
		predictions = output_td["output", "toy", "pos2d"] # Shape: [Batch, 2]
		
		# 2. Target the specific coordinate (e.g., X)
		# We sum across the batch to get gradients for all images simultaneously
		score = predictions[:, coordinate_idx].sum()
		
		# 3. Backward pass to calculate gradients
		score.backward(retain_graph=True)
		
		# 4. Calculate channel weights (Global Average Pooling of gradients)
		# Shape:[Batch, Channels, 1, 1]
		weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
		
		# 5. Weighted combination of feature maps
		# Shape:[Batch, 1, H_feat, W_feat]
		cam = torch.sum(weights * self.feature_maps, dim=1, keepdim=True)
		
		# 6. ReLU to keep only positive influences on the coordinate
		cam = F.relu(cam)
		
		# Normalize between 0 and 1 for each image in the batch
		B = cam.shape[0]
		cam = cam.view(B, -1)
		cam = cam - cam.min(dim=1, keepdim=True)[0]
		cam = cam / (cam.max(dim=1, keepdim=True)[0] + 1e-8)
		cam = cam.view(B, 1, self.feature_maps.shape[2], self.feature_maps.shape[3])
		
		return cam
	

def convert_keylist_tuple(key_list):
	return [convert_key_tuple(v) for v in key_list]
	
def convert_key_tuple(maybe_key_list):
	return "${{tuple:{}}}".format(", ".join(map(str, maybe_key_list))) if not isinstance(maybe_key_list, str) else maybe_key_list
	

def get_attention_density_at_point(cam_heatmap, target_x, target_y, radius=6):
	"""
	Calculates the proportion of total CAM activation that falls within 
	a circular radius around a target (x,y) coordinate.
	
	Args:
		cam_heatmap: 2D numpy array [H, W] normalized between 0 and 1.
		target_x, target_y: The projected 2D coordinates of the hand/end-effector.
		radius: Size of the neighborhood in pixels.
		
	Returns:
		float: The fraction of total attention focused on this region.
	"""
	H, W = cam_heatmap.shape
	
	# 1. Create a spatial grid
	Y, X = np.ogrid[:H, :W]
	# 2. Calculate squared distance from the target point for all pixels
	dist_sq = (X - target_x)**2 + (Y - target_y)**2
	
	# 3. Create a boolean mask for the circular neighborhood around the hand
	mask = dist_sq <= radius**2
	
	# 4. Calculate the density (Activation in circle / Total activation)
	activation_in_region = np.sum(cam_heatmap[mask])
	#print(activation_in_region)
	total_activation = np.sum(cam_heatmap)
	
	if total_activation == 0:
		return 0.0
		
	return float(activation_in_region / total_activation)


def plot_heatmap(imgs, heatmaps, axes, pos2d=None, hand_pos2d=None, num_imgs=7, title=""):
	for i in range(num_imgs):
		# Original image
		img = np.transpose(imgs[i], (1, 2, 0))
		img = np.clip(img, 0, 1)
		
		# Heatmap
		hm = heatmaps[i, 0]
		# Resize heatmap to match image dimensions (e.g., 64x64)
		hm_resized = cv2.resize(hm, (img.shape[1], img.shape[0]))
		
		# Apply colormap
		hm_colored = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
		hm_colored = np.float32(hm_colored) / 255.0
		
		# Overlay
		overlay = 0.5 * img + 0.5 * hm_colored

		if pos2d is not None:
			px, py = (pos2d[i] + 1) / 2
			px = round(px*img.shape[1])
			py = round(py*img.shape[0])

			axes[0,i].plot(px, py, marker="*", color="r", linewidth=2)
			axes[1,i].plot(px, py, marker="*", color="w", linewidth=2)

		if hand_pos2d is not None:
			hx, hy = (hand_pos2d[i] + 1) / 2
			hx = round(hx*img.shape[1])
			hy = round(hy*img.shape[0])
			axes[0,i].plot(hx, hy, marker="+", color="r", linewidth=2)
			axes[1,i].plot(hx, hy, marker="+", color="r", linewidth=2)

			radius = 20
			attn = get_attention_density_at_point(hm_resized, hx, hy, radius=radius)
			circle = plt.Circle((hx, hy), radius, color='w', fill=False, linewidth=2)
			axes[1, i].add_patch(circle)
			axes[1, i].text(hx + radius, hy - radius, f"{attn:.2f}", color='white', 
						 fontsize=8, weight='bold', bbox=dict(facecolor='black', alpha=0.5, pad=1))
		
		axes[0, i].imshow(img)
		axes[0, i].set_title(f"Original {i}")
		axes[0, i].axis('off')
		
		axes[1, i].imshow(overlay)
		axes[1, i].set_title(f"{title}-Coord Saliency")
		axes[1, i].axis('off')



@hydra.main(version_base="1.3.2", config_path="./config", config_name="cam")
def main(cfg: DictConfig):

	use_test = True
	batch_size = 4096
	num_batches = 8
	datamodule_seed = 42
	t_size = 64

	def get_hand_CAM(cfg, run_id) -> Dict[str, NDArray]:


		# 1. Load the module
		module_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, run_id)
		module_cfg = OmegaConf.create(module_cfg)

		pl.seed_everything(module_cfg.seed)

		# modify load_path and data_path to point to the data in this dir tree, even if they were collected in a different system

		def redirect_path(path: str):
			project_name = os.path.basename(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
			if project_name in path:
				relative_path = path.split(project_name)[-1].lstrip(os.sep)
				# Find project root by looking for the scripts directory parent
				current_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
				return os.path.join(current_root, relative_path)
			return path

		if module_cfg.module.load_path is not None:
			module_cfg.module.load_path = redirect_path(module_cfg.module.load_path)
		module_cfg.datamodule.datapath = redirect_path(module_cfg.datamodule.datapath)

		# --- Module --- #

		module_cfg.module.embedding_key = convert_key_tuple(module_cfg.module.embedding_key)
		module_cfg.module.heads.toy_head.in_keys = convert_key_tuple(module_cfg.module.heads.toy_head.in_keys)
		module_cfg.module.heads.toy_head.out_keys = convert_key_tuple(module_cfg.module.heads.toy_head.out_keys)

		module_cfg.module._target_ = module_cfg.module._target_.replace('Toy2DRegressor', 'Pos2DRegressor')

		# print(OmegaConf.to_yaml(module_cfg.module))

		# print(module_cfg.module.heads.toy_head)

		module: pl.LightningModule = hydra.utils.instantiate(module_cfg.module)
		ckpt_path = bbr.training.utils.find_checkpoint(os.path.join(cfg.load_path, run_id, "checkpoints"))

		if cfg.pretrained:
			sd = torch.load(ckpt_path, weights_only=False)
			module.load_state_dict(sd['state_dict'])
		module = module.to(device="cuda")

		# print(module.modules())
		# print(module.module["backbone"]["vis_encoder"].layers[-1])
		
		#module.freeze() # maybe I should not freeze if I want the grads backprop

		# 1. Find the last convolutional layer. 
		last_conv_layer = module.module["backbone"]["vis_encoder"].layers[2] # Implement this based on your arch

		# --- Datamodule --- #
		# Hack to convert keys bask into tuples, will need to find a better way to handle this

		trsf_dict = OrderedDict()
		ordered_trsf_list = [
			#"to_device", # stay on cpu
			"rename_transform_vis_target", 
			"rename_transform_vis",
			"select_transform",
			"to_tensor_image",
			"double_to_float_transform"
		]

		for name, trsf in module_cfg.transforms.items():
			try:
				if "in_keys" in trsf:
					trsf.in_keys = convert_keylist_tuple(trsf.in_keys)
				if "out_keys" in trsf:
					trsf.out_keys = convert_keylist_tuple(trsf.out_keys)
				
				if "_args_" in trsf:
					trsf._args_ = convert_keylist_tuple(trsf._args_)
			except omegaconf.errors.ConfigAttributeError:
				pass

		trsf_dict = OmegaConf.create({name: module_cfg.transforms[name] for name in ordered_trsf_list})
		#print(OmegaConf.to_yaml(trsf_dict))
		transforms = bbr.training.utils.instantiate_transforms(trsf_dict)

		module_cfg.datamodule.scene_params.seed 		= convert_key_tuple(module_cfg.datamodule.scene_params.seed)
		module_cfg.datamodule.val_scene_params.seed 	= convert_key_tuple(module_cfg.datamodule.val_scene_params.seed)
		module_cfg.datamodule.test_scene_params.seed 	= convert_key_tuple(module_cfg.datamodule.test_scene_params.seed)

		

		if use_test:
			train_size = 1
			test_size = t_size
		else:
			train_size = t_size
			test_size = 1

		datamodule: pl.LightningDataModule  = hydra.utils.instantiate(module_cfg.datamodule, transforms=transforms, 
																train_size=train_size, val_size=1, test_size=test_size, 
																batch_size=batch_size, seed=datamodule_seed)
		# print(datamodule.scene_names)

		# NOTE: use test dataloader
		datamodule.prepare_data()
		if use_test:
			datamodule.setup('test')
			dl = datamodule.test_dataloader()

		else:
			datamodule.setup('fit')
			dl = datamodule.train_dataloader()


		# print("---")
		# print(batch_td)

		# print(module)

		cam_extractor = RegressionCAM(module, last_conv_layer)

		# 2. Get a batch from your validation set
		# Make sure it requires_grad so we can backpropagate!
		for param in module.parameters():
			param.requires_grad = True

		attn_density = {"joint": [np.empty(0)]*num_batches, "x": [np.empty(0)]*num_batches, "y": [np.empty(0)]*num_batches}

		tot_hand_in_view = 0
		tot_hand_n_toy_in_view = 0
		tot_hand_n_notoy_in_view = 0

		# --- Sampling --- #

		_exit = False
		tot_len = 0

		for batch_idx, batch_td in enumerate(dl):
			if batch_idx >= num_batches:
				break
			if _exit:
				break

			tot_len += len(batch_td)

			batch_td: TensorDict
			batch_td = batch_td.to(device="cuda")

			# 3. Generate the heatmaps for the X coordinate
			# (You can also do coordinate_idx=1 for Y)
			#heatmaps = cam_extractor.generate(batch_td, coordinate_idx=0)
			x_heatmaps = cam_extractor.generate(batch_td, coordinate_idx=0)
			y_heatmaps = cam_extractor.generate(batch_td, coordinate_idx=1)

			if cfg.plot == "x":
				heatmaps = x_heatmaps

			elif cfg.plot == "y":
				heatmaps = y_heatmaps
				
			else:
				heatmaps = x_heatmaps * y_heatmaps

				B, _, H, W = heatmaps.shape
				heatmaps = heatmaps.view(B, -1)
				heatmaps = heatmaps - heatmaps.min(dim=1, keepdim=True)[0]
				heatmaps = heatmaps / (heatmaps.max(dim=1, keepdim=True)[0] + 1e-8)
				heatmaps = heatmaps.view(B, 1, H, W)

			# --- Get hand 2D XPOS --- #
			vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
				heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
				img_h = 64, img_w = 64
			)

			hand_3d_pos = batch_td["eef", "left_hand", "xpos"]
			eye_pos = batch_td["eef", "left_eye", "xpos"]
			eye_quat = batch_td["eef", "left_eye", "xquat"]

			vis_checker.target_pos = hand_3d_pos
			vis_checker.eye_pos = eye_pos
			vis_checker.eye_quat = eye_quat

			vis_checker.compute_plane_projection()
			vis_checker.compute_mask()

			hand_2d_pos = vis_checker.normalized_target_pos_2d # for similarity with toy pos, I could return non norm
			hand_mask = vis_checker.mask
			#print(hand_2d_pos)
			tot_hand_in_view += hand_mask.int().sum()

			# --- Plot HMP --- #

			hand_n_toy_mask = hand_mask.logical_and(batch_td["mask"])
			hand_n_notoy_mask = hand_mask.logical_and(batch_td["mask"].logical_not())

			# Plot imgs with objects AND hands visible
			num_pos = hand_n_toy_mask.int().sum()
			num_neg = hand_n_notoy_mask.int().sum()

			tot_hand_n_toy_in_view += num_pos
			tot_hand_n_notoy_in_view += num_neg

			if num_neg + num_pos == 0:
				print("No images with hand found, exiting")
				return


			if num_pos > 0:

				pos_imgs = batch_td["input", "eye_left"][hand_n_toy_mask].detach().cpu().numpy()
				pos_heat = heatmaps[hand_n_toy_mask].detach().cpu().numpy()
				pos_idxs = batch_td["input", "toy", "pos2d"][hand_n_toy_mask].detach().cpu().numpy()
				pos_hand_idxs = hand_2d_pos[hand_n_toy_mask].detach().cpu().numpy()


			# Plot imgs without objects but with hands

			if num_neg > 0:

				neg_imgs = batch_td["input", "eye_left"][hand_n_notoy_mask].detach().cpu().numpy()
				neg_heat = heatmaps[hand_n_notoy_mask].detach().cpu().numpy()
				neg_hand_idxs = hand_2d_pos[hand_n_notoy_mask].detach().cpu().numpy()



			if cfg.plot is not None:	

				num_imgs = 7

				# 4. Plotting
				fig, axes = plt.subplots(4, num_imgs, figsize=(24, 10))

				plot_heatmap(pos_imgs, pos_heat, axes[:2], pos_idxs, pos_hand_idxs, num_imgs=num_imgs, title=cfg.plot)
				plot_heatmap(neg_imgs, neg_heat, axes[2:], hand_pos2d=neg_hand_idxs, num_imgs=num_imgs, title=cfg.plot)

				plt.tight_layout()
				plt.show()
			
			elif num_pos > 0:

				for key, _HM in {"joint": heatmaps, "x": x_heatmaps, "y": y_heatmaps}.items():

					pos_heat = _HM[hand_n_toy_mask].detach().cpu().numpy()

					attn_density[key][batch_idx] = np.zeros(len(pos_heat), dtype=np.float32)

					for i, (hm, img, hand_idx) in enumerate(zip(pos_heat, pos_imgs, pos_hand_idxs)):
						hm_resized = cv2.resize(hm[0], (img.shape[1], img.shape[0]))
						hx, hy = (hand_idx + 1) / 2
						hx = round(hx*img.shape[1])
						hy = round(hy*img.shape[0])

						attn = get_attention_density_at_point(hm_resized, hx, hy, radius=cfg.attn_radius)
						attn_density[key][batch_idx][i] = attn
			

			for sampler in dl.sampler:
				if sampler.ran_out: 
					print(f"Dataloader ran out at batch num: {batch_idx}")
					_exit = True
					break
				
		for key in attn_density:
			attn_density[key] = np.concat(attn_density[key])

		print(f"Found {tot_hand_in_view}/{tot_len} images with hand in view")
		print(f"Found {tot_hand_n_toy_in_view}/{tot_len} images with both hand and toy")
		print(f"Found {tot_hand_n_notoy_in_view}/{tot_len} images with hand but no toy")
	
		return attn_density


		
	if not isinstance(cfg.run_id, str):
		all_attn = {"joint": [], "x": [], "y": []}

		for run_id in cfg.run_id:
			print("---")
			print(run_id)
			single_attn = get_hand_CAM(cfg, run_id)

			for k, v in single_attn.items():
				all_attn[k].append(v)
		
		for k in all_attn:
			all_attn[k] = np.concat(all_attn[k])

		print(f"Values across {len(cfg.run_id)} runs")

	else:
		all_attn = get_hand_CAM(cfg, run_id)

	for key, values in all_attn.items():
		print(f"[{key}] Attention around hand distribution for radius: {cfg.attn_radius} [visible toy, visible hand]")
		print(f"Mean: {values.mean()}")
		print(f"Std: {values.std()}")


if __name__ == "__main__":

	bbr.utils.register_resolvers()

	main()