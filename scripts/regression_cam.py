import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
import numpy as np
import babybotreprise as bbr
import hydra
from omegaconf import DictConfig
import lightning as pl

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
		# Adjust this depending on how your Toy2DRegressor returns data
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
		
		return cam.cpu().numpy()
	
@hydra.main(version_base="1.3.2", config_path="./config", config_name="cam")
def main(cfg: DictConfig):


	# 1. Load the module
	module_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, cfg.run_id)

	module: pl.LightningModule = hydra.utils.instantiate(module_cfg["module"])
	ckpt_path = bbr.training.utils.find_checkpoint(cfg.load_path)

	sd = torch.load(ckpt_path, weights_only=False)
	module.load_state_dict(sd['state_dict'])
	print(module)
	return
	#module.freeze() # maybe I should not freeze if I want the grads backprop

	# 1. Find your last convolutional layer. 
	# You need to pass the actual nn.Conv2d or nn.GELU module object, not a string.
	# Example: last_conv = my_regressor.module.backbone.layers[23] 
	# (You will need to print your model to find the exact reference to the last conv block).
	last_conv_layer = get_last_conv_layer(my_regressor) # Implement this based on your arch

	cam_extractor = RegressionCAM(my_regressor, last_conv_layer)

	# 2. Get a batch from your validation set
	# Make sure it requires_grad so we can backpropagate!
	for param in my_regressor.parameters():
		param.requires_grad = True

	# 3. Generate the heatmaps for the X coordinate
	# (You can also do coordinate_idx=1 for Y)
	heatmaps = cam_extractor.generate(batch_td, coordinate_idx=0)

	# 4. Plotting
	fig, axes = plt.subplots(2, 5, figsize=(15, 6))
	imgs = batch_td["eye_left"].cpu().numpy()

	for i in range(5):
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
		
		axes[0, i].imshow(img)
		axes[0, i].set_title(f"Original {i}")
		axes[0, i].axis('off')
		
		axes[1, i].imshow(overlay)
		axes[1, i].set_title(f"X-Coord Saliency")
		axes[1, i].axis('off')

	plt.tight_layout()
	plt.show()

if __name__ == "__main__":

	bbr.utils.register_resolvers()

	main()