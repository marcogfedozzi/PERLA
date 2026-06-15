"""
Script 1: Data Generation & Extraction
Runs Grad-CAM on specified models, calculates attention density on the end-effector,
and exports all metrics (frame-by-frame) to a CSV for downstream statistical plotting.
"""
import os
import math
import logging
from collections import OrderedDict

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import hydra
from omegaconf import DictConfig, OmegaConf
import omegaconf
import lightning as pl

import babybotreprise as bbr
from babybotreprise.training.utils import ObjectVisibleChecker

# =========================================================================
# CONFIGURATION
# =========================================================================
# Populate this dictionary with your run IDs. 
# Format: {"Label_for_Plotting":["wandb_run_id_1", "wandb_run_id_2", ...]}
RUN_DICT = {
    "Pretrained_Canalizing":    ["ab9ecebc", "cd0b5ce3", "2d199b36", "80fb4841", "50c43c64"],
    "Pretrained_Agnostic":      ["8839747c", "edef98b5", "c3e0b5c0", "48b67148", "98c40496"],
    "Untrained_Baseline":       ["922cf4a0", "ac2a6a56", "c76fe097", "5d10e394", "24835baf"],
    "Supervised_Canalizing":    ["b0023eae", "f0775d86", "22092b63", "65d13b5e", "84d0382e"],
    "Supervised_Agnostic":      ["0d6b8c89", "0e69d338", "6eb64f67", "24b991a3", "84d0382e"]
}

# ATTN_RADIUS = 20 # Neighborhood size in pixels for the density check
ATTN_RADII = [6, 12, 16, 20]

TEST_SIZE = 256 # 128 # number of test scenes
BATCH_SIZE = 2048
DATA_SEED = 42
W = 64
H = 64
_w_type = "none" #  "none", "attn", "rand_multi"

if _w_type == "none":
    WEIGHTS = None 

elif _w_type == "attn":
    WEIGHTS = [1,0,0,0,0]

elif _w_type == "rand_multi":
    WEIGHTS = [0,0,1,0,0]

OUTPUT_CSV = f"cam_attention_metrics_{TEST_SIZE}_{_w_type}.csv"
# =========================================================================

class RegressionCAM:
    """Extracts Grad-CAM activation maps for continuous regression tasks."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.feature_maps = None
        self.gradients = None
        self.target_layer.register_forward_hook(self.save_feature_maps)
        self.target_layer.register_full_backward_hook(self.save_gradients)
        
    def save_feature_maps(self, module, input, output):
        self.feature_maps = output.detach()
        
    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate(self, batch_tensor_dict, coordinate_idx=0):
        self.model.zero_grad()
        output_td = self.model(batch_tensor_dict) 
        predictions = output_td["output", "toy", "pos2d"]
        
        score = predictions[:, coordinate_idx].sum()
        score.backward(retain_graph=True)
        
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.feature_maps, dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Min-Max Normalization per image
        B = cam.shape[0]
        cam = cam.view(B, -1)
        cam = cam - cam.min(dim=1, keepdim=True)[0]
        cam = cam / (cam.max(dim=1, keepdim=True)[0] + 1e-8)
        cam = cam.view(B, 1, self.feature_maps.shape[2], self.feature_maps.shape[3])
        
        return cam

def get_attention_density(cam_heatmap: np.ndarray, target_x: int, target_y: int, radius: int) -> float:
    """Calculates the proportion of total CAM activation within a circular radius."""
    H, W = cam_heatmap.shape
    Y, X = np.ogrid[:H, :W]
    dist_sq = (X - target_x)**2 + (Y - target_y)**2
    mask = dist_sq <= radius**2
    
    total_activation = np.sum(cam_heatmap)
    if total_activation == 0:
        return 0.0
    return float(np.sum(cam_heatmap[mask]) / total_activation)

def convert_keylist_tuple(key_list):
    return [convert_key_tuple(v) for v in key_list]
    
def convert_key_tuple(maybe_key_list):
    return "${{tuple:{}}}".format(", ".join(map(str, maybe_key_list))) if not isinstance(maybe_key_list, str) else maybe_key_list


def redirect_path(path: str):
    project_name = os.path.basename(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    if project_name in path:
        relative_path = path.split(project_name)[-1].lstrip(os.sep)
        # Find project root by looking for the scripts directory parent
        current_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        return os.path.join(current_root, relative_path)
    return path

# =========================================================================
# MAIN DATA EXTRACTION LOOP
# =========================================================================

@hydra.main(version_base="1.3.2", config_path="../config", config_name="cam")
def main(cfg: DictConfig):
    
    all_results =[] # List of dictionaries to become our Pandas DataFrame

    vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, img_h=H, img_w=W)

    example_run = RUN_DICT["Untrained_Baseline"][0]
    logging.info(f"Loading datamodule from first run_id: {example_run}")
    base_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, example_run)
    base_cfg = OmegaConf.create(base_cfg)

    pl.seed_everything(base_cfg.seed)

    trsf_dict = OrderedDict()
    ordered_trsf_list = [
        #"to_device", # stay on cpu
        "rename_transform_vis_target", 
        "rename_transform_vis",
        "select_transform",
        "to_tensor_image",
        "double_to_float_transform"
    ]

    for name, trsf in base_cfg.transforms.items():
        try:
            if "in_keys" in trsf:
                trsf.in_keys = convert_keylist_tuple(trsf.in_keys)
            if "out_keys" in trsf:
                trsf.out_keys = convert_keylist_tuple(trsf.out_keys)
            
            if "_args_" in trsf:
                trsf._args_ = convert_keylist_tuple(trsf._args_)
        except omegaconf.errors.ConfigAttributeError:
            pass

    trsf_dict = OmegaConf.create({name: base_cfg.transforms[name] for name in ordered_trsf_list})
    #print(OmegaConf.to_yaml(trsf_dict))
    transforms = bbr.training.utils.instantiate_transforms(trsf_dict)

    base_cfg.datamodule.scene_params.seed 		= convert_key_tuple(base_cfg.datamodule.scene_params.seed)
    base_cfg.datamodule.val_scene_params.seed 	= convert_key_tuple(base_cfg.datamodule.val_scene_params.seed)
    #base_cfg.datamodule.test_scene_params.seed 	= convert_key_tuple(base_cfg.datamodule.test_scene_params.seed)
    base_cfg.datamodule.test_scene_params.seed 	= (200,299)

    base_cfg.datamodule.test_scene_params.seed = WEIGHTS

    # Init Datamodule
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(base_cfg.datamodule, transforms=transforms, 
                                                        train_size=1, val_size=1, test_size=TEST_SIZE, 
                                                        batch_size=BATCH_SIZE, seed=DATA_SEED)
    datamodule.prepare_data()
    datamodule.setup('test')
    for run_type, run_ids in RUN_DICT.items():

        for run_id in run_ids:
            logging.info(f"Processing {run_type} | Run ID: {run_id}")
            dl = datamodule.test_dataloader()
            
            # 1. Load configuration and model
            module_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, run_id)
            module_cfg = OmegaConf.create(module_cfg)
            pl.seed_everything(module_cfg.seed)

            # --- Module CFG patch --- #

            if module_cfg.module.load_path is not None:
                module_cfg.module.load_path = redirect_path(module_cfg.module.load_path)
            module_cfg.datamodule.datapath = redirect_path(module_cfg.datamodule.datapath)

            # --- Module --- #

            module_cfg.module.embedding_key = convert_key_tuple(module_cfg.module.embedding_key)
            module_cfg.module.heads.toy_head.in_keys = convert_key_tuple(module_cfg.module.heads.toy_head.in_keys)
            module_cfg.module.heads.toy_head.out_keys = convert_key_tuple(module_cfg.module.heads.toy_head.out_keys)

            module_cfg.module._target_ = module_cfg.module._target_.replace('Toy2DRegressor', 'Pos2DRegressor')

            
            # Init Model
            module: pl.LightningModule = hydra.utils.instantiate(module_cfg.module)
            ckpt_path = bbr.training.utils.find_checkpoint(os.path.join(cfg.load_path, run_id, "checkpoints"))
            
            if "Random_Init" not in run_type: # Only load weights if it's not the DIP random baseline
                sd = torch.load(ckpt_path, weights_only=False)
                module.load_state_dict(sd['state_dict'])
                
            module = module.to(device="cuda")
            module.eval() # Set to eval mode!
            
            last_conv_layer = module.module["backbone"]["vis_encoder"].layers[2]
            cam_extractor = RegressionCAM(module, last_conv_layer)

            # --- Datamodule --- #


            # Enable gradients for CAM
            for param in module.parameters():
                param.requires_grad = True

            # 2. Iterate through batches
            for batch_idx, batch_td in enumerate(tqdm(dl, total=len(dl), desc=f"Extracting {run_id}")):
                batch_td = batch_td.to(device="cuda")

                # Generate X and Y heatmaps
                x_heatmaps = cam_extractor.generate(batch_td, coordinate_idx=0)
                y_heatmaps = cam_extractor.generate(batch_td, coordinate_idx=1)
                
                # Create Joint Heatmap (Multiplicative Intersection)
                joint_heatmaps = x_heatmaps * y_heatmaps
                B, _, hmH, hmW = joint_heatmaps.shape
                
                # Renormalize Joint
                joint_heatmaps = joint_heatmaps.view(B, -1)
                joint_heatmaps = joint_heatmaps - joint_heatmaps.min(dim=1, keepdim=True)[0]
                joint_heatmaps = joint_heatmaps / (joint_heatmaps.max(dim=1, keepdim=True)[0] + 1e-8)
                joint_heatmaps = joint_heatmaps.view(B, 1, hmH, hmW)

                # Get model predictions (To calculate prediction error)
                predictions_2d = module(batch_td)["output", "toy", "pos2d"]

                # 3. Visibility Checkers (One for Hand, One for Toy)
                vis_checker.reset()
                
                # Calculate Hand 2D
                vis_checker.target_pos = batch_td["eef", "left_hand", "xpos"]
                vis_checker.eye_pos = batch_td["eef", "left_eye", "xpos"]
                vis_checker.eye_quat = batch_td["eef", "left_eye", "xquat"]

                vis_checker.compute_plane_projection()
                vis_checker.compute_mask()

                hand_mask = vis_checker.mask
                hand_pos_2d = vis_checker.normalized_target_pos_2d

                # Calculate Toy 2D (Ground Truth)
                vis_checker.reset()
                vis_checker.target_pos = batch_td["toy", "xpos"]
                vis_checker.eye_pos = batch_td["eef", "left_eye", "xpos"]                
                vis_checker.eye_quat = batch_td["eef", "left_eye", "xquat"]

                vis_checker.compute_plane_projection()
                vis_checker.compute_mask()

                toy_mask = vis_checker.mask
                toy_pos_2d = vis_checker.normalized_target_pos_2d

                # 4. Filter frames where BOTH are visible
                valid_mask = hand_mask & toy_mask
                
                if not valid_mask.any():
                    continue

                # Move valid tensors to CPU NumPy for metric extraction
                valid_idx = valid_mask.nonzero(as_tuple=True)[0]
                
                h_joint = joint_heatmaps[valid_idx, 0].detach().cpu().numpy()
                h_x = x_heatmaps[valid_idx, 0].detach().cpu().numpy()
                h_y = y_heatmaps[valid_idx, 0].detach().cpu().numpy()

                
                h_pos = hand_pos_2d[valid_idx].detach().cpu().numpy()
                t_pos = toy_pos_2d[valid_idx].detach().cpu().numpy()
                preds = predictions_2d[valid_idx].detach().cpu().numpy()

                # 5. Extract Metrics Frame-by-Frame
                for i in range(len(valid_idx)):

                    rszd_h_joint = cv2.resize(h_joint[i], (W, H))
                    rszd_h_x     = cv2.resize(h_x[i], (W, H))
                    rszd_h_y     = cv2.resize(h_y[i], (W, H))
                    # Convert normalized coords[-1, 1] to pixel coords [0, 64]
                    px_hand = int(((h_pos[i, 0] + 1) / 2) * W)
                    py_hand = int(((h_pos[i, 1] + 1) / 2) * H)
                    
                    px_toy = int(((t_pos[i, 0] + 1) / 2) * W)
                    py_toy = int(((t_pos[i, 1] + 1) / 2) * H)
                    
                    px_pred = int(((preds[i, 0] + 1) / 2) * W)
                    py_pred = int(((preds[i, 1] + 1) / 2) * H)
                    
                    # Metric B: Confounding Variables (Distance in pixels)
                    hand_toy_dist = math.sqrt((px_hand - px_toy)**2 + (py_hand - py_toy)**2)
                    pred_error_dist = math.sqrt((px_toy - px_pred)**2 + (py_toy - py_pred)**2)
                    pred_confusion_dist = math.sqrt((px_hand - px_pred)**2 + (py_hand - py_pred)**2)
                    row_data = {
                        "Run_Type": run_type,
                        "Run_ID": run_id,
                        "Batch_Idx": batch_idx,
                        "Hand_Toy_Pixel_Dist": hand_toy_dist,
                        "Prediction_Error_Pixels": pred_error_dist,
                        "Prediction_Confusion_Pixels": pred_confusion_dist,
                        "Position_Toy_X": px_toy,
                        "Position_Toy_Y": py_toy,
                        "Position_Predicted_X": px_pred,
                        "Position_Predicted_Y": py_pred,
                    }

                    # Dynamically add a column for each radius
                    for r in ATTN_RADII:
                        row_data[f"Density_Joint_R{r}"] = get_attention_density(rszd_h_joint, px_hand, py_hand, radius=r)
                        row_data[f"Density_X_R{r}"]     = get_attention_density(rszd_h_x, px_hand, py_hand, radius=r)
                        row_data[f"Density_Y_R{r}"]     = get_attention_density(rszd_h_y, px_hand, py_hand, radius=r)

                    # Store Row
                    all_results.append(row_data)
        
                if dl.ran_out:
                    break
            dl.reset()

    # =========================================================================
    # EXPORT TO CSV
    # =========================================================================
    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_CSV, index=False)
    logging.info(f"Successfully extracted {len(df)} frames and saved to {OUTPUT_CSV}!")

if __name__ == "__main__":
    bbr.utils.register_resolvers()
    main()