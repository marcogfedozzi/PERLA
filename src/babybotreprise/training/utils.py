__all__ = ["instantiate_transforms", "instantiate_callbacks", "instantiate_logger", "order_td_modules", "_LightningModule", "init_transforms", "find_checkpoint", "get_trained_module"]

import hydra
import torchrl.envs.transforms as T
from omegaconf import DictConfig, open_dict, OmegaConf
from typing import List, Dict, Optional
import logging
import lightning.pytorch as pl
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import babybotreprise as bbr
from typing import Type, Tuple, Callable
from functools import partial
import math
import os
from collections import OrderedDict, deque
from collections.abc import Mapping

from babybotreprise.utils import convert_key_tuple, convert_keylist_tuple, convert_all_keys_tuple, convert_cfg_type


# See: https://github.com/ashleve/lightning-hydra-template/blob/main/src/utils/instantiators.py

def instantiate_transforms(transform_cfg: DictConfig, input_td: Optional[TensorDict] = None) -> T.Compose:
	"""Instantiates transforms from config.

	:param transform_cfg: A DictConfig object containing transform configurations.
	:return: A list of instantiated transforms.
	"""
	transforms: List[T.Transform] = []

	if not transform_cfg:
		logging.warning("No transform configs found! Skipping..")
		return transforms

	if not isinstance(transform_cfg, (DictConfig, Dict)):
		raise TypeError("Transforms config must be a DictConfig!")

	with bbr.utils.DuplicateFilter(logger=logging.getLogger()):
		for tr_name, tr_conf in transform_cfg.items():
			if isinstance(tr_conf, (DictConfig, Dict)) and "_target_" in tr_conf:

				logging.debug(f"Instantiating transform <{tr_name}>")

				if "ObservationNorm" in tr_conf.get("_target_") and (tr_conf.get("loc") is None or tr_conf.get("scale") is None):
					
					logging.warning("ObservationNorm with None loc and/or scale detected. Setting them to 0 and 1 for now, call 'init_transforms' to properly initialize them later")
					
					with open_dict(tr_conf):
						tr_conf.loc = 0
						tr_conf.scale = 1
				
				transforms.append(hydra.utils.instantiate(tr_conf))

	return T.Compose(*transforms)

def init_transforms(transforms: T.Compose, input_td: TensorDict) -> None:
	"""Initializes transforms with the given input tensor dictionary, if needed.

	:param transforms: A Compose object containing the transforms to be initialized.
	:param input_td: A TensorDict object containing the input data.
	"""
	
	for trsf in transforms.transforms:
		if isinstance(trsf, T.ObservationNorm) and trsf.loc == 0 and trsf.scale == 1:
			assert input_td is not None, "ObservationNorm requires input_td to be passed in the config if loc and/or scale are not provided"
			assert len(trsf.in_keys) == 1, "ObservationNorm is computed for each in_key individually"

			# compute loc and scale
			if len(input_td.batch_size) > 1:
				input_td = input_td.reshape(-1) # to single batch dimension

			loc = input_td[trsf.in_keys[0]].mean((0,2,3), keepdim=True).squeeze(0)
			scale = input_td[trsf.in_keys[0]].std((0,2,3), keepdim=True).squeeze(0)
			
			trsf.loc = loc
			trsf.scale = scale


def instantiate_callbacks(callbacks_cfg: DictConfig) -> List[pl.Callback]:
	"""Instantiates callbacks from config.

	:param callbacks_cfg: A DictConfig object containing callback configurations.
	:return: A list of instantiated callbacks.
	"""
	callbacks: List[pl.Callback] = []

	if not callbacks_cfg:
		logging.warning("No callback configs found! Skipping..")
		return callbacks

	if not isinstance(callbacks_cfg, DictConfig):
		raise TypeError("Callbacks config must be a DictConfig!")

	for _, cb_conf in callbacks_cfg.items():
		if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
			logging.debug(f"Instantiating callback <{cb_conf._target_}>")

			callbacks.append(hydra.utils.instantiate(cb_conf))#, **kwargs, _convert_="partial"))


	return callbacks

def instantiate_logger(cfg: DictConfig, module: pl.LightningModule = None):
	from omegaconf import OmegaConf

	if cfg.logger._target_.split('.')[-1] == "WandbLogger":
		import wandb
		wandb.finish()
		logging.info("Closing existing WandB instance")
	
	cfg_hash = cfg_fingerprint(cfg)
	
	with open_dict(cfg.logger):
		cfg.logger.name = cfg.logger.get("name") or "run_"+cfg_hash
		cfg.logger.id = cfg.logger.get("id") or cfg_hash

	logger = hydra.utils.instantiate(cfg.logger, _partial_=True)

	logger = logger(config=OmegaConf.to_container(cfg, resolve=True))

	return logger

def cfg_fingerprint(cfg: DictConfig, length: int = 8) -> str:
	import hashlib
	import json
	from omegaconf import OmegaConf
	"""Return a deterministic short hex fingerprint for an OmegaConf DictConfig.
	Canonicalizes the config (resolve=True, sorted keys) and truncates a blake2b hex digest.
	Length is number of hex chars (default 8)."""

	cont = OmegaConf.to_container(cfg, resolve=True)

	# Remove logger from the config
	# in multi-process settings, instantiate_logger will be called multiple times and the logger config
	# would change from the first instance (where run_id and name might not be set) and the following ones.
	cont.pop("logger", None)

	# canonical JSON representation (sorted keys) for deterministic hashing
	j = json.dumps(cont, sort_keys=True, separators=(",", ":"), default=str)
	h = hashlib.blake2b(j.encode("utf-8"), digest_size=max(1, (length + 1) // 2))
	return h.hexdigest()[:length]

def get_wandb_config(project_name: str, entity_name: str, run_id: str) -> DictConfig:
	"""Get the wandb config from a run.

	:param project_name: The name of the project.
	:param entity_name: The name of the entity.
	:param run_id: The id of the run.
	:return: A DictConfig object containing the config.
	"""
	import wandb
	api = wandb.Api()
	run = api.run(f"{entity_name}/{project_name}/{run_id}")
	return run.config

def find_checkpoint(path):
	"""Return the full path to the **last** (not the *best*) checkpoint in the given directory."""

	def epoch_num(name: str):
		return int(name.split("=")[1].split('-')[0])
	
	last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

	fullpath = os.path.join(path, last)

	ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]

	return os.path.join(fullpath, ckptname)


def replace_cfg_targetpath(cfg: Dict | DictConfig, key: str, old_subpath: str, new_subpath: str) -> None:
	"""Function to modify inplace the path of a _target_ instance in a Dict (coming from a DictConfig)
	
	Useful especially due to conflicts emerging when reloading past code configurations
	that may not anymore be compatible with the current code structure due to a library refactor.
	"""

	key_list = key.split('.')

	subcfg = cfg

	for k in key_list:
		subcfg = subcfg[k]

	tgt_k = "_target_"

	old_value: str = subcfg.get(tgt_k, None)

	if old_value is None:
		raise KeyError(f"No {tgt_k} value for {key} found in the supplied config file.")

	new_value = old_value.replace(old_subpath, new_subpath)

	subcfg[tgt_k] = new_value

def order_td_modules(module_cfg: Dict | DictConfig) -> OrderedDict:
	
	adj = {k: set() for k in module_cfg}
	indeg = {k: 0 for k in module_cfg}

	key_to_producer = {}

	def sanitize_keys(module: TensorDictModule | Mapping, key_type: str):
		assert key_type in ('in', 'out'), "key_type must be either 'in or 'out"
		if isinstance(module, TensorDictModule):
			clean_keys = module.in_keys if key_type == 'in' else module.out_keys
		else:
			clean_keys = module[key_type+"_keys"]

		clean_keys = clean_keys if isinstance(clean_keys, list) else clean_keys

		return clean_keys

	for k, v in module_cfg.items():
		out_keys = sanitize_keys(v, "out")
		for ok in out_keys:
			key_to_producer[ok] = k

	for k, v in module_cfg.items():
		udeps = set()
		
		in_keys = sanitize_keys(v, "in")
		for ik in in_keys:
			if ik in key_to_producer:
				udeps.add(key_to_producer[ik])

		indeg[k] = len(udeps)

		for u in udeps:
			adj[u].add(k)

	q = deque([k for k in indeg if indeg[k] == 0])

	out = []

	while q:
		current_k = q.popleft()
		out.append(current_k)

		for next_k in adj[current_k]:
			indeg[next_k] -= 1

			if indeg[next_k] == 0:
				q.append(next_k)

	if len(out) != len(module_cfg):
		raise ValueError("Cyclical or misconfigured TensorDictModule Sequence passed.")

	return {k: module_cfg[k] for k in out}


"""
def order_head_modules(heads_cfg: Dict | DictConfig) -> OrderedDict:
	"Return heads ordered by in/out key dependencies.

	A head B is placed after head A if any key in ``B.in_keys`` is produced in
	``A.out_keys``. Keys that are not produced by any head are treated as external
	inputs and do not create dependencies.

	If dependencies are inconsistent (cycle or unresolved constraints), this
	function logs a warning and appends unresolved heads in their original order.
	"

	def _normalize_key(key):
		if isinstance(key, (list, tuple)):
			return tuple(_normalize_key(x) for x in key)
		return key

	def _to_keyset(v):
		if v is None:
			return set()

		# Accept a single key or a list of keys.
		if isinstance(v, (str, tuple)):
			return {_normalize_key(v)}

		keys = set()
		for item in v:
			keys.add(_normalize_key(item))
		return keys

	if heads_cfg is None:
		return OrderedDict()

	items = list(heads_cfg.items())
	if len(items) <= 1:
		return OrderedDict(items)

	original_names = [name for name, _ in items]
	original_pos = {name: idx for idx, name in enumerate(original_names)}

	inputs_by_head = {}
	outputs_by_head = {}
	for head_name, head_cfg in items:
		inputs_by_head[head_name] = _to_keyset(head_cfg.get("in_keys"))
		outputs_by_head[head_name] = _to_keyset(head_cfg.get("out_keys"))

	producers = {}
	for head_name, out_keys in outputs_by_head.items():
		for key in out_keys:
			producers.setdefault(key, set()).add(head_name)

	deps = {name: set() for name in original_names}
	dependents = {name: set() for name in original_names}
	for head_name in original_names:
		for in_key in inputs_by_head[head_name]:
			for parent in producers.get(in_key, set()):
				if parent != head_name:
					deps[head_name].add(parent)
					dependents[parent].add(head_name)

	ready = sorted([name for name in original_names if not deps[name]], key=original_pos.get)
	ordered_names = []

	while ready:
		current = ready.pop(0)
		ordered_names.append(current)

		for nxt in sorted(dependents[current], key=original_pos.get):
			deps[nxt].discard(current)
			if not deps[nxt] and nxt not in ordered_names and nxt not in ready:
				ready.append(nxt)

	if len(ordered_names) != len(original_names):
		unresolved = [name for name in original_names if name not in ordered_names]
		logging.warning(
			"Inconsistent head dependency graph detected (cycle or ambiguous constraints). "
			"Falling back to original order for unresolved heads: %s",
			unresolved,
		)
		ordered_names.extend(unresolved)

	return OrderedDict((name, heads_cfg[name]) for name in ordered_names)
"""


# --- Point in View check --- #

def batch_wxyz_to_rot_mat(q):
	# q is shape [Batch, 4] in (w, x, y, z) format
	w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
	R = torch.stack([
			1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w),
			2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w),
			2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)
	], dim=1).reshape(-1, 3, 3)
	return R

class ObjectVisibleChecker():
	"""
	An object used to check whether a 3D point, defined w.r.t. the root of MIMo,
	is visible.
	"""

	# TODO: give the ability to choose between angle distance and presence in the image
	# TODO: make it more modular later on if needed

	def __init__(self, fovy=60, angle_threshold=30, 
			  heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
			  img_h = 64, img_w = 64):
		"""
		If angle_threshold is None use presence the image instead of radial distance from optical axis.
		"""

		self.fovy = fovy
		self.H = img_h
		self.W = img_w

		self._lims = torch.tensor([img_w,img_h]).unsqueeze(0) # [1, 2]

		if angle_threshold > fovy/2:
			logging.warning(f"Expected the angle from the frustrum [{angle_threshold}] to be smaller than half the fovy [{fovy}].\n" +\
				   "Beware the object might lie outside the frame")
		self.angle_threshold = angle_threshold

		self.heading = torch.as_tensor(heading, dtype=torch.float32)

		self.ray_scale = 0.5 / math.tan( math.radians(fovy)/2)

		self.fpd = front_plane_distance
		self._tgt_pos:  	torch.Tensor = None
		self._eye_pos:  	torch.Tensor = None
		self._eye_quat: 	torch.Tensor = None
		self._mask: 		torch.BoolTensor = None

		self._tgt_pos_2d: torch.Tensor = None
		self._proj_angle: torch.Tensor = None

	def compute_radial_distance(self):

		r_tgt_pos = self._tgt_pos
		r_eye_pos = self._eye_pos
		r_eye_quat = self._eye_quat
		
		r_eye_mat = batch_wxyz_to_rot_mat(r_eye_quat)

		r_tgt_direction, _ = self._relative_tgt_direction(r_tgt_pos, r_eye_pos)

		r_heading = torch.bmm(r_eye_mat, self.heading.view(1, 3,1).expand(int(self.eye_pos.shape[0]), 3, 1).to(device=r_eye_mat.device)).squeeze() # (N,3) heading of the eye in root coordinates

		cos_angle = (r_heading * r_tgt_direction).sum(dim=-1) # scalar product (projection) between the heading and the toy direction

		rad_angle = torch.acos(cos_angle.clamp(-1.0, 1.0)) # clamping just for extra safety?
		deg_angle = rad_angle * 180.0 / torch.pi

		self._proj_angle = deg_angle

	def compute_plane_projection(self):

		r_tgt_pos = self._tgt_pos
		r_eye_pos = self._eye_pos
		r_eye_quat = self._eye_quat
		
		r_eye_mat = batch_wxyz_to_rot_mat(r_eye_quat)

		self._r_tgt_direction, self._tgt_distance = self._relative_tgt_direction(r_tgt_pos, r_eye_pos)

		# Get heading 
		e_tgt_direction = torch.bmm(r_eye_mat.permute(0,2,1), self._r_tgt_direction[..., None])
		e_tgt_vector = e_tgt_direction * self._tgt_distance[...,None]

		e_tgt_x = e_tgt_vector[:, 0]

		self._in_front = e_tgt_x.squeeze() > self.fpd

		# NOTE: this computation is only needed if angle_threshold is not set,
		# OR if we want to later return the 2D coordinates of the mapped points.
		# For now let's assume we always want the 2D points. Causes little overhead.

		cx = self.W / 2.0
		cy = self.H / 2.0

		e_tgt_y = e_tgt_vector[:, 1]
		e_tgt_z = e_tgt_vector[:, 2]
		focal_length = self.ray_scale * self.H  

		denom = torch.clip(e_tgt_x-self.fpd, 1e-6)
		x_tgt = (cx - focal_length * (e_tgt_y / denom)).squeeze(0) # y goes left -> negative pixel x
		y_tgt = (cy - focal_length * (e_tgt_z / denom)).squeeze(0) # z goes up -> negative pixel y

		self._tgt_pos_2d = torch.round(torch.stack([x_tgt, y_tgt], dim=-1)) # [B, 2]

	def compute_mask(self):
		"""
		Get the current batched observations and generate a mask, masking out
		the elements in which the toy object is not visible.
		Resort to using angle projection if possible, when both information are computed.
		"""

		self._mask: torch.BoolTensor

		if self._proj_angle is not None:
			self._mask = (self._proj_angle < self.angle_threshold)

		elif self._tgt_pos_2d is not None:
			x_tgt = self._tgt_pos_2d[:,0]
			y_tgt = self._tgt_pos_2d[:,1]

			in_frame_x = (x_tgt >= 0) & (x_tgt < self.W)
			in_frame_y = (y_tgt >= 0) & (y_tgt < self.H)

			self._mask = (self._in_front & in_frame_x & in_frame_y).squeeze()
		
		else:
			raise ValueError("Either `compute_radial_distance` or `compute_plane_projection` should be called before computing the mask to populate the correct values")

	def _relative_tgt_direction(self, r_tgt_pos, r_eye_pos):
		
		# Get vector from eye to target
		r_tgt_vector = r_tgt_pos - r_eye_pos

		tgt_distance = torch.linalg.norm(r_tgt_vector, dim=-1, keepdim=True)

		r_tgt_direction = r_tgt_vector / (tgt_distance + 1e-8) # relative to root frame

		return r_tgt_direction, tgt_distance
	

	def reset(self):
		self._tgt_pos = None
		self._eye_pos = None
		self._eye_quat = None
		self._mask = None
		self._tgt_pos_2d = None
		self._proj_angle = None
		self._in_front = None

	@property
	def target_pos(self):
		if self._tgt_pos is None:
			raise ValueError("Target position is not set")
		return self._tgt_pos
	
	@target_pos.setter
	def target_pos(self, target_pos: torch.Tensor):
		self._tgt_pos =  torch.atleast_2d(target_pos.to(dtype=torch.float32))

	@property
	def eye_pos(self):
		if self._eye_pos is None:
			raise ValueError("Eye position is not set")
		return self._eye_pos
	
	@eye_pos.setter
	def eye_pos(self, eye_pos: torch.Tensor):
		self._eye_pos =  torch.atleast_2d(eye_pos.to(dtype=torch.float32))

	@property
	def eye_quat(self):
		if self._eye_quat is None:
			raise ValueError("Eye quaternion is not set")
		return self._eye_quat
	
	@eye_quat.setter
	def eye_quat(self, eye_quat: torch.Tensor):
		self._eye_quat =  torch.atleast_2d(eye_quat.to(dtype=torch.float32))

	@property
	def mask(self):
		if self._mask is None:
			raise ValueError("Mask is not set")
		return self._mask
	
	@mask.setter
	def mask(self, mask: torch.BoolTensor):
		raise ValueError("Setting the mask directly is not allowed")
	
	@property
	def projection_angle(self):
		"""Angle of the target from the eye, in degrees"""
		
		if self._proj_angle is None:
			raise ValueError("Projection angle not was not computed (yet?)")
		return self._proj_angle
	
	@projection_angle.setter
	def projection_angle(self, projection_angle: torch.Tensor):
		raise ValueError("Setting the projection angle directly is not allowed")

	@property
	def target_pos_2d(self) -> torch.Tensor:

		if self._tgt_pos_2d is None:
			raise ValueError("Target position 2D is not set")
		return self._tgt_pos_2d
	
	@target_pos_2d.setter
	def target_pos_2d(self, target_pos_2d: torch.Tensor):
		raise ValueError("Setting target position 2D directily is not allowed")
	
	@property
	def normalized_target_pos_2d(self) -> torch.Tensor:
		"""
		Return the normalized position of the target in the 2D eye frame
		
		Note that only the valid points will stay within the [-1, 1] range,
		while invalid points will lie outside of it.
		"""

		return 2 * self.target_pos_2d / self._lims.to(device=self.target_pos_2d.device) - 1
	
	@normalized_target_pos_2d.setter
	def normalized_target_pos_2d(self, normalized_target_pos_2d: torch.Tensor):
		raise ValueError("Setting normalized target position 2D directily is not allowed")
	

	@property
	def relative_target_direction(self) -> torch.Tensor:
		if self._r_tgt_direction is None:
			raise ValueError("Relative target direction is not set")
		return self._r_tgt_direction
	
	@relative_target_direction.setter
	def relative_target_direction(self, r_tgt_direction: torch.Tensor):
		raise ValueError("Setting relative target direction directily is not allowed")
	
	@property
	def relative_target_vector(self) -> torch.Tensor:
		if self._r_tgt_direction is None or self._tgt_distance is None:
			raise ValueError("Relative target vector is not set")
		return self._r_tgt_direction * self._tgt_distance
	
	@relative_target_vector.setter
	def relative_target_vector(self, r_tgt_vector: torch.Tensor):
		raise ValueError("Setting relative target vector directily is not allowed")
	

# --- Lightning --- #

class _LightningModule(pl.LightningModule):
	"""A base class for Lightning modules with a custom logger."""

	def __init__(self, 
				optimizer: Type[torch.optim.Optimizer],
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],  *args, **kwargs):
		super().__init__()

		self.module = torch.nn.Identity()
		
		# store optimizer class separately to avoid shadowing the `_optim` method
		self._optimizer_class = optimizer
		self._lr_scheduler = lr_scheduler

		self.save_hyperparameters({"optimizer": optimizer, "lr_scheduler": lr_scheduler})

		self.training_step 		= partial(self._step, stage="train", _maybe_optim=self._optim)
		self.validation_step 	= partial(self._step, stage="val")
		self.test_step 			= partial(self._step, stage="test")

		self._forward = self.forward
	
	def setup(self, stage):

		logging.debug(f"### Module setup for stage {stage} ###")

		dl: bbr.training.datamodule.WrapperReplayBufferEnsemble # pl.LightningDataModule
		#if stage == "fit":
		#	dl = self.trainer.datamodule.train_dataloader()
		if stage in ["fit", "validate"]:
			dl = self.trainer.datamodule.val_dataloader()
		elif stage == "test":
			dl = self.trainer.datamodule.test_dataloader()

		batch: TensorDict = next(iter(dl))

		logging.debug(f"\tBatch Collected: {batch.shape}")
		logging.debug(batch)

		# In this moment the model and dataloader might be on different devices
		# note that self.device does not reflect the actual device of the params yet
		device = next(iter(self.parameters())).device
		batch = batch.to(device)

		with torch.no_grad():
			self.forward(batch) # init lazy modules
		logging.debug(f"\tForward pass executed")
		logging.debug(self)

		# reset dl
		#ex = False
		#for idx, x in enumerate(dl):
		#	for sid, sampler in enumerate(dl.sampler):
		#		if sampler.ran_out:
		#			ex = True
		#	if ex: break

		#print("======================")

		return super().setup(stage)
	
	def _step(self, batch: TensorDict, batch_idx, stage: str, 
		   		_maybe_optim: Callable[[torch.Tensor], None] = lambda loss: None) -> Dict[str, torch.Tensor]:
		"""Generic step for training, validation and testing."""

		batch = self(batch)
		loss, loss_dict = self._compute_loss(batch)
		_maybe_optim(loss)
		for _l in loss_dict.values():
			_l.detach_()
		self._log_loss(loss.detach(), loss_dict, stage) # log detached loss

		# return log still attached to computation graph for auto optim
		return self._step_return(loss, loss_dict, batch)
	
	def _optim(self, loss: torch.Tensor):

		"""Not implemented unless the module is set to manual optimization."""
		return

	def _log_loss(self, loss, loss_dict, stage):

		# sync_dist = (stage in ("val", "test"))
		sync_dist = True
		
		self.log(f'{stage}_loss/loss', loss, sync_dist=sync_dist)
		#for out_k, l in loss_dict.items():
		#	self.log(f'{stage}_loss/{out_k if isinstance(out_k, str) else "/".join(out_k)}', l, sync_dist=sync_dist)


	def configure_optimizers(self):
		optimizer = self._optimizer_class(self.parameters())
		lr_scheduler = self._lr_scheduler(optimizer)

		return {"optimizer": optimizer, 
				"lr_scheduler": {
					"scheduler": lr_scheduler,
					"interval": "epoch",
					"frequency": 1,
					"monitor": "val_loss/loss",
					"strict": False # wait for val_loss to be available without stopping training
					}
				}

	def forward(self, x: TensorDict) -> TensorDict:
		x = self.module(x)
		return x

	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		"""Compute the loss given the input tensor dictionary.

		Returns the batch loss and a dictionary of individual losses, useful - gor example-
		to later log individual components of loss.
		"""

		logging.warning("Using non implemented _compute_loss method")
		return torch.empty((0)), {}

	def _step_return(self, loss: torch.Tensor, loss_dict: TensorDict, batch: TensorDict) -> Dict[str, torch.Tensor]:
		return {"loss": loss}
	
@torch.no_grad()
def concat_all_gather(tensor):
	"""
	Performs all_gather operation on the provided tensors.
	*** Warning ***: torch.distributed.all_gather has no gradient.
	"""
	if not torch.distributed.is_available() or not torch.distributed.is_initialized():
		return tensor

	world_size = torch.distributed.get_world_size()
	if world_size == 1:
		return tensor
	
	tensors_gather = [torch.empty_like(tensor) for _ in range(world_size)]

	torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

	return torch.cat(tensors_gather, dim=0)

def get_trained_module(
		project_name: str, run_id: str, entity_name: str,
		checkpoint_path: str, 
		transforms_name: List[str] = [],
		freeze_module: bool = True
	) -> Tuple[pl.LightningModule, T.Transform]:

	def _init_transforms(cfg_transforms: Dict, ordered_trsf_list: List):
		
		for name, trsf in cfg_transforms.items():
			if "in_keys" in trsf:
				trsf["in_keys"] 	= convert_keylist_tuple(trsf["in_keys"])
			if "out_keys" in trsf:
				trsf["out_keys"] 	= convert_keylist_tuple(trsf["out_keys"])
			if "_args_" in trsf:
				trsf["_args_"] 		= convert_keylist_tuple(trsf["_args_"])

			if "dtype" in trsf:
				trsf["dtype"]		= convert_cfg_type(trsf["dtype"])

		trsf_dict = OmegaConf.create({name: cfg_transforms[name] for name in ordered_trsf_list if name in cfg_transforms})

		return instantiate_transforms(trsf_dict)

	cfg = get_wandb_config(project_name, entity_name, run_id)

	convert_all_keys_tuple(cfg["module"], "_keys")

	module: pl.LightningModule = hydra.utils.instantiate(cfg["module"], load_path=None) # avoid loading weights as they will already be loaded frm load_state_dict
	#self.module.load_from_checkpoint(ckpt_path)

	if checkpoint_path is not None:
		ckpt_path = find_checkpoint(checkpoint_path)

		sd = torch.load(ckpt_path, weights_only=False)
		logging.info(f"Loading checkpoint from {ckpt_path}")
		
		module.load_state_dict(sd['state_dict'], strict=False)
	else:
		logging.warning(f"No checkpoint set, using a random network")

	if freeze_module:
		module.freeze()
		module.eval()

	# 4. load transforms
	transforms = _init_transforms(cfg["transforms"], transforms_name)

	return module, transforms
	
		