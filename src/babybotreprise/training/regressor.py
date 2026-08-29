import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict, NestedKey, unravel_key
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.utils import (
	_LightningModule, ObjectVisibleChecker, 
    get_wandb_config, replace_cfg_targetpath, 
	find_checkpoint, order_td_modules
)

from typing import Type, List, Dict, Tuple, OrderedDict, Optional
import logging
import os
import hydra
from functools import partial
from omegaconf import DictConfig

class LitRegressor(_LightningModule):
	def __init__(self, 
				project_name: str, run_id: str, entity_name: str,
				embedding_key: str | Tuple[str, str],
				load_path: str, 
				heads: Dict[str, TensorDictModule],
				optimizer: Type[torch.optim.Optimizer],
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				#head_in_keys: NestedKey,
				#head_out_keys: NestedKey,
				train_backbone: bool = False,
				loss: nn.Module = nn.MSELoss,
				normalize_target: bool = False,
				target_loc: Optional[float | List] = None,
				target_scale: Optional[float | List] = None,
				*args, **kwargs):
		
		super().__init__(optimizer=optimizer, lr_scheduler=lr_scheduler)

		self.save_hyperparameters(ignore=["heads", "loss"])

		cfg = get_wandb_config(project_name, entity_name, run_id)

		# TAPULLO
		try:
			replace_cfg_targetpath(cfg, key="module.loss", old_subpath="simclr_tt", new_subpath="losses")
		except KeyError:
			pass
		try:
			replace_cfg_targetpath(cfg, key="module.loss.contrastive_loss", old_subpath="simclr_tt", new_subpath="losses")
		except KeyError:
			pass

		backbone: pl.LightningModule = hydra.utils.instantiate(cfg["module"])

		if load_path is None:
			logging.info("Got null load_path, skipping loading the backbone state dict")

		else:
			ckpt_path = find_checkpoint(load_path)

			logging.info(f"Loading checkpoint from {ckpt_path}")

			try:
				torch.serialization.add_safe_globals([partial])
				sd = torch.load(ckpt_path, weights_only=True)
			except Exception as e:
				logging.warning("Error encountered when loading the state dict: "+str(e)+"\nRetrying loading with weights_only=False...")
				sd = torch.load(ckpt_path, weights_only=False)

			try:
				backbone.load_state_dict(sd['state_dict'], strict=True)
			except KeyError as e:
				logging.warning(f"Failed to load backbone state dict due to error: {e}; retrying with non-strict state dict loading.")
				backbone.load_state_dict(sd['state_dict'], strict=False)
		
		if not train_backbone:
			backbone.freeze()
		else:
			if load_path is not None:
				logging.warning(f"Resuming training from {load_path}: note that this will update the backbone weights.")
			else:
				logging.info(f"Training the full network from scratch (backbone + projector)")


		self.target_keys = [] # used to compute loss

		# Double check that modules are ordered based on their keys
		heads = order_td_modules(heads)
		
		#tgt_keys = []
		self.head_in_keys = list(heads.values())[0].in_keys
		self.out_keys = list(heads.values())[-1].out_keys
		for ok in self.out_keys:
			_tk = list(ok)
			_tk[0] = "input"
			self.target_keys.append(tuple(_tk))
		
		self._prepare(*args, **kwargs)

		self.embedding_key = embedding_key

		self.module = self._make_module(embedding_key, backbone, heads)

		# --- #

		self.loss = loss

		# --- #
		self.is_target_normalized = False

		self._maybe_normalize_target = lambda y: y
		self._maybe_unnormalize_output = lambda y : y

		self.loss_out_keys = self.out_keys
		self.loss_target_keys = self.target_keys

		if normalize_target:
			self.is_target_normalized = True
			assert target_loc is not None and target_scale is not None, "Target loc and scale should be provided if the target has to be normalized"

			self.register_buffer("target_loc", torch.as_tensor(target_loc))
			self.register_buffer("target_scale", torch.as_tensor(target_scale))
			#self.target_loc = torch.nn.parameter.Buffer(torch.as_tensor(target_loc, device=self.device))
			#self.target_scale = torch.as_tensor(target_scale, device=self.device)

			self._maybe_normalize_target = partial(self._normalize_target, eps=1e-4)
			self._maybe_unnormalize_output = self._unnormalize_output

			self.loss_out_keys = [("normed", *list(out_key)) for out_key in self.out_keys]
			self.loss_tgt_keys = [("normed", *list(tgt_key)) for tgt_key in self.target_keys]

			# TODO:
			# modify forward so that td[out_key] actually contains the unnormalized version,
			# whilst 

	def forward(self, x: TensorDict):

		x = self.module(x)

		# Create non-normalized copy at the out key, to be used for the loss computation
		x = self._maybe_unnormalize_output(x)


		return x


	def _prepare(self, *args, **kwargs):
		pass

	def _make_module(self, embedding_key: NestedKey, backbone: TensorDictModule, heads: TensorDictModule) -> TensorDictSequential:

		#embedding_key = tuple(embedding_key) if not isinstance(embedding_key, tuple) else embedding_key


		clean_ek = []
		for ek in embedding_key:
			clean_ek.append(tuple(ek) if not isinstance(ek, tuple) else ek)


		partial_backbone: TensorDictSequential = backbone.module.select_subsequence(out_keys=clean_ek)

		proj_heads = TensorDictSequential(OrderedDict(heads))

		return TensorDictSequential({"backbone": partial_backbone, "head": proj_heads})


	def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

		x = self._maybe_normalize_target(x)
		loss = 0
		all_losses = {}
		for tgt_k, out_k in zip(self.loss_target_keys, self.loss_out_keys):
			unreduced_l = self.loss(x[out_k], x[tgt_k].detach()) # detach just to be sure

			loss +=  unreduced_l.mean() / len(self.out_keys)
			all_losses["loss_"+'_'.join(out_k)] = unreduced_l.mean(dim=0).detach()
		
		return loss, all_losses
	

	def _step_return(self, loss: torch.Tensor, loss_dict: TensorDict | Dict[str, torch.Tensor], batch: TensorDict) -> Dict[str, torch.Tensor]:
		d = {}
		d.update({"loss": loss})
		d.update(loss_dict)

		return d


	def _normalize_target(self, x, eps=1e-3):
		
		for tgt_k, loss_tgt_k in zip(self.target_keys, self.loss_target_keys):
			x[loss_tgt_k] = (x[tgt_k] -  self.target_loc) / (self.target_scale + eps)

		return x

	def _unnormalize_output(self, x: TensorDict):
		#for out_key in self.out_keys:
		#	y[out_key] = self.target_scale * (y[out_key] + self.target_loc)

		for out_k, loss_out_k in zip(self.out_keys, self.loss_out_keys):
			x[loss_out_k] = x[out_k]
			x[out_k] = self.target_scale * x[out_k] + self.target_loc # substitute with unnorm value

		return x

class MaskedRegressor(LitRegressor):
	"""
	Differently from other implementations, here the input batch (and the loss) is masked so that only
	those observations in which the toy is visible are kept, to avoid trying to regress to values that would
	not be contained in the 
	"""
	
	def __init__(self, 
				project_name: str, run_id: str, entity_name: str,
				embedding_key: str | Tuple[str, str],
				load_path: str, 
				heads: Dict[str, TensorDictModule],
				optimizer: Type[torch.optim.Optimizer],
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				vis_checker_params: Dict = {},
				mapping_key: str | Tuple[str, str] = "toy",
				*args, **kwargs):

		super().__init__(project_name=project_name, 
						 run_id=run_id, entity_name=entity_name, 
						 embedding_key=embedding_key, 
						 load_path=load_path, heads=heads, 
						 optimizer=optimizer, lr_scheduler=lr_scheduler, 
						 *args, **kwargs)

		# get dominant eye from backbone, to make sure the projection is aligned with the input 
		# NOTE: only use one eye here
		self.dominant_eye = None
		for k in self.module["backbone"].in_keys:
			if "left" in k[1]:
				self.dominant_eye = "left"
				break
			elif "right" in k[1]:
				self.dominant_eye = "right"
				# overload with left if both present
				
		if not self.dominant_eye:
			raise ValueError(f"No laterality for vision observation found in the in_keys of the backbone: {self.module['backbone'].in_keys}")
		
		assert isinstance(mapping_key, str) or isinstance(mapping_key, tuple), f"Expected the mapping key as either a string or a tuple of strings, got {type(mapping_key)} instead" 
		self.mapping_key = mapping_key
		self._wrapped_mkey = list(self.mapping_key) if not isinstance(self.mapping_key, str) else [self.mapping_key]
		
		self._pos3d_key = tuple(self._wrapped_mkey + ["xpos"])
		self._tgt_key = None

		self.vis_checker = ObjectVisibleChecker(**vis_checker_params)
		self._vis_checker_param_name = None
	
	def forward(self, x: TensorDict) -> TensorDict:

		# 0. update values for masking
		self.vis_checker.target_pos = x[self._pos3d_key]
		self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
		self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]

		# 1. project 3d onto 2d plane
		self.vis_checker.compute_plane_projection()
		
		# 2. compute mask
		self.vis_checker.compute_mask()

		# 2. get ouput
		x = self.module(x)

		# 3. set the (normalized) 2D position for each frame
		x = x.set(self._tgt_key, getattr(self.vis_checker, self._vis_checker_param_name))

		# 4. set the mask
		x = x.set("mask", self.vis_checker.mask)

		self.vis_checker.reset()

		return x
	
	def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

		loss = 0
		all_losses = {}

		mask = x["mask"] #.float()

		for tgt_k, out_k in zip(self.target_keys, self.out_keys):

			if mask.sum() == 0:
				# Catch the case in which we have no visible targets, returning a 0 loss
				# to effectively have 0 backprop    
				red_loss = (x[out_k] * 0).sum()
			else:
				unred_loss = nn.functional.l1_loss(self._maybe_normalize_target(x[tgt_k]), x[out_k], reduction="none").mean(dim=-1) # avg across x,y position
				masked_loss = unred_loss[mask]
				red_loss = masked_loss.mean()

				all_losses[tuple(list(out_k)+["mean"])] = red_loss.detach()
				all_losses[tuple(list(out_k)+["std"])] 	= masked_loss.std().detach()
				all_losses[tuple(list(out_k)+["max"])] 	= masked_loss.max().detach()


			loss +=  red_loss / len(self.out_keys)
		
		return loss, all_losses

class Pos2DRegressor(MaskedRegressor):

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)

		self._tgt_key = tuple(["input"] + self._wrapped_mkey + ["pos2d"])
		self._vis_checker_param_name = "normalized_target_pos_2d"

#class Pos3DRegressor(MaskedRegressor):
#
#	def __init__(self, *args, **kwargs):
#		super().__init__(*args, **kwargs)
#
#		self._tgt_key = tuple(["input"] + self._wrapped_mkey + ["eyevec"])
#		self._vis_checker_param_name = "relative_target_vector"


class Pos3DRegressor(Pos2DRegressor):

	def __init__(self, 
				project_name: str, run_id: str, entity_name: str,
				embedding_key: str | Tuple[str, str],
				load_path: str, 
				heads: Dict[str, TensorDictModule],
				optimizer: Type[torch.optim.Optimizer],
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				vis_checker_params: Dict = {},
				mapping_key: str | Tuple[str, str] = "toy",
				*args, **kwargs):

		super().__init__(
			project_name, run_id, entity_name,
			embedding_key,
			load_path, 
			heads,
			optimizer,
			lr_scheduler,
			vis_checker_params,
			mapping_key 
			*args, **kwargs
		)

		_pos3dk = list(self._pos3d_key)
		_pos3dk[-1] = "eye-dist"

		self._dist3d_key = tuple(_pos3dk)


	
	def forward(self, x: TensorDict) -> TensorDict:

		# 0. update values for masking
		self.vis_checker.target_pos = x[self._pos3d_key]
		self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
		self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]

		# 1. project 3d onto 2d plane
		self.vis_checker.compute_plane_projection()
		
		# 2. compute mask
		self.vis_checker.compute_mask()

		# 2. get ouput
		x = self.module(x)

		# 3. set the (normalized) 2D position for each frame
		x = x.set(self._dist3d_key, self.vis_checker.relative_target_vector)

		# 4. set the mask
		x = x.set("mask", self.vis_checker.mask)

		self.vis_checker.reset()

		return x


class ToyVisibleClassifier(Pos2DRegressor):

	def forward(self, x: TensorDict) -> TensorDict:

		# 0. update values for masking
		self.vis_checker.target_pos = x["toy", "xpos"]
		self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
		self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]

		# 1. project 3d onto 2d plane
		self.vis_checker.compute_plane_projection()
		
		# 2. compute mask
		self.vis_checker.compute_mask()

		# 2. get ouput
		x = self.module(x)

		# 3. set the (normalized) 2D position for each frame
		x = x.set(("toy", "pos2d"), self.vis_checker.normalized_target_pos_2d)

		# 4. set the mask
		x = x.set(("input", "mask"), self.vis_checker.mask.int().unsqueeze(1))

		self.vis_checker.reset()

		return x

	def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

		loss = 0
		all_losses = {}

		tgt_mask = x["input",  "mask"].float()
		out_mask = x["output", "mask"].float()

		num_positives = tgt_mask.sum()
		num_negatives = len(tgt_mask)-num_positives
		class_weight = num_negatives/num_positives if num_positives > 0 else 1.0

		# Loss weighted to compensate class imbalances
		loss = nn.functional.binary_cross_entropy_with_logits(out_mask, tgt_mask, pos_weight=class_weight)
		
		return loss, all_losses
	
class LitMultimodalRegressor(LitRegressor):

	class MultimodalDropout(nn.Module):
		def __init__(self, in_keys: NestedKey, out_keys: NestedKey, probabilities: List):
			super().__init__()

			assert len(in_keys) == len(out_keys), f"IN keys and OUT keys should have the same number of elements, got in:{len(in_keys)} out{len(out_keys)}"
			assert len(in_keys) == len(probabilities), f"One probability per input key should be provided, got in:{len(in_keys)} and prob:{len(probabilities)}"

			self.in_keys = in_keys
			self.out_keys = out_keys
			self.p = probabilities

		def forward(self, x: TensorDictModule):
			if not self.training: return x

			_nonzeroed_keys = len(self.in_keys)

			_rnd = torch.rand(len(self.p))

			# NOTE: key permutation due to early break from the loop, to avoid the first 
			# modalities being set to 0 more often then the rest
			key_order = torch.randperm(len(self.in_keys))

			for idx in key_order:
				in_key = self.in_keys[idx]
				out_key = self.out_keys[idx]
				_p = self.p[idx]
				_r = _rnd[idx]

				obs = x.get(in_key, None)
				if _r < _p:
					obs = obs * 0
					_nonzeroed_keys -= 1

				x.set(out_key, obs)

				# Avoid setting all the keys to 0
				if _nonzeroed_keys <= 1:
					break
			return x

	def __init__(self, 
			  embedding_sizes: List[int] = [64, 32], 
			  modality_dropout: Optional[List[float]] = None,
			  *args, **kwargs):
		
		self.embedding_sizes = embedding_sizes if isinstance(embedding_sizes, (tuple, list)) else list(embedding_sizes)
		self.modality_dropout = modality_dropout

		super().__init__(*args, **kwargs)

	def _make_module(self, embedding_key:  List[NestedKey], backbone: TensorDictModule, heads: TensorDictModule) -> TensorDictSequential:
		"""Differently from `LitRegressor`, here embedding_key is a List of NestedKey.

		The multimodality means that the input to the regressor net will be a concatenation of the embedding_keys (simple but effective).
		"""

		if not isinstance(embedding_key, list):
			raise TypeError(f"Expected embedding_key to be a list of NestedKey, got {type(embedding_key).__name__} instead")
		
		clean_ek = []
		for ek in embedding_key:
			clean_ek.append(tuple(ek) if not isinstance(ek, tuple) else ek)
		
		partial_backbone: TensorDictSequential = backbone.module.select_subsequence(out_keys=clean_ek)

		_heads = OrderedDict()

		_heads.update({f"layernorm-{k}": TensorDictModule(torch.nn.LayerNorm(s), in_keys=k, out_keys=k) for k, s in zip(clean_ek, self.embedding_sizes)})

		if len(clean_ek) > 1:
			if self.modality_dropout: # no sense in having dropout for 1 key only
				assert len(self.modality_dropout) == len(clean_ek), f"Got {len(self.modality_dropout)} dropout values for {len(clean_ek)} modality embeddings"

				_heads.update({
					"modality-dropout":
						self.MultimodalDropout(in_keys=clean_ek, out_keys=clean_ek, probabilities=self.modality_dropout)
				})
			_heads.update({
				"multimodal_concat": TensorDictModule(
					lambda vis, ppc : torch.cat((vis, ppc), 1), 
					in_keys=clean_ek,
					out_keys=self.head_in_keys)
			})
		else:
			_heads.update({
				"rename": TensorDictModule(
					lambda x: x,
					in_keys=clean_ek,
					out_keys=self.head_in_keys)
			})
		_heads.update(OrderedDict(heads))

		proj_heads = TensorDictSequential(_heads)

		return TensorDictSequential({"backbone": partial_backbone, "head": proj_heads})

class LitMaskedMultimodalRegressor(LitMultimodalRegressor):
	def __init__(self, vis_checker_params={}, mask_keys: Optional[NestedKey] = None, *args, **kwargs):
		
		self.vis_checker = ObjectVisibleChecker(**vis_checker_params)
		self.mask_keys = mask_keys

		super().__init__(*args, **kwargs)

		self.dominant_eye = None
		for k in self.module["backbone"].in_keys:
			if "left" in k[1]:
				self.dominant_eye = "left"
				break
			elif "right" in k[1]:
				self.dominant_eye = "right"
				# overload with left if both present
				
		if not self.dominant_eye:
			raise ValueError(f"No laterality for vision observation found in the in_keys of the backbone: {self.module['backbone'].in_keys}")
				

	def forward(self, x: TensorDict) -> TensorDict:

		x = super().forward(x)

		# If no explicit mask keys are provided consider the target as the thing
		# to project, mask is true only when the target is visible
		if self.mask_keys is None:
			for tgt_key, loss_tgt_key in zip(self.target_keys, self.loss_target_keys):
				self.vis_checker.reset()
				self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
				self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]
				self.vis_checker.target_pos = x[tgt_key]

				# 1. compute angle distance from optical axis
				self.vis_checker.compute_radial_distance() #compute_plane_projection()
				
				# 2. compute mask
				self.vis_checker.compute_mask()

				x.set(("mask", loss_tgt_key), self.vis_checker.mask)
		else:
		# Otherwise compute the intersection of the mask obtained by checking visibility
		# of each key
			mask = torch.ones(x.shape[0], device=x.device).bool()
			for mk in self.mask_keys:
				self.vis_checker.reset()
				self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
				self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]
				self.vis_checker.target_pos = x[mk]
					
				# 1. compute angle distance from optical axis
				self.vis_checker.compute_radial_distance() #compute_plane_projection()
				
				# 2. compute mask
				self.vis_checker.compute_mask()

				mask = mask & self.vis_checker.mask

			for loss_tgt_key in self.loss_target_keys:
				x.set(("mask", loss_tgt_key), mask)


		return x


	def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

		x = self._maybe_normalize_target(x)
		loss = 0
		all_losses = {}

		for tgt_k, out_k in zip(self.loss_target_keys, self.loss_out_keys):
			mask = x[("mask", tgt_k)]

			if mask.sum() == 0:
				# Catch the case in which we have no visible targets, returning a 0 loss
				# to effectively have 0 backprop    
				red_loss = (x[out_k] * 0).sum()
			else:
				
				unreduced_loss = self.loss(x[out_k], x[tgt_k].detach()) # detach just to be sure

				masked_loss = unreduced_loss[mask]
				red_loss = masked_loss.mean()

				all_losses["loss_"+'_'.join(out_k)] = masked_loss.mean(dim=0).detach()
				all_losses["visible"+'_'.join(out_k)] = mask.detach().float().sum() / mask.shape[0]


			loss +=  red_loss / len(self.out_keys)
		
		return loss, all_losses


class LitCrossmodalRegressor(LitRegressor):
	def forward(self, x):
		# add explicit regerence as target to modality
		x = super().forward(x)
	
		for emb_key in self.embedding_key:
			x[unravel_key(("input", emb_key))] = x[emb_key].detach()

		return x

class LitMultimodalRegressorExtra(LitMultimodalRegressor):
	# if there are head_in_keys that starts with "input" append a normalization head to them (BatchNorm1d)

	def __init__(self, 
			input_features_normalizer: torch.nn.Module,
			extra_input_keys: NestedKey,
			*args, **kwargs):

			self.save_hyperparameters(ignore=['input_features_normalizer'])
			super().__init__(*args, **kwargs, input_features_normalizer=input_features_normalizer, extra_input_keys=extra_input_keys)

	def _prepare(self, input_features_normalizer, extra_input_keys, *args, **kwargs):
			self.__dict__["input_features_normalizer"] = input_features_normalizer
			self.extra_input_keys = extra_input_keys
		
	def _make_module(self, embedding_key:  List[NestedKey], backbone: TensorDictModule, heads: TensorDictModule) -> TensorDictSequential:
		"""Differently from `LitRegressor`, here embedding_key is a List of NestedKey.

		The multimodality means that the input to the regressor net will be a concatenation of the embedding_keys (simple but effective).
		"""

		if not isinstance(embedding_key, list):
			raise TypeError(f"Expected embedding_key to be a list of NestedKey, got {type(embedding_key).__name__} instead")
		
		clean_ek = []
		for ek in embedding_key:
			clean_ek.append(tuple(ek) if not isinstance(ek, tuple) else ek)
		
		partial_backbone: TensorDictSequential = backbone.module.select_subsequence(out_keys=clean_ek)

		_heads = OrderedDict()


		

		_heads.update({
			"extra_input_concat": TensorDictModule(
				lambda *modalities : torch.cat(modalities, 1), 
				in_keys=self.extra_input_keys,
				out_keys=[("input", "concat")]),

			"extra_input_norm": TensorDictModule(
				self.input_features_normalizer,
				in_keys=[("input", "concat")],
				out_keys=[("input", "normed")]),

			"multimodal_concat": TensorDictModule(
				lambda *modalities : torch.cat(modalities, 1), 
				in_keys=clean_ek + [("input", "normed")],
				out_keys=self.head_in_keys)
		})
		_heads.update(OrderedDict(heads))

		proj_heads = TensorDictSequential(_heads)

		return TensorDictSequential({"backbone": partial_backbone, "head": proj_heads})
