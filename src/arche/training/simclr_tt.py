"""This module presents multiple implementations of Contrastive Learning networks.

Most of them are trained using time and/or modality as an "augmentation".
The structure is inspired by SimCLR [1], with a Query branch and a copy Key branch
potentially subjected to stop gradients and EMA to increase stability. 

[1] Chen, Ting, et al. “A Simple Framework for Contrastive Learning of Visual Representations.” 
	Proceedings of the 37th International Conference on Machine Learning, 2020, pp. 1597–607. 
	proceedings.mlr.press, https://proceedings.mlr.press/v119/chen20j.html.

"""

import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


from torchrl.envs.transforms import CatTensors
from functools import partial

from typing import Dict, Optional, List, Tuple

from typing import Type, OrderedDict
import copy
from perla.training.utils import _LightningModule
from perla.training.losses import _Contrastive_Loss
import logging
from contextlib import nullcontext


"""
Look here https://pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema
for a torch lib implementation of EMA
"""

class _Lit_SimCLR_TT(_LightningModule):
	"""The base class for a LightingModule implementing Contrastive Learning Through Time.
	
	In SimCLR approach each input signal is first encoded into a lower-dimensional hidden representation (h),
	and then this is projected into a different space (z) where the contrastive loss is applied.

	[obs] 	-> Encoder -> [h] 	-> Projector -> [z]
																							 | 
																							 v
																							 Loss_function -> [loss]
																							 ^
																							 |
	[obs'] 	-> Encoder -> [h'] 	-> Projector -> [z'] 
	"""
	
	FCN_NAME = "projector"

	def __init__(self, 
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer],
				 projector_optimizer: Type[torch.optim.Optimizer] = None,
				 **kwargs):

		super().__init__(optimizer=optimizer,
						 lr_scheduler=lr_scheduler)
		# Switch to manual optimization to allow for separate optimizers for encoder and projector
		self.automatic_optimization = False
		self.save_hyperparameters(
			{"optimizer": optimizer, "projector_optimizer": projector_optimizer, "lr_scheduler": lr_scheduler}, 
			ignore=["loss"])

		# store loss
		self.loss = loss

		# optimizer classes and kwargs for later optimizer construction
		self._optimizer_class = optimizer
		self._projector_optimizer_class = projector_optimizer if projector_optimizer is not None else optimizer

	@property
	def is_training(self):
		try :
			return self.trainer.training
		except RuntimeError:
			return False

	def configure_optimizers(self):
		"""Create separate optimizers for encoder-like and projector-like modules.

		Heuristic: module name containing 'projector' is treated as projector; module
		name containing 'encoder' treated as encoder. If no projector params found,
		fall back to a single optimizer for all trainable parameters.
		"""
		enc_params = []
		proj_params = []


		# inspect all submodules once, removing duplicate modules from traversal
		for name, param in self.named_parameters():
			if not param.requires_grad:
				continue

			if self.FCN_NAME in name:
				proj_params.append(param)
			
			else: # put everything that does not match the "projector" in the same param group of the encoder
				enc_params.append(param)
		   

		opt_enc = self._optimizer_class(params=enc_params)

		# fallback: single optimizer if no projector params found
		if len(proj_params) == 0:
			return [opt_enc,]
		
		opt_proj = self._projector_optimizer_class(params=proj_params)

		# TODO: add support for separate lr schedulers for encoder and projector
		opts = [opt_enc, opt_proj]
		lr_scheduler_configs = [{
					"scheduler": opt,
					"interval": "epoch",
					"frequency": 1,
					"monitor": "val_loss/loss",
					"strict": False # wait for val_loss to be available without stopping training
					} for opt in opts]
		#

		return opts #, lr_scheduler_configs
		
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
			
		return self.loss(x[("embedding", "zq")], x[("embedding", "zk")]), {}

	def _optim(self, loss: torch.Tensor):
		opts = self.optimizers()
		for opt in opts:
			opt.zero_grad()
		
		self.manual_backward(loss)

		for opt in opts:
			opt.step()

	def _step_return(self, loss: torch.Tensor, loss_dict: TensorDict, batch: TensorDict) -> Dict[str, torch.Tensor]:
		# Generic version for any number of modalities

		out = {f"features_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "h"}
		out.update({f"projection_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "z"})
		out.update({"trajectory": batch[("index","buffer_ids")].detach().cpu(), "index": batch[("index","index")].detach().cpu()})
		out.update({"loss": loss})
		
		return out
	
	def forward(self, x: TensorDict) -> TensorDict:
		raise NotImplementedError("Using non implemented forward method")
	
def get_eye_encoder(vis_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
						dominant_eye: str = "left", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> Dict[str, TensorDictModule]:
	"""Function to generate the visual encoding branch of a CL architecture.

	Args:
		vis_encoder (nn.Module): the module transforming input images into lower-dimensional representations
		projector (nn.Module): the projector 
		module_wrapper (nn.Module | None): potentially wrap the `vis_encoder` in another module 
		dominant_eye (str): defines the input key for the vision encoder ("left", "right", "both"); 
			if "both", binocular images are concatenated 
		suffix (str | None): suffix for the name of the embeddings, shared by 'h' and 'z'; exclusive with `h_suffix` and `z_suffix`
		h_suffix (str | None): suffix for the name of the hidden embedding, the product of the encoder 
		z_suffix (str | None): suffix for the name of the projected embedding, the product of the projector

	Returns:
		eyes_encoder (OrderedDict[str, TensorDictModule]): the sequential named list of the Encoder and the Projector.
	"""

		
	assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
		"Either provide suffix or h_suffix and z_suffix separately"
	H = "h"+ (suffix if h_suffix is None else h_suffix)
	Z = "z"+ (suffix if z_suffix is None else z_suffix)

	if module_wrapper is None:
		module_wrapper = lambda x: x

	eyes_encoder = OrderedDict()

	if dominant_eye not in ["left", "right"]:
		eyes_encoder.update({
			"cat_eyes": CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), del_keys=False),
			"vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eyes")], out_keys=[("embedding", H)]),
		})
	else:
		eyes_encoder.update({
			"vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eye_"+dominant_eye)], out_keys=[("embedding", H)]),
		})

	if projector is not None:
		eyes_encoder.update({
				"vis_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
			})
	
	return eyes_encoder

def get_ppc_encoder(ppc_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
						ppc_key: str = "qpos", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> List[TensorDictModule]:
	
	assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
		"Either provide suffix or h_suffix and z_suffix separately"

	H = "h"+ (suffix if h_suffix is None else h_suffix)
	Z = "z"+ (suffix if z_suffix is None else z_suffix)

	if module_wrapper is None:
		module_wrapper = lambda x: x

	ppc_encoder_modules = OrderedDict({
		"ppc_encoder": TensorDictModule(module_wrapper(ppc_encoder), in_keys=[("input", ppc_key)], out_keys=[("embedding", H)])
	})

	if projector is not None:
		ppc_encoder_modules.update({
			"ppc_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
		})
	
	return ppc_encoder_modules

@torch.no_grad()
def set_td_batchsize(td: TensorDict, batch_size: int):

	td.batch_size = batch_size

	for k, v in td.items():
		if isinstance(v, TensorDict):
			set_td_batchsize(v, batch_size)


class _Lit_SimCLR_TT_Twin(_Lit_SimCLR_TT):
	"""An extension of _Lit_SimCLR_TT that explicitly defines the network as a pair of networks (Query and Key) per input modality.

	This is the generic interface, operating on any number of modalities, potentially weighting them differntly in the loss.
	Uses teh dictionary `BRANCH_KEYS` to define which modalities a branch operates on which pairs is the loss computed on 
	(see subclasses implementations).
	"""

	BRANCH_KEYS = {}
	
	def __init__(self, 
			loss: _Contrastive_Loss | Dict[str, _Contrastive_Loss],
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
			optimizer: Type[torch.optim.Optimizer],
			detach_k_net: bool = False,
			W: Optional[Dict] = None,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):

		if isinstance(loss, _Contrastive_Loss):
			loss = {branch: loss for branch in self.BRANCH_KEYS}

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, **kwargs)

		self.save_hyperparameters({
			"lr_scheduler": lr_scheduler,
			"detach_k_net": detach_k_net})

		self._detach_k_net = detach_k_net
		# initialize weight dict for branches
		self._init_W(W)
		
		self._is_k_net_ema = k_net_ema_decay is not None and k_net_ema_decay > 0

		self.q_net: TensorDictModule = self._make_qnet(**kwargs)
		self.__dict__["_q_net_ema_ref"] = self.q_net # bypass module registration
		# (can differ from q_net when k_net is not an exact copy of q_net)

		self.k_net: TensorDictModule = self._make_knet(self.q_net, k_net_ema_decay, **kwargs)

		self._maybe_no_grad = torch.no_grad if self._detach_k_net else nullcontext


	def _step_return(self, loss: torch.Tensor, loss_dict: TensorDict, batch: TensorDict) -> Dict[str, torch.Tensor]:
		"""Generates detached copies of the intermediate representations to be used for logging."""
		# Generic version for any number of modalities

		out = {}

		for tgt_pair in self.BRANCH_KEYS.values():
			out.update({f"target_{key}": batch["embedding", key].detach().cpu() for key in tgt_pair})

		for key in batch[("embedding",)].keys():
			
			_type = "features" if key[0] == 'h' else 'projection'

			out[_type+"_"+key] = batch[("embedding", key)].detach().cpu()
			
		out.update({"trajectory": batch[("index","buffer_ids")].detach().cpu(), "index": batch[("index","index")].detach().cpu()})
		out.update({"loss": loss})
		
		return out
	

	def _init_W(self, W: Optional[Dict]):
		"""Initialize `self.W`.

		Priority:
		- explicit `W` argument
		- existing `self.W` attribute (possibly set at class level by subclass)
		- default to ones for each key in `BRANCH_KEYS` if available
		- otherwise empty dict
		"""
		if W is not None:
			if isinstance(W, dict):
				self.W = W
			else:
				if isinstance(W, (list, tuple)):
					raise ValueError("Unexpected loss weight W received as tuple or list. Accepted values are either numerical or dict")
				else:
					self.W = {b: W for b in self.BRANCH_KEYS}
		elif getattr(self, "W", None):
			# keep pre-set value (e.g., set at class-level by subclass)
			return
		elif self.BRANCH_KEYS:
			self.W = {b: 1 for b in self.BRANCH_KEYS}
		else:
			self.W = {}

	def _make_qnet(self, **kwargs) -> TensorDictModule:
		raise NotImplementedError("_make_qnet not implemented for _Lit_SimCLR_TT_Twin")
	
	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		if ema_decay is not None and ema_decay > 0:
			k_net = AveragedModel(
				q_net,
				multi_avg_fn=get_ema_multi_avg_fn(decay=ema_decay)
			)

		elif self._detach_k_net:
			# do not detach the original q_net, create a copy
			k_net = copy.deepcopy(q_net)
		else:
			k_net = q_net

		# NOTE: can set params due to lazy modules. Detaching is nevertheless handeld in the forward method.
		#if self._detach_k_net:
		#	# WARN: could unfreeze if "train" is ever called on the whole SimCLR instance. 
		#	# Keep the "torch.no_grad" in the forward to be sure. 
		#	for param in k_net.parameters():
		#		param.requires_grad_(False)

		return k_net
	
	@property
	def module(self):
		return self.q_net
	
	@module.setter
	def module(self, value):
		raise NotImplementedError("Setting module is not implemented for LitVis_SimCLR_TT")

	def setup(self, stage):
		
		self.q_net = self.q_net.to(self.device)
		self.k_net = self.k_net.to(self.device)

		out = super().setup(stage)
		if self._detach_k_net:
			self.k_net.requires_grad_(False)

		return out
	
	def forward(self, x: TensorDict):
		"""Generic loss function for a SimCLR-TT network.
		
		The `input` group of the tensordict is processed by the q_net, 
		while the `target` group by the k_net.
		In CLTT implementation `input` refers to the observation before the state transition,
		while `target` is the observation induced by the action, after the state transition.

		Args:
			x (TensorDict): the tensordict containing both the `input` and `target` observations.
		Returns:
			x (TensorDict): the input tensordict, with added the hidden and projected embeddings generated
				by the q_net and k_net.
		"""

		x_k = TensorDict(batch_size=x.batch_size, device=x.device)
		x_k["input"] = x["target"]

		if self._detach_k_net:
			x_k = x_k.detach()

		x = self.q_net(x)

		with self._maybe_no_grad():
			x_k = self.k_net(x_k)
			
		for k in x_k["embedding"].keys():
			if k[-1] == "q":
				new_k = k[:-1] + "k"
				x[("embedding", new_k)] = x_k[("embedding", k)]

		return x
	
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		# intramodal (left-left and right-right) and "intermodal" binocular losses
		metrics_keys = {}
		metrics_losses = {}

		h = x["embedding"]

		for branch, keys in self.BRANCH_KEYS.items():
			if keys[0] in h.keys() and keys[1] in h.keys():
				metrics_losses[branch] = self.loss[branch](h[keys[0]], h[keys[1]])
				metrics_keys[branch] = keys
		
		loss = 0
		for branch, _l in metrics_losses.items():
			loss += self.W[branch] * _l / len(metrics_losses)

		# combine with weights; mirror averaging used by LitVisPPC_SimCLR_TT
		return loss, metrics_losses
	
	def on_before_optimizer_step(self, optimizer):
		if self._is_k_net_ema:
			self._k_net_update()
		
	def _k_net_update(self):
		"""Update the parameters of the k_net if needed"""

		self.k_net.update_parameters(self._q_net_ema_ref)

	
class LitVis_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""A SimCLR-TT module using only vision information."""

	BRANCH_KEYS = {"vis": ("zq","zk")}

	def __init__(self, 
				 vis_encoder: nn.Module,
				 projector: nn.Module,
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer], 
				 detach_k_net: bool = False,
				 dominant_eye: str = "left",
				 **kwargs):

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, projector=projector, dominant_eye=dominant_eye,
						  **kwargs)

		self.save_hyperparameters({"dominant_eye": dominant_eye})

	def _make_qnet(self, vis_encoder, projector,module_wrapper=None, dominant_eye="left",  **kwargs) -> TensorDictModule:
		_modules = get_eye_encoder(vis_encoder, projector,module_wrapper=module_wrapper, dominant_eye=dominant_eye, suffix="q")
		return TensorDictSequential(_modules)

class LitPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""A SimCLR-TT module using only proprioception information."""

	BRANCH_KEYS = {"ppc": ("zq","zk")}

	def __init__(self,
				 ppc_encoder: nn.Module,
				 projector: nn.Module,
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer], 
				 detach_k_net: bool = False,
				 ppc_key: str = "qpos",
				 **kwargs):
		
		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net, 
						 ppc_encoder=ppc_encoder, projector=projector,
						 **kwargs)
	
	def _make_qnet(self, ppc_encoder, projector, ppc_key="qpos", **kwargs) -> TensorDictModule:
		return TensorDictSequential(
			get_ppc_encoder(ppc_encoder, projector, module_wrapper=None, ppc_key=ppc_key, suffix="q"),
		)


class LitVisPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	SimCLR for proprioception + vision through time.
	This module contains a SimCLR "twin" net for each modality (vision and proprioception).
	The loss is computed by aligning the embeddings across both modality and time.
	[z_vis_t x z_ppc_t, z_vis_t+1 x z_ppc_t+1, z_vis_t x z_vis_t+1, z_ppc_t x z_ppc_t+1]

	```
	[vision] -> Encoder -> [hvq] -> Projector -> [zvq] 	-> Intra_Loss <- [zvk]  <- ...
															 └> Projector -> [zvsq] -> Inter_Loss <- [zpsq] <- ...
	```

	See Yuan, Xin,et al.,  “Multimodal Contrastive Training for Visual Representation Learning,” 6995–7004, 2021
	for an impementation of a multimodal contrastive loss, using different projection heads for inter and intra
	modal comparison.

	"""

	
	BRANCH_KEYS = {
			"vis": ("zvq","zvk"),
			"ppc": ("zpq","zpk"),
			"inter": ("zvsq","zpsq"),
			"inter_next": ("zvsk","zpsk")
	}

	UNI_KEYS = ["vis", "ppc"]
	MUL_KEYS = ["inter", "inter_next"]

	def __init__(self, 
				loss: _Contrastive_Loss, 
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				optimizer: Type[torch.optim.Optimizer], 
				vis_encoder: nn.Module,
				vis_projector: nn.Module,
				ppc_encoder: nn.Module,
				ppc_projector: nn.Module,
				vis2shared_projector: nn.Module,
				ppc2shared_projector: nn.Module,
				ppc_key: str = "qpos",
				dominant_eye: str = "left",
				detach_k_net = False,
				intramodal_weight: float = 1.0,
				intermodal_weight: float = 1.0,
				**kwargs):
				  
		W = {}
		W.update({b: intramodal_weight for b in self.UNI_KEYS})
		W.update({b: intermodal_weight for b in self.MUL_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 vis2shared_projector=vis2shared_projector, ppc2shared_projector=ppc2shared_projector,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 W=W,
						 **kwargs)
		
	

	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   vis2shared_projector, ppc2shared_projector,
				   module_wrapper=None, **kwargs):
		"""The q_net is composed of two unimodal encoders and four projectors, two per hiddern embedding.

		The hidden embeddings are projected to be contrasted both with their original modality and with the other one.
		"""
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()
		# Vision branch + intra modality projector
		_vis_proj = vis_projector if self.W["vis"] != 0 else None
		_modules.update(
			get_eye_encoder(vis_encoder, _vis_proj,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq"),
		)
		# Proprioception branch + intra modality projector
		_ppc_proj = ppc_projector if self.W["ppc"] != 0 else None
		_modules.update(
			get_ppc_encoder(ppc_encoder, _ppc_proj,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)
		
		# Vsion-to-proprio inter-modality projector
		if vis2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"vis2shared_projector": TensorDictModule(vis2shared_projector, in_keys=[("embedding", "hvq")], out_keys=[("embedding", "zvsq")]),
			})

		# Proprio-to-vision inter-modality projector
		
		if ppc2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"ppc2shared_projector": TensorDictModule(ppc2shared_projector, in_keys=[("embedding", "hpq")], out_keys=[("embedding", "zpsq")]),
			})   

		return TensorDictSequential(_modules)
	

class LitVisPPC_Cross_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	SimCLR for proprioception + vision through time, across vision and propriocepion.

	The idea is to merge the embeddings of both modalities and align the projected version of this multimodal signal
	to the projection of the "next" step from the secondary network, instead of aligning the projected unimodal
	representations across modality directly.
	Note that the key representations are not reprojected, and are therefore used as positive/negative element
	for both unimodal and multimodal branches.

	```
	[vision] -> Encoder -> [hvq] -> Projector -> [zvq] 	-> Intra_Loss <- [zvk]  <- ...
															 |
															(+) -> Nonlinear -> [hsq] -> Projector -> [zvsq] -> Multi_Intra_Loss <- [zvk]
															 |                        └> Projector -> [zvpq] -> Multi_Intra_Loss <- [zpk]
															 |
								  ...	-> [hpq] -> ...	
	```	

	See an image of the architecture at `/media/simclr-tt-cross.png`.
	"""
	
	BRANCH_KEYS = {
			"vis": ("zvq","zvk"),
			"ppc": ("zpq","zpk"),
			"multi_vis": ("zvsq","zvk"),
			"multi_ppc": ("zpsq","zpk")
	}

	UNI_KEYS = ["vis", "ppc"]
	MUL_KEYS = ["multi_vis", "multi_ppc"]

	
	def __init__(self, 
			loss: _Contrastive_Loss | Dict[str, _Contrastive_Loss], 
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
			optimizer: Type[torch.optim.Optimizer], 
			vis_encoder: nn.Module,
			vis_projector: nn.Module,
			ppc_encoder: nn.Module,
			ppc_projector: nn.Module,
			multi_projector: nn.Module,
			multi2vis_projector: nn.Module,
			multi2ppc_projector: nn.Module,
			projector_optimizer: Type[torch.optim.Optimizer] = None,
			ppc_key: str = "qpos",
			dominant_eye: str = "left",
			detach_k_net = False,
			intramodal_weight: float = 1.0,
			intermodal_weight: float = 1.0,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):
		"""
		Args:
			loss (_Contrastive_Loss): what loss module to utilize
			lr_scheduler: the *partial* instance of the learning rate scheduler to use (will be initialized here)
			optimizer (Type[torch.optim.Optimizer]): the *partial* instance of the weights optimizer to use (will be initialized here) 
			vis_encoder (nn.Module): the encoding block for visual data
			vis_projector (nn.Module): the projector module for visual data
			ppc_encoder (nn.Module): the encoding block for proprioceptive data
			ppc_projector (nn.Module): the projector module for proprioceptive data
			multi_projector(nn.Module): the projector module from the concatenated unimodal embeddings to a single multimodal representation
			multi2vis_projector (nn.Module): the projector module from multimodal to visual space
			multi2ppc_projector (nn.Module): the projector module from multimodal to proprioceptive space
			projector_optimizer: Type[torch.optim.Optimizer] = None,
			ppc_key (str): the key in the tensordict where proprioceptive information is stored
			dominant_eye (str): which eye should images be taken from in the tensordict
			detach_k_net (bool): whether the k_net should be detached from the backprop graph, i.e. untrained (will be true anyway if EMA is implemented)
			intramodal_weight (float): the weight for the components of the loss computed across pairs of the same modality
			intermodal_weight (float): the weight for the components of the loss computed across pairs of different modalities
			k_net_ema_decay (float | None): the `k` exponent of the Exponential Moving Average to apply to k_net, if any
		"""
				  
		W = {}
		W.update({b: intramodal_weight for b in self.UNI_KEYS})
		W.update({b: intermodal_weight for b in self.MUL_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 multi2vis_projector=multi2vis_projector, multi2ppc_projector=multi2ppc_projector,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 W=W, k_net_ema_decay=k_net_ema_decay, multi_projector=multi_projector,
						 **kwargs)
		
		
	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   multi_projector,
				   multi2vis_projector, multi2ppc_projector,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()

		# --- Vision --- #

		# Vision branch + predictor projector
		_vis_proj = vis_projector if self.W["vis"] != 0 else None
		_modules.update(
			get_eye_encoder(vis_encoder, _vis_proj,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq")
		)

		# --- Proprioception --- #

		# Proprioception branch + prediction projector
		_ppc_proj = ppc_projector if self.W["ppc"] != 0 else None
		_modules.update(
			get_ppc_encoder(ppc_encoder, _ppc_proj,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)

		# --- Multimodal Concat (q) --- #

		_vision2multi  = multi2vis_projector is not None and self.W["multi_vis"] != 0
		_proprio2multi = multi2ppc_projector is not None and self.W["multi_ppc"] != 0

		if not _vision2multi: 
			self.BRANCH_KEYS.pop("multi_vis", None)
		if not _proprio2multi:
			self.BRANCH_KEYS.pop("multi_ppc", None)

		if _vision2multi or _proprio2multi:
				
			_modules.update({
				"multimodal_concat_q": TensorDictModule(
					lambda vis, ppc : torch.cat((vis, ppc), 1), 
					in_keys=[("embedding", "hvq"), ("embedding", "hpq")],
					out_keys=[("embedding", "hvpq")])
			})


			_modules.update({
				"multi_projector": TensorDictModule(multi_projector, in_keys=[("embedding", "hvpq")], out_keys=[("embedding", "hsq")])
			})
			
			# --- Multimodal Projection (vis) --- #

			# Vsion-to-proprio inter-modality projector
			if _vision2multi:
				_modules.update({
					"multi2vis_projector": TensorDictModule(multi2vis_projector, in_keys=[("embedding", "hsq")], out_keys=[("embedding", "zvsq")]),
				})

			# --- Multimodal Projection (ppc) --- #

			# Proprio-to-vision inter-modality projector
			
			if _proprio2multi:
				_modules.update({
					"multi2ppc_projector": TensorDictModule(multi2ppc_projector, in_keys=[("embedding", "hsq")], out_keys=[("embedding", "zpsq")]),
				})   


		return TensorDictSequential(_modules)

	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		self.__dict__["_q_net_ema_ref"] = q_net.select_subsequence(out_keys=[("embedding", self.BRANCH_KEYS["vis"][0]),("embedding", self.BRANCH_KEYS["ppc"][0])])

		k_net = self._q_net_ema_ref

		return super()._make_knet(k_net, ema_decay, **kwargs)


class LitVisBinocular_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	An extension of the vision SimCLR, where each eye is treated as a separate modality, with its own encoder and projector, 
	and the loss is computed by aligning both eyes across time and with each other.
	"""

	BRANCH_KEYS = {
			"left": ("zlq","zlk"),
			"right": ("zrq","zrk"),
			"inter": ("zlsq","zrsq"),
			"inter_next": ("zlsk","zrsk")
	}

	MONO_KEYS = ["left", "right"]
	BINO_KEYS = ["inter", "inter_next"]

	def __init__(self,
			 loss: _Contrastive_Loss,
			 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
			 optimizer: Type[torch.optim.Optimizer],
			 left_vis_encoder: nn.Module,
			 left_projector: nn.Module,
			 right_vis_encoder: nn.Module,
			 right_projector: nn.Module,
			 left2shared_projector: nn.Module = None,
			 right2shared_projector: nn.Module = None,
			 detach_k_net: bool = False,
			 monocular_weight: float = 1.0,
			 binocular_weight: float = 1.0,
			 **kwargs):

		self.W = {}
		self.W.update({b: monocular_weight for b in self.MONO_KEYS})
		self.W.update({b: binocular_weight for b in self.BINO_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
				 left_vis_encoder=left_vis_encoder, left_projector=left_projector,
				 right_vis_encoder=right_vis_encoder, right_projector=right_projector,
				 left2shared_projector=left2shared_projector, right2shared_projector=right2shared_projector,
				 intramodal_weight=monocular_weight, intermodal_weight=binocular_weight,
				 **kwargs)

	def _make_qnet(self,
				 left_vis_encoder, left_projector,
				 right_vis_encoder, right_projector,
				 left2shared_projector, right2shared_projector,
				 module_wrapper=None, **kwargs):
		"""
		Builds a TensorDictSequential that encodes left and right eyes separately, applies intramodal
		projectors and inter-ocular projectors that map left->right and right->left spaces.
		All produced embedding keys end with 'q' so the twin (k) network will produce corresponding 'k' keys.
		"""
		_modules = OrderedDict()

		_l_proj = left_projector if self.W["left"] != 0 else None
		_r_proj = right_projector if self.W["right"] != 0 else None

		_left = get_eye_encoder(left_vis_encoder, _l_proj, module_wrapper=module_wrapper, dominant_eye="left", h_suffix="lq", z_suffix="lq")
		_right = get_eye_encoder(right_vis_encoder, _r_proj, module_wrapper=module_wrapper, dominant_eye="right", h_suffix="rq", z_suffix="rq")

		_modules.update({f"left_{k}": v for k, v in _left.items()})
		_modules.update({f"right_{k}": v for k, v in _right.items()})

		# Inter-ocular projectors (map left->shared space and right->shared space)
		# These are optional; if None they should not be used by the user, but keep the placeholders for composition
		if left2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"left2shared_projector": TensorDictModule(left2shared_projector, in_keys=[("embedding","hlq")], out_keys=[("embedding","zlsq")]),
			})

		if right2shared_projector is not None  and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"right2shared_projector": TensorDictModule(right2shared_projector, in_keys=[("embedding","hrq")], out_keys=[("embedding","zrsq")]),
			})

		return TensorDictSequential(_modules)

class LitVisPPC_Diff_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	The same concept of a multimodal SimCLR through time as in LitVisPPC_SimCLR_TT, but instead of trying to push closer
	the representation from different modalities, push together their temporal differences, 
	which should be more directly related to the underlying dynamics and thus easier to align across modalities. 
	"""
	
	def __init__(self, 
				loss: _Contrastive_Loss, 
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				optimizer: Type[torch.optim.Optimizer], 
				vis_encoder: nn.Module,
				vis_projector: nn.Module,
				ppc_encoder: nn.Module,
				ppc_projector: nn.Module,
				visdiff_projector: nn.Module,
				ppcdiff_projector: nn.Module,
				ppc_key: str = "qpos",
				dominant_eye: str = "left",
				detach_k_net = False,
				intramodal_weight: float = 1.0,
				intermodal_weight: float = 1.0,
				**kwargs):
				  
		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 **kwargs)

		
		self.intra_w = intramodal_weight
		self.inter_w = intermodal_weight
		self.d_net = self._make_dnet(visdiff_projector, ppcdiff_projector)
		
	def setup(self, stage):
		self.d_net = self.d_net.to(self.device)

		return super().setup(stage)
	
	def forward(self, x: TensorDict):

		x_k = TensorDict(batch_size=x.batch_size, device=x.device)

		x_k["input"] = x["target"]
		#x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

		x = self.q_net(x)
		x_k = self.k_net(x_k)
		#x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle

		for k in x_k["embedding"].keys():
			if k[-1] == "q":
				new_k = k[:-1] + "k"
				x[("embedding", new_k)] = x_k[("embedding", k)]

		# Differential branch
		
		for k in x_k["embedding"].keys():
			if k[-1] == "q" and k[0] == "h":
				new_k = k[:-1] + "d"
				x[("embedding", new_k)] = x_k[("embedding", k)] - x[("embedding", k)]

		x = self.d_net(x)

		return x

	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()
		# Vision branch + intra modality projector
		_modules.update(
			get_eye_encoder(vis_encoder, vis_projector,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq"),
		)
		
		# Proprioception branch + intra modality projector
		_modules.update(
			get_ppc_encoder(ppc_encoder, ppc_projector,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)
	   
		return TensorDictSequential(_modules)
	
	def _make_dnet(self, visdiff_projector, ppcdiff_projector):
		_modules = OrderedDict()
		# Vision differential projector
		_modules.update({
			"visdiff_projector": TensorDictModule(visdiff_projector, in_keys=[("embedding", "hvd")], out_keys=[("embedding", "zvd")]),
		})
		 # Proprioception differential projector
		_modules.update({
			"ppcdiff_projector": TensorDictModule(ppcdiff_projector, in_keys=[("embedding", "hpd")], out_keys=[("embedding", "zpd")]),
		})
		return TensorDictSequential(_modules)
		
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		# compute each loss component
		_vis_loss = self.loss(x[("embedding", "zvq")], x[("embedding", "zvk")], traj_ids=x["index", "buffer_ids"], time_indices=x["index", "index"])
		_ppc_loss = self.loss(x[("embedding", "zpq")], x[("embedding", "zpk")], traj_ids=x["index", "buffer_ids"], time_indices=x["index", "index"])
		_vis_ppc_diff_loss = self.loss(x[("embedding", "zvd")], x[("embedding", "zpd")])

		metrics = self._compute_metrics(x, keys={
			"vis": ("zvq", "zvk"),
			"ppc": ("zpq", "zpk"),
			"vis_ppc_diff": ("zvd", "zpd"),
		})

		metrics.update({
			"vis_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zvq")], dim=1).mean().item()),
			"ppc_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zpq")], dim=1).mean().item()),
			"visdiff_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zvd")], dim=1).mean().item()),
			"ppcdiff_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zpd")], dim=1).mean().item()),
		})

		metrics.update({
			"vis_loss": _vis_loss, "ppc_loss": _ppc_loss,
			"vis_ppc_diff_loss": _vis_ppc_diff_loss,
		})

		return (self.intra_w*(_vis_loss + _ppc_loss) + self.inter_w*(_vis_ppc_diff_loss)) / 3, metrics

########################################################

class LitVisPPC_SimCLR_JEPA(_Lit_SimCLR_TT_Twin):
	BRANCH_KEYS = {
			"vis": ("zvq","hvk"),
			"ppc": ("zpq","hpk"),
	}

	FCN_NAME = "predictor"

	def __init__(self, 
			loss: _Contrastive_Loss, 
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
			optimizer: Type[torch.optim.Optimizer], 
			vis_encoder: nn.Module,
			vis_predictor: nn.Module,
			ppc_encoder: nn.Module,
			ppc_predictor: nn.Module,
			ppc_key: str = "qpos",
			dominant_eye: str = "left",
			detach_k_net = False,
			intramodal_weight: float = 1.0,
			intermodal_weight: float = 1.0,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, dominant_eye=dominant_eye, 
						 ppc_encoder=ppc_encoder, ppc_key=ppc_key,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 k_net_ema_decay=k_net_ema_decay,
						 **kwargs)

		self.f_net: TensorDictModule = self._make_fnet(vis_predictor, ppc_predictor)
	

	def _make_qnet(self, 
				   vis_encoder, dominant_eye,
				   ppc_encoder, ppc_key,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()

		# --- Vision Encoder --- #
		_modules.update(
			get_eye_encoder(vis_encoder, projector=None,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, suffix="vq")
		)

		# --- Prorioception Encoder --- #
		_modules.update(
			get_ppc_encoder(ppc_encoder, projector=None,
				module_wrapper=module_wrapper, ppc_key=ppc_key, suffix="pq")
		)


		return TensorDictSequential(_modules)

	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		self.__dict__["_q_net_ema_ref"] = q_net.select_subsequence(out_keys=[("embedding", "hvq"),("embedding", "hpq")])

		k_net = self._q_net_ema_ref

		return super()._make_knet(k_net, ema_decay, **kwargs)

	def _make_fnet(self, vis_predictor, ppc_predictor):
		_modules = OrderedDict()
		
		# --- Time Diff --- #

		_modules.update({
			"vis_diff": TensorDictModule(
				lambda visq, visk : torch.cat((visq, visk), 1), 
				in_keys=[("embedding", "hvq"), ("embedding", "hvk")],
				out_keys=[("embedding", "hv_diff")])
		})
		_modules.update({
			"ppc_diff": TensorDictModule(
				lambda ppcq, ppck : torch.cat((ppcq, ppck), 1), 
				in_keys=[("embedding", "hpq"), ("embedding", "hpk")],
				out_keys=[("embedding", "hp_diff")])
		})

		
		# --- Multimodal Concat --- #

		_modules.update({
			"vis_concat": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hvq"), ("embedding", "hp_diff")],
				out_keys=[("embedding", "hvf")])
		})


		_modules.update({
			"ppc_concat": TensorDictModule(
				lambda ppc, vis : torch.cat((ppc, vis), 1), 
				in_keys=[("embedding", "hpq"), ("embedding", "hv_diff")],
				out_keys=[("embedding", "hpf")])
		})
		
		# --- Multimodal Prediction --- #

		# Predict next vision observation
		_modules.update({
			"vis_predictor": TensorDictModule(vis_predictor, in_keys=[("embedding", "hvf")], out_keys=[("embedding", "zvq")]),
		})

		# Predict next proprioceptive observation
		_modules.update({
			"ppc_predictor": TensorDictModule(ppc_predictor, in_keys=[("embedding", "hpf")], out_keys=[("embedding", "zpq")]),
		})

		return TensorDictSequential(_modules)

	def forward(self, x: TensorDict):

		# Get encoding by q_net and k_net

		x = super().forward(x)

		x = self.f_net(x)

		return x
	
	def setup(self, stage):
		self.f_net = self.f_net.to(self.device)

		return super().setup(stage)

	
	@property
	def module(self):
		return TensorDictSequential(
			self.q_net, 
			self.f_net
		)
		#return TensorDictSequential({
		#		"encoder": self.q_net,
		#		"predictor": self.f_net
		#	})

	

################ 
	
def main():
	import matplotlib.pyplot as plt
	from functools import partial
	from perla.training.nets import VisionEncoder, ProprioEncoder
	from perla.training.losses import SimCLR_TT_Loss
	from torchrl.modules import MLP

	"""
	module = LitPPCVis_SimCLR_TT(
		vis_encoder=VisionEncoder(
			input_channels=3, embedding_size=32, hidden_channels=[64, 128],
			activation_fn=nn.ReLU,
			conv_block=[
				partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
				partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
			]
		),

		ppc_encoder=ProprioEncoder([64, 32], 32, activation_fn=nn.ReLU, normalization=nn.LayerNorm),

		projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
					  norm_class=nn.LayerNorm, 
					  norm_kwargs=dict(normalized_shape=64)),

		loss=SimCLR_TT_Loss(
			batch_size=32,
			temperature=0.5,
			num_negatives=10,
			is_bidirectional=True
		),

		optimizer=torch.optim.Adam
	)
	"""
	module = LitVis_SimCLR_TT(
		vis_encoder=VisionEncoder(
			input_channels=3, embedding_size=64, hidden_channels=[64, 128],
			activation_fn=nn.ReLU,
			conv_block=[
				partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
				partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
			]
		),

		projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
					  norm_class=nn.LayerNorm, 
					  norm_kwargs=dict(normalized_shape=64)),

		loss=SimCLR_TT_Loss(
			batch_size=32,
			temperature=0.5,
			num_negatives=10,
			is_bidirectional=True
		),

		optimizer=torch.optim.Adam,
		lr_scheduler=partial(torch.optim.lr_scheduler.ConstantLR, factor=1),
	)

	data = TensorDict({
		"input" : TensorDict({
			"eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
			"eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
			"qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
		}, batch_size=[2, 32]), 
		"next" : TensorDict({
			"input" : TensorDict({
				"eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
				"eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
				"qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
			}, batch_size=[2, 32])
		}, batch_size=[2, 32])
		},
		batch_size=[2, 32])
	
	#trainer = pl.Trainer(fast_dev_run=3)

	data = module(data)

	print(data)

if __name__ == '__main__':
	main()
