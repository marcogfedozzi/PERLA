# Training

There is a single script needed for training, that can be used for both pretraining of the SSL backbone, as well as tuning the linear probes on pretrained backbones. The training procedure is presented in [train_network.py](train_network.py), and it requires only the definition of a **Datamodule** and a **Module**, defined using PyTorch Lightning.

## Datamodule

What samples images from a set of collected trajectories. It uses the **LightningDataModule** interface, and is defined in [datamodule.py](/src/perla/training/datamodule.py).
In brief, a subset of trajectories is defined at the creation of the Datamodule, and then each trajectory is stored as a ReplayBuffer, following Reinforcement Learning conventions. The Datamodule acts as an ensamble of ReplayBuffers, allowing samples from each batch to come from different trajectories.
Each sample, again, follows the RL convention and contains data for both the *current* state as well as the *next* state, reached after the *action* is executed, and is represented as a [TensorDict](https://docs.pytorch.org/tensordict/stable/index.html).

## Module

Both the SSL backbone and the SL linear probes are defined as [_LightningModule](/src/perla/training/utils.py#L554), a small extension of a PyTorch Lightning LightningModule with some simplifications in order to reduce even further code repetition.
Furthermore, this class operates directly on `TensorDicts`, meaning that this interface is oblivious to the content of the actual tensors used during training, and it is up to the subclass to specify what keys are needed in each step.

Every `..._step` method (e.g. `training_step`) is defined as a variation of a single `_step` method, that is identical for any subclass of this module.
The only methods that a subclass needs to change to customize its operation are:
- `configure_optimizers`: if multiple optimizers should be used to handle different portions of the network;
- `_optim`: how the optimization step is to be carried out;
- `forward`: the actual forward pass processing the tensordict with the modules of the network;
- `_compute_loss`: how the loss should be computed from the tensordict resulting from the forward pass through the net;
- `_step_return`: generates a dictionary with the important items generated in the stepping procedure (e.g. loss, intermediate tensors). Usually these are consumed by Callbacks.

Refer to the various CLTT implementations in [simclr_tt.py](/src/perla/training/simclr_tt.py) for multiple examples of how the base class can be extended.

### Pretraining: Analyzing the operation of a Multimodal CLTT

The SimCLR_TT like modules defined in [simclr_tt.py](/src/perla/training/simclr_tt.py) are highly modular and defined via inheritance where possible, where the base mechanisms are once again made generic enough to be leveraged by subclasses with little added information.
However, this means that to understand a specific class we need to backtrack through the inheritance chain, which isn't always easy. For this rason, here I provide the description of the main functionalities of a typical class, **LitVisPPC_Cross_SimCLR_TT**.

This class defines a Visuo Motor Contrastive Learning Through Time architecture, composed of two unimodal branches (vis, ppc) and one multimodal one.
Alginment is conducted across time for the unimodal branches (pushing vision/proprioception encodings close/far if they are close/far (of from different trajectories) in time).
Multimodal alignment instead operates by pushing a multimodal representation, obtained by concatenation and nonlinear projection of the unimodal representations, close to the respective vision/proprioception representations at the next time instant and trajectory.

I use a naming convention for the intermediate products of various submodules of the network that should make it easier to understand what is what, and what it is used for.
Note that these intermediate tensors coming from the encoding of observations are also stored in the same tensordict, so they can be referenced easily without passing additional data between methods.

#### Encodings naming convention

An intermediate tensor is indexes by a key in the tensordict that looks like `hvq` or `zvk`.
This is how the name is composed:

- `h`/`z`: defines the role of the tensor. `h` tensors represent compressed representations of the original observation, the actual "internal representations" we are interested in probing, as defined in the original SimCLR paper. `z` tensors are instead projections of those representations in the space where the loss is computed: as per the SimCLR paper this allows the projections to be pushed arbitrarily close together while the representations can still retain some differences along other axes.
- `v`/`p`/`s`/`vs`/`vq`: this indicates the modality the representation/projection is representing. `v` is vision (vis), `p` is proprioception (ppc), `s` is for the multimodal representation, `vs` is reserved for the projection of the multimodal encoding into the vision projection space, and symmetrically happens for `vq` and the proprioception projection space.
- `q`/`k`: this indexes which path of the architecture is followed. `q` tensors result from passing through the "query" path, the one that is always trained an that represents the "anchor" element. In CL-TT this is the observation at the "now" time instant. `k` tensors are instead generated by the "key" path, the one that is either under *stop gradient*, *EMA*, or other augmentations. In CL-TT this is the "next" timestep, that will be used to push closer/farther the `q` projection.

#### Defining the Losses

As anticipated, the Loss for CLTT is computed only along the projection tensors (whose name starts with `z`). While there may be many intermediate tensors to keep track of, the ones that will be compared in the contrastive loss are simply defined in the `BRANCH_KEYS` class property.

Giving a look at the one defined for **LitVisPPC_Cross_SimCLR_TT** we have:

```python
...
	BRANCH_KEYS = {
			"vis": ("zvq","zvk"),
			"ppc": ("zpq","zpk"),
			"multi_vis": ("zvsq","zvk"), 
			"multi_ppc": ("zpsq","zpk")
	}
```

This defines 4 loss functions:
- "vis": this computes the time-dependent loss for visual projections `zvq` (projection, vision, now) and `zvk` (proj., vis, next);
- "ppc": as per "vis", but for proprioception;
- "multi_vis": this instead pushes the multimodal projection into visual space `zvsq` close to the next vision projection `zvk`;
- "multi_ppc": analogous to "multi_vis" but for proprioception;

The final loss value will be an average of these four contributions.

#### Making the subnetworks

As mentioned above, two different networks process the "now" and "next" states of the tensordict, as per classical contrastive loss.
These networks are called `qnet` and `knet` respectively, and are created in the `__init__` of the class via the `_make_qnet` and `_make_knet` methods.

##### Q-Net

Looking at the `_make_qnet` of **LitVisPPC_Cross_SimCLR_TT** we can see that all the modules of the qnet are defined by adding them to an OrderedDict, starting with the unimodal ones.

```python
def _make_qnet(self, ...):
		
	_modules = OrderedDict()

	# --- Vision --- #

	# Vision branch + predictor projector
	...
	_modules.update(
		get_eye_encoder(vis_encoder, _vis_proj, ...)
	)

	# --- Proprioception --- #

	# Proprioception branch + prediction projector
	...
	_modules.update(
		get_ppc_encoder(ppc_encoder, _ppc_proj, ...)
	)
	```

	Note how each module is actually generated by the `get_xyz_encoder` function, that takes care of building a `TensorDictModule` (a pytorch module able to operate on tensordicts) for the encoder and projector.

	The multimodal section is created by concatenating and nonlinearly projecting the unimodal representations

	```python
	_modules.update({
		"multimodal_concat_q": TensorDictModule(
			lambda vis, ppc : torch.cat((vis, ppc), 1), 
			in_keys=[("embedding", "hvq"), ("embedding", "hpq")],
			out_keys=[("embedding", "hvpq")])
	})


	_modules.update({
		"multi_projector": TensorDictModule(multi_projector, in_keys=[("embedding", "hvpq")], out_keys=[("embedding", "hsq")])
	})
```

Note how the `in_keys` and `out_keys` specify which tensors to operate on and return from the tensordict.

Finally, a different projection is created for the vision and proprioception space, to be used for the loss computation (as already described).

```python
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
```

The OrderedDict is then turned into a proper sequential module and returned. Note that, despite the sequential nature of the collection, by specifying `in_keys` and `out_keys` for each module we can actually obtain more finegrained control on the dataflow.

```python
	return TensorDictSequential(_modules)
```

##### K-Net

The knet is usually much simpler to define, as it is a (potentially partial) copy of the qnet, with either stop gradients of Exponential Moving Average.
The method is here expanded, referencing what is defined in the parent classes, for simplicity.

The first thing to define is what portions of the qnet to copy. In the case of the **LitVisPPC_Cross_SimCLR_TT** the multimodal branch is never used to create k-tensors (look at the `BRANCH_KEYS` pairs and note that the multimodal `sq`-tensors are only referred to unimodal projections).
A subnet can be easily extracted from a TensorDictModule with the `select_subsequence` method, that returns the partial sequence of modules that generates a list of required keys in the tensordict (as specified by their `out_keys`). Here what we need are the `q` projections of both "vis" and "ppc" modules.

```python

def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
	# K net has only the unimodal branches

	self.__dict__["_q_net_ema_ref"] = q_net.select_subsequence(out_keys=[("embedding", self.BRANCH_KEYS["vis"][0]),("embedding", self.BRANCH_KEYS["ppc"][0])])

	k_net = self._q_net_ema_ref
```

After defining what the k_net should copy from the q_net it is just a matter of wrapping it in an EMA if needed (this will create a copy of q_net).

```python

	if ema_decay is not None and ema_decay > 0:
		k_net = AveragedModel(
			q_net,
			multi_avg_fn=get_ema_multi_avg_fn(decay=ema_decay)
		)
```

Or simply create a copy of q_net
```python
	elif self._detach_k_net:
		# do not detach the original q_net, create a copy
		k_net = copy.deepcopy(q_net)
	else:
		k_net = q_net

	return k_net
```

The k_net can be (and usually is) detached from the differentiation graph, and this is obtained in the `setup` method

```python
def setup(self, stage):
	...

	if self._detach_k_net:
		self.k_net.requires_grad_(False)
	...
```

#### The Forward Pass

Using TensorDicts as datatype and TensorDictModules as networks greatly simplifies writing the forward pass.


To simplify learning, the `q` and `k`-tensors are split under two separate keys in the tensordict:
- "input" contains the `q`-tensors, aka the "now" observation, before the state transition
- "target" contains instead the `k`-tensors, the "next" observations, after the state transition 

To extract the `k`-tensor it is thus sufficient to make a new TensorDict, and to put the "target" entry of the incoming observation into the "input" of this new one.

```python
def forward(self, x: TensorDict):

	x_k = TensorDict(batch_size=x.batch_size, device=x.device)
	x_k["input"] = x["target"]

	if self._detach_k_net:
		x_k = x_k.detach()
```

It is then simply a matter of processing each sub-tensordict with the correct network.

```python
	x = self.q_net(x)

	with self._maybe_no_grad():
		x_k = self.k_net(x_k)
```

The q_net and k_net have a subset of identical components, but this means that the k_net expects to work on `q`-tensors (due to the definition of `in_keys` and `out_keys` being copied from the q_net). I could probably have renamed all the `in_` and `out_keys` parameters of the k_net to point to `k`-tensors, but I opted for a simpler solution: renaming the `k`-tensors after their generation.
This is done while filling the original tensordict with these values, so that everything is again conveniently contained in a single structure.
Note that both `h` and `z`-tensors are placed under the "embedding" key in the tensordict.

```python		
	for k in x_k["embedding"].keys():
		if k[-1] == "q":
			new_k = k[:-1] + "k"
			x[("embedding", new_k)] = x_k[("embedding", k)]

	return x
```

### Linear Probing: Analyzing the operation of a Regressor

As mentioned, the same [train_network.py](train_network.py) script can be used to train linear or non-linear probes attached to pretrained backbones. As done for the pretraining case, we will discuss how a probe operates by looking at a specific instance, in this case the [LitMaskedMultimodalRegressor](/src/perla/training/regressor.py#L529).

This network is used to regress to a value from the multimodal branch of a pretrained backbone, while potentially masking the input batch to avoid computing the loss for some elements.
This can be for example used to regress to the distance between an object moving in the scene and the position of MIMo's hand, only considering those cases where the object is actually visible.

Uses the `run_id` generated by wandb to track the checkpoint to load for the backbone.
Similarly, during representations investigation, the `run_id` of the probes will be used to load them.