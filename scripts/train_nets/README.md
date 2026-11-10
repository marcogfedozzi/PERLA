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
However, this means that to understand a specific class we need to backtrack through the inheritance chain, which isn't always easy. For this rason, here I provide the description of the main functionalities of a typical class, **LitVisPPC_Cross_SimCLR_TT**, whose architecture is depicted below.

![LitVisPPC_Cross_SimCLR_TT](/media/simclr-tt-cross.png)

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

As mentioned, the same [train_network.py](train_network.py) script can be used to train linear or non-linear probes attached to pretrained backbones. As done for the pretraining case, we will discuss how a probe operates by looking at a specific instance, in this case the [LitMaskedMultimodalRegressor](/src/perla/training/regressor.py#L517).

This network is used to regress to a value from the multimodal branch of a pretrained backbone, while potentially masking the input batch to avoid computing the loss for some elements.

![LitMaskedMultimodalRegressor](/media/simclr-tt-cross-probe-masked.png)

This can be for example used to regress to the distance between an object moving in the scene and the position of MIMo's hand, only considering those cases where the object is actually visible.

The base class is once again the [_LightningModule](/src/perla/training/utils.py#L554). Let us look at the `__init__` method first, once again expanding the calls to parent classes.

#### Masking

```python
def __init__(self, ...):
    
  self.vis_checker = ObjectVisibleChecker(...)
  self.mask_keys = mask_keys
```

The [ObjectVisibileChecker](/src/perla/training/utils.py#L313) is a class that can be used to test whether a 3D point is visible from an eye, given the position of the former and the pose of the latter. It is designed to be used on batched values, being therefore quite efficient during training, as it returns a boolean mask covering the entire batch tested. 
`mask_keys` can be used to define another key in the tensordict to compute the masking on, instead of the one used for regression.

The masking itself happens during the `forward` pass:

```python
def forward(self, x: TensorDict) -> TensorDict:

  ...

  self.vis_checker.reset()
  self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
  self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]
  self.vis_checker.target_pos = x[tgt_key]
  ...
```

The `vis_checker` is always reset first to avoid using old values, potentially referring to other targets. The position and orientation (quaternion) of one eye is then set in the object. The position of the target object is then itself set (the key where the this position is stored in the tensordict depends on the actual instance).

```python
  ...
  # 1. compute angle distance from optical axis
  self.vis_checker.compute_radial_distance() #compute_plane_projection()
  
  # 2. compute mask
  self.vis_checker.compute_mask()

  x.set(("mask", loss_tgt_key), self.vis_checker.mask)
```

The `vis_cheker` is then used to compute the angular distance between the object and the optical axis of the eye. The visibility mask can be computed as the width of the field of view was passed at the initialization of the `vis_checker`.
Finally, the mask can be set in the tensordict, under the key `loss_tgt_key`, so that it can be used in the loss computation.

Looking at the loss, in fact, we compute the loss over the whole batch, but do not reduce it. The mask is first applied, so that the contribution of the masked-out elements is canceled, resulting in a null impact on backpropagation.
Only then can the loss be averaged out per (valid) batch element and regression output.

```python
def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
  ...
  loss = 0

  for tgt_k, out_k in zip(self.loss_target_keys, self.loss_out_keys):
    mask = x[("mask", tgt_k)]
    ...
    unreduced_loss = self.loss(x[out_k], x[tgt_k].detach()) # detach just to be sure

    masked_loss = unreduced_loss[mask]
    red_loss = masked_loss.mean()

    ...

    loss +=  red_loss / len(self.out_keys)
  
  return loss, all_losses
```

#### Loading the Backbone

We then need to load the an existing instance of a backbone. This is done by leveraging the checkpointing done by the [wandb](https://forge.coreweave.com/wandb) logger used during training. First of all we obtain the configuration file used to for the pretraining run, that requires the wandb "address" of the run, given by the project and entity name, as well as the run_id.
These values will be returned after completing a pretraining run, and can be found by logging on wandb and choosing the project the run was executed in. The entity_name is your username/team.

We can then use this cfg to instantiate the module with Hydra.

```python
  cfg = get_wandb_config(project_name, entity_name, run_id)

  backbone: pl.LightningModule = hydra.utils.instantiate(cfg["module"])
```

This object has only the "shape" of the backbone, and still misses all the weights.
They need to be loaded by pointing to their local storage.

```python
  ckpt_path = find_checkpoint(load_path)

  sd = torch.load(ckpt_path, weights_only=False)

  backbone.load_state_dict(sd['state_dict'])
  
  if not train_backbone:
    backbone.freeze()
```

The load path must be passed to the initialization of the regressor. The default one is already written in the [train_regression.yaml](/examples/train_nets/config/train_regression.yaml) Hydra configuration file and uses interpolation to find define the correct path given only the desired project_name and run_id. The *latest* checkpoint available at that directory is retrieved and the state dict loaded into the backbone.
The backbone is then freezed so that training its weights won't be updated during the training of the probe.

> Note: this process works for any trained network, even to reload a trained probe that was itself connected to a reloaded backbone, and will in fact be used for evaluation purposes later.

#### Defining the Probe Net

Differently from what defined in the CLTT, here the probe is composed of a simple head, that can itself contain more than one modules.

The `heads` parameter is a dictionary of `TensorDictModule` (that will be ordered by `order_td_modules` based on the `in_` and `out_keys` if necessary). The sequence defines by itself both the entrypoint for the probe, as well as the key of the target element that this net should regress to.
The `in_keys` of the first module in `heads` defines the incoming data, that coincides with the insertion point of the probe unless there is some processing to do beforehand (e.g. concatenating different keys, as will be the case here).
The `out_keys` of the last module in `heads` instead specifies both the key in which the regression output will be located, as well as the target key, due to a shared naming convention: the output will find itself under the nested key `[output, some_key]` and therefore the target should be located under `[input, some_key]`.


```python
def __init__(self, ...):
  ...

  self.target_keys = [] # used to compute loss

  # Double check that modules are ordered based on their keys
  heads = order_td_modules(heads)
  
  self.head_in_keys = list(heads.values())[0].in_keys
  self.out_keys = list(heads.values())[-1].out_keys
  for ok in self.out_keys:
    _tk = list(ok)
    _tk[0] = "input"
    self.target_keys.append(tuple(_tk))	
```

The `_make_module` method is then used to generate the full module out of the `heads` (the probe) and the `backbone`.
In the case of the **LitMaskedMultimodalRegressor** few operations are added inbetween the backbone and probe, to allow to a) merge the encoding of different modalities, and b) have more control on the merging process. 

```python
def _make_module(self, embedding_key:  List[NestedKey], backbone: TensorDictModule, heads: TensorDictModule) -> TensorDictSequential:
  ...

  clean_ek = []
  for ek in embedding_key:
    clean_ek.append(tuple(ek) if not isinstance(ek, tuple) else ek)
  
  partial_backbone: TensorDictSequential = backbone.module.select_subsequence(out_keys=clean_ek)
```

The encoding part of the backbone is obtained with `select_subsequence` starting from the full network and specifing the desired output keys, as was done already in the definition of the k_net from the q_net, see section [K-Net](#k-net).

The full `heads` is again an OrderedDict, that will start with a normalization layer.

```python
  _heads = OrderedDict()

  _heads.update({f"layernorm-{k}": TensorDictModule(torch.nn.LayerNorm(s), in_keys=k, out_keys=k) for k, s in zip(clean_ek, self.embedding_sizes)})
```

Dropout can then be added, so that one or more modalities (but never all of them) could be silenced during training, to favor mappings that depend on both of them (`MultimodalDropout` is a custom class designed to make sure that at least one modality is always present, and that there is no impact of ordering on the silencing probabilities).
The modalities are then merged by concatenation.
The full probe is transformed in a `TensorDictSequential` and itself becomes part of a larger `TensorDictSequential` that includes also the backbone.

```python
  if self.modality_dropout: # no sense in having dropout for 1 key only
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

  proj_heads = TensorDictSequential(_heads)

  return TensorDictSequential({"backbone": partial_backbone, "head": proj_heads})
```