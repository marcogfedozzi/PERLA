__all__ = [
	"set_logging",
	"make_env",
	"make_policy",
	"register_resolvers",
	"get_scene_name",
	"sample_from_subsets",
	"weight_scene_name",
	"convert_all_keys_tuple"
]

import logging
import numpy as np

import omegaconf
from omegaconf import OmegaConf, DictConfig
import hydra

from perla.envs import MIMoToysEnv
from perla.actors import CoordinatedPolicy
from torchrl.envs import RenameTransform, GymEnv

from typing import List, Tuple, Union, Dict, Any
import os
import re
from functools import partial
import torch.distributed as dist
from collections.abc import Mapping
from pathlib import Path

def project_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists() and (p / "config").exists() and (p / "src").exists():
            return p
    raise RuntimeError("Not in repo")

def path_from_root(path: str | Path) -> str:
	return str(project_root() / path)

def redirect_path(alien_path: str):
	root_path = project_root().absolute()
	project_name = os.path.basename(root_path)
	if project_name in alien_path:
		relative_path = alien_path.split(project_name)[-1].lstrip(os.sep)
		return os.path.join(root_path, relative_path)
	return alien_path

def set_logging(loglevel: str = "INFO"):
	log_c = ["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"]

	if isinstance(loglevel, str):
		ll = loglevel.upper()
		assert ll in log_c, "Invalid log level"

	elif isinstance(loglevel, int):
		assert loglevel >= 0 and loglevel < len(log_c), "Invalid log level"
		ll = log_c[loglevel]

	else:
		raise ValueError("Invalid log level")
	

	loglevel = getattr(logging, ll, None)

	logging.basicConfig(level=loglevel, force=True)

	logging.getLogger().handlers[0].setFormatter(logging.Formatter('%(levelname)s:%(message)s'))

	

def make_env(cfg: omegaconf.DictConfig, **kwargs) -> MIMoToysEnv:
	"""Create the environment using hydra utils."""
	
	env: GymEnv = hydra.utils.instantiate(cfg.env, **kwargs)
	print(env)

	env.set_seed(cfg.simulation.seed)
	env.auto_register_info_dict()
	orig_keys, split_keys = env.split_keys(env.fake_tensordict())
	env.append_transform(RenameTransform(orig_keys, split_keys))

	return env

def make_policy(cfg: omegaconf.DictConfig, env: MIMoToysEnv, policy_key="policy", **kwargs) -> CoordinatedPolicy:

	policy = hydra.utils.instantiate(cfg.get(policy_key), module=dict(env=env, **kwargs))

	return policy

def register_resolvers():
	def _to_str(v):
		if v is None:
			return "" 
		if isinstance(v, str):
			return v
		try:
			len(v)
		except TypeError:
			return str(v).replace('.', '')
		else:
			return "_".join(map(lambda x: str(x).replace('.', ''), v))

	# TODO: make tool to convert from dict to string parameters to be used for file names

	def _get_c(name, idx=1):
		return ''.join(map(lambda x: x[:idx], name.split('_')))

	def _pretty_dict(d):
		s = ""
		for k, v in d.items():
			if len(k) > 2:
				k = _get_c(k,1)
			s+=k+_to_str(v)+"_"
		return s[:-1] # remove trailing '_'
		

	OmegaConf.register_new_resolver("mult", 	lambda x, y: x * y)
	OmegaConf.register_new_resolver("sum", 		lambda *args: sum(list(args)))
	OmegaConf.register_new_resolver("deg2rad", 	lambda x: float(np.deg2rad(x)))
	OmegaConf.register_new_resolver("type", 	lambda x: hydra.utils.get_object(x))
	OmegaConf.register_new_resolver("cls", 		lambda x: hydra.utils.get_class(x))
	OmegaConf.register_new_resolver("pi_times", lambda x: float(np.pi * x))
	OmegaConf.register_new_resolver("get_thetas", lambda x: [float(np.pi * i / x) for i in range(x)])
	OmegaConf.register_new_resolver("labelize", _pretty_dict)
	OmegaConf.register_new_resolver("to_str", _to_str)
	OmegaConf.register_new_resolver("get_c", _get_c)
	OmegaConf.register_new_resolver("tuple", lambda *args: tuple(args))
	OmegaConf.register_new_resolver("list", lambda *args: list(args))
	OmegaConf.register_new_resolver("flatten", lambda: lambda x: x.reshape(-1))
	OmegaConf.register_new_resolver("eval", eval)
	OmegaConf.register_new_resolver("eyes_logpolar", lambda eyes_lp: "_lp" if eyes_lp else "")
	OmegaConf.register_new_resolver("device_type", lambda device: "cuda" if device == "gpu" else device)
	OmegaConf.register_new_resolver("local_rank", lambda : [int(os.environ.get("LOCAL_RANK", 0))])
	OmegaConf.register_new_resolver("global_rank", lambda : f"rank-{dist.get_rank()}")
	
def convert_key_tuple(maybe_key_list):
	return "${{tuple:{}}}".format(", ".join(map(str, maybe_key_list))) if not isinstance(maybe_key_list, (str, tuple)) else maybe_key_list

def convert_keylist_tuple(key_list):
	return [convert_key_tuple(v) for v in key_list]

def map_nested_apply(obj: Mapping, func):
	for k, v in obj.items():
		if isinstance(v, Mapping):
			map_nested_apply(v, func)
		else:
			obj[k] = func(v)

def convert_cfg_type(dtype_str: str):
	return "${{type:{}}}".format(dtype_str)


def convert_all_keys_tuple(cfg: Dict, key_name: str):
	"""Recursively convert all the values under keys that contain 'key_name' to tuples or list of tuples"""

	def recursive_convert(d: Mapping):
		for k, v in d.items():
			if key_name in k:
				if isinstance(v[0], str):
					d[k] = convert_key_tuple(v)
				elif not isinstance(v[0], tuple):
					d[k] = convert_keylist_tuple(v)
			elif isinstance(v, Mapping):
				recursive_convert(v)

	return recursive_convert(cfg)

def get_scene_name(is_rand: bool = False, 
				   seed:  Tuple[int, int] | List[int] | int | None = None, 
				   weights: List | None = None,
				   fp: str | List[str] | None = None, field_params: str | None = None,
				   jp: str | List[str] | None = None, joint_params: str | None = None,
				   np: str | List[str] | None = None, noise_params: str | None = None,
				   tp: str | List[str] | None = None, toy_path: str | None = None,
				   fs: float | List[float] | None = None, frame_skip: float | None = None,
				   sp: float | List[float] | None = None, scheduler_period: float | None = None,
				   mc: float | List[float] | None = None, max_ctrl: float | None = None,
				   mp: str | None = None, mimo_pos: str | None = None,
				   h: str | None = None, handedness: str | None = None,
				   prefix: str = "scene",
				   datadir: str = "data") -> Tuple[List[str], str]:
	
	
	if fp is None:
		fp = field_params
	if jp is None:
		jp = joint_params
	if np is None:
		np = noise_params
	if tp is None:
		tp = toy_path
	if sp is None:
		sp = scheduler_period
	if fs is None:
		fs = frame_skip
	if mc is None:
		mc = max_ctrl
	if mp is None:
		mp = mimo_pos
	if h is None:
		h = handedness
	
	dirpath = os.path.join(os.getcwd(),  datadir)

	if not os.path.isdir(dirpath):
		return None, None

	prefix = "randscene" if is_rand else prefix

	outname = prefix

	pattern = r"^" + prefix

	_seed_is_iter = False
	try:
		len(seed)
	except TypeError:
		_seed_is_iter = False
	else:
		_seed_is_iter = True

	params_filt = []

	def _check_param_is_iter(range):
		if isinstance(range, str):
			return False
		try:
			len(range)
		except TypeError:
			_range_is_iter = False
		else:
			_range_is_iter = True

		return range is not None and (_range_is_iter or (isinstance(range, tuple) and len(range) == 2))
			

	def _filt_val(x, param, range, expr):
		flag = True
		_p = re.search(rf"_{param}({expr})_", x)
		if _p is None:
			flag = False
		else:
			param_val = _p.group(1)
			if param_val.isnumeric():
				if param_val[0] == "0":
					param_val = "0." + param_val[1:]
					param_val = float(param_val)
				else:
					param_val = int(param_val)
					
			if isinstance(range, tuple):
				flag &= range[0] <= param_val <= range[1]

			elif len(range) > 0:
				flag &= param_val in range

			else:
				flag = param_val==range

		return flag

	def _multi_filt(x, filt_list, pattern):
		flag = True

		flag &= os.path.isdir(os.path.join(dirpath, x))
		flag &= re.match(pattern, x) is not None

		for filt in filt_list:
			flag &= filt(x)
			if not flag:
				break
		
		return flag


	if seed is None or _seed_is_iter or (isinstance(seed, tuple) and len(seed) == 2):
		pattern += r"_s\d+"
		if _check_param_is_iter(seed):
			outname += f"_s{seed[0]}-{seed[-1]}"
			params_filt.append(partial(_filt_val, param="s", range=seed, expr=r"\d+"))

	elif isinstance(seed, int):
		pattern += f"_s{seed}"
		outname += f"_s{seed}"
	else:
		raise NotImplementedError("Seed can only be a single int or a list of two ints specifying a range")
	

	if not is_rand:
		if weights is not None:
			if len(weights) == 0:
				pattern += "_w"
			else:
				isnonzero = False
				for x in weights:
					isnonzero |= x > 0
					
				if isnonzero:
					wp = "_".join(map(lambda x: str(x).replace('.', ''), weights))
					outname += "_w" + wp
					pattern += "_w" +  wp
			# else:
			#	ignore the argument altogether if weights are all zeros

		else:
			wp =  "_".join([r'\d+' for _ in range(5)])

			pattern += "_w" +  wp

		for pval, name in zip([fp, jp, np, tp, sp, fs, mp, h], ["fp", "jp", "np", "tp", "sp", "fs", "mp", "h"]):
			expr = r"\d+" if name in ('sp', 'fs') else r"\w+"

			_outn = str(pval)
			
			if pval is not None:
				if isinstance(pval, str):
					expr = pval

				elif isinstance(pval, int):
					expr = str(pval)

				elif isinstance(pval, float):
					expr = str(pval).replace('.', '')
					_outn = expr

				elif _check_param_is_iter(pval):
					params_filt.append(partial(_filt_val, param=name, range=pval, expr=expr))
					_outn = '-'.join(map(lambda x: str(x).replace('.', ''), pval))

				outname += f"_{name}" + _outn
			pattern += f"_{name}" + str(expr)
	
	else:
		for pval, name in zip([tp, fs, mc, mp, h], ["tp","fs","mc", "mp", "h"]):
			
			if pval is not None:
				if isinstance(pval, float):
					pval = str(pval).replace('.', '')
				outname += f"_{name}" + str(pval)
			else:
				pval = r'\d+' if name in ('sp','mc') else r'\w+'
			pattern += f"_{name}" + str(pval)

	pattern += r"$"


	_filt = partial(_multi_filt, filt_list=params_filt, pattern=pattern)

	return sorted(filter(_filt, os.listdir(dirpath))), outname

def weight_scene_name(scene_list: List[str], weights_table: Dict):
	weights = np.ones(len(scene_list), dtype=np.float32)

	for p_name, p_pairs in weights_table.items():
		# look for param name and associated value across scene_list
		for p_value, p_weight in p_pairs.items():
			expr = re.compile(f".*_{p_name}{p_value}($|_)")
			
			for idx, scene_name in enumerate(scene_list):
				if expr.match(scene_name) is not None:
					weights[idx] *= p_weight

	weights /= np.sum(weights)

		# if param value is in pair, then multiply
	return weights

def sample_from_subsets(scene_list: List[str], N: int, weights_table: Dict[Any, Dict ], rng_generator: np.random.Generator):
	subsets: Dict[str, Dict[str, List[str]]] = {}
	out = []
	samples_for_set = {}

	for p_name, p_pairs in weights_table.items():
		# look for param name and associated value across scene_list
		subsets[p_name] = {}
		samples_for_set[p_name] = {}
		for p_value in p_pairs.keys():
			expr = re.compile(f".*_{p_name}{p_value}($|_)")
			subsets[p_name][p_value] = []
			
			for scene_name in scene_list:
				if expr.match(scene_name) is not None:
					subsets[p_name][p_value].append(scene_name)

	tot_sampled = 0
	for p_name in subsets.keys():
		tot_s = np.sum(list(weights_table[p_name].values()))
		samples_for_set[p_name] = {p_value: int((p_weight * N) // tot_s) for p_value, p_weight in weights_table[p_name].items()}
		tot_sampled += np.sum(list(samples_for_set[p_name].values()))

	# distribute remaining samples
	for p_name in subsets.keys():
		for p_value in subsets[p_name].keys():
			if tot_sampled >= N:
				break

			samples_for_set[p_name][p_value] += 1
			tot_sampled += 1

	logging.debug(f"Scenes to sample {samples_for_set}")
	
	# random sample from each subset
	for p_name in subsets.keys():
		for p_value in subsets[p_name].keys():
			assert len(subsets[p_name][p_value]) >= samples_for_set[p_name][p_value], \
				f"Needed at least {samples_for_set[p_name][p_value]} for {p_name}_{p_value} but found only {len(subsets[p_name][p_value])}"
			out += list(rng_generator.choice(subsets[p_name][p_value], samples_for_set[p_name][p_value], replace=False))

	return out


class DuplicateFilter:
    """
    Filters away duplicate log messages.
    Modified version of: https://stackoverflow.com/a/31953563/965332
    """

    def __init__(self, logger):
        self.msgs = set()
        self.logger = logger

    def filter(self, record):
        msg = str(record.msg)
        is_duplicate = msg in self.msgs
        if not is_duplicate:
            self.msgs.add(msg)
        return not is_duplicate

    def __enter__(self):
        self.logger.addFilter(self)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.removeFilter(self)

