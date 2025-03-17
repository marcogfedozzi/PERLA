import logging
import numpy as np

import omegaconf
from omegaconf import OmegaConf
import hydra

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.actors import ReflexivePolicy
from torchrl.envs import RenameTransform, GymEnv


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

	logging.getLogger().setLevel(loglevel)
	logging.getLogger().handlers[0].setFormatter(logging.Formatter('%(levelname)s:%(message)s'))

def make_env(cfg: omegaconf.DictConfig, **kwargs) -> MIMoToysEnv:
	"""Create the environment using hydra utils."""
	
	env: GymEnv = hydra.utils.instantiate(cfg.env, **kwargs)

	env.set_seed(cfg.simulation.seed)
	env.auto_register_info_dict()
	orig_keys, split_keys = env.split_keys(env.fake_tensordict())
	env.append_transform(RenameTransform(orig_keys, split_keys))

	return env

def make_policy(cfg: omegaconf.DictConfig, env: MIMoToysEnv, **kwargs) -> ReflexivePolicy:

	policy = hydra.utils.instantiate(cfg.policy, module=dict(env=env), **kwargs)

	return policy

def register_resolvers():
	def _to_str(v):
		try:
			len(v)
		except TypeError:
			return str(v).replace('.', '')
		else:
			return "_".join(map(lambda x: str(x).replace('.', ''), v))

	OmegaConf.register_new_resolver("deg2rad", 	lambda x: float(np.deg2rad(x)))
	OmegaConf.register_new_resolver("type", 	lambda x: hydra.utils.get_object(x))
	OmegaConf.register_new_resolver("cls", 		lambda x: hydra.utils.get_class(x))
	OmegaConf.register_new_resolver("pi_times", lambda x: float(np.pi * x))
	OmegaConf.register_new_resolver("get_thetas", lambda x: [float(np.pi * i / x) for i in range(x)])
	OmegaConf.register_new_resolver("to_str", _to_str)
	OmegaConf.register_new_resolver("get_c", lambda name: name[0])
