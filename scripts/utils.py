
import os
import re

from typing import List, Tuple, Union

def get_scene_name(is_rand: bool = False, 
				   seed:  Tuple[int, int] | List[int] | int | None = None, weights: List | None = None,
				   fp: str | None = None, jp: str | None = None,
				   np: str | None = None, tp: str | None = None,
				   sp: int | None = None):
	
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data")

	prefix = "randscene" if is_rand else "scene"

	outname = prefix

	pattern = f"^{prefix}"
	if seed is None or (isinstance(seed, list)) or (isinstance(seed, tuple) and len(seed) == 2):
		pattern += "_s\d+"
	elif isinstance(seed, int):
		pattern += f"_s{seed}"
	else:
		raise NotImplementedError("Seed can only be a single int or a list of two ints specifying a range")

	if not is_rand:
		if weights is not None:
			wp = "_".join(map(lambda x: str(x).replace('.', ''), weights))
			outname += "_w" + wp
		else:
			wp =  "_".join(['\d+' for _ in range(5)])

		pattern += "_w" +  wp

		for param, name in zip([fp, jp, np, tp], ["fp", "jp", "np", "tp"]):
			if param is not None:
				outname += f"_{name}" + param
			else:
				param = '\w'
			pattern += f"_{name}" + param

		if sp is not None:
			outname += f"_sp" + str(sp).replace('.', '')
			pattern += f"_sp" + str(sp).replace('.', '')
		else:
			sp = '\d+'
			pattern += f"_sp" + sp

	pattern += "$"

	def _filt(x):
		flag = True
		flag &= os.path.isdir(os.path.join(dirpath, x))
		flag &= re.match(pattern, x) is not None

		if seed is not None and (isinstance(seed, list) or (isinstance(seed, tuple) and len(seed) == 2)):
			_s = re.search(r"_s(\d+)_", x)
			if _s is None:
				flag = False
			else:
				seed_number = int(re.search(r"_s(\d+)_", x).group(1))
				if isinstance(seed, tuple):
					flag &= seed[0] <= seed_number <= seed[1]
				elif isinstance(seed, list):
					flag &= seed_number in seed

		return flag

	return sorted(filter(_filt, os.listdir(dirpath))), outname
