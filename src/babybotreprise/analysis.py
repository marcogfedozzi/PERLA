__all__ = ["DataStoring"]

import os
import pandas as pd
import logging
from typing import Callable

class NoneStoring():
	def add(self, entry):
		pass
	def write(self):
		pass

class DataframeStoring():
	def __init__(self, path_to_csv, func: Callable):
		self.filepath = path_to_csv

		self.data = []
		self.func = func

	def add(self, entry):
		self.data.append(self.func(entry))

	def write(self):
		df = pd.DataFrame(self.data)

		file_exists = os.path.isfile(self.filepath)

		df.to_csv(self.filepath, mode='a', index=False, header=not file_exists)

		logging.info(f"Data {'appended' if file_exists else 'written'} to {self.filepath}")


class DataStoring():
	"""
	Context manager to (maybe) store action data generated in a trajectory, together with
	other auxilliary data.
	Stores the data as a csv and allows to append new data to an existing one.
	"""

	def __init__(self, filepath = None, func = None):
		self.storage = None

		if filepath is not None:
			self.storage = DataframeStoring(filepath, func)
		else:
			self.storage = NoneStoring()
	
	def __enter__(self):
		return self.storage
	
	def __exit__(self, exc_type, exc_val, exc_tb):
		self.storage.write()