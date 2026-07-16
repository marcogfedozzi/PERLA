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
	def __init__(self, filepath, func: Callable):
		self.filepath = filepath

		self.data = []
		self.func = func

	def add(self, entry, *args, **kwargs):
		self.data.append(self.func(entry, *args, **kwargs))

	def write(self):
		df = pd.DataFrame(self.data)

		file_exists = os.path.isfile(self.filepath)

		ext = os.path.splitext(self.filepath)[-1]

		if ext == '.csv':
			df.to_csv(self.filepath, mode='a', index=False, header=not file_exists)
			logging.info(f"Data {'appended' if file_exists else 'written'} to {self.filepath}")

		elif ext in ('.pqt', '.parq', '.parquet'):
			#logging.warning("Parquet file storage is still experimental!")
			dirpath = os.path.dirname(self.filepath)
			os.makedirs(dirpath, exist_ok=True)

			df.to_parquet(self.filepath, index=False)
			
			logging.info(f"Data written to a separate file in {self.filepath}")
		
		else:
			raise ValueError(f"Unsupported file extension: {ext}")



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