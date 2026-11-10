__all__ = ["DataStoring"]

import os
import pandas as pd
import logging
from typing import Callable, Any, Dict

class NoneStoring():
	def add(self, entry, *args, **kwargs):
		pass
	def write(self):
		pass

class DataframeStoring():
	"""A class to store a list of items in a pandas Dataframe on disk.

	It currently supports storing the df as a human-readable .csv or a more efficient binary parquet (.pqt).
	Data is added incrementally and converted into the df separately: 
	this means that this object holds a copy of the data within itself, effective but might get resource-intensive.
	The data can be processed with a function provided at init time before being appended to the internal storage.
	"""
	
	def __init__(self, filepath: str, func: Callable):
		"""
		Args:
			filepath (str): where to store the dataframe on disk. 
				The extension of this path defines the encoding used. 
				Valid options are '.csv' for CSV and ('.pqt', '.parq', '.parquet') for parquet.
			func (callable): the function to apply to the data before it is added to the storage.
				Can take extra parameters, to be passed together with the data. 
		"""
		
		self.filepath = filepath

		self.data = []
		self.func: Callable[Any, Dict[str, Any]] = func

	def add(self, entry, *args, **kwargs):
		"""Add data to the internal storage.

		Args:
			entry (list): a list of data (numerical) to be appended to the internal storage after processing
			*args, **kwargs: extra parameters for the processing function
		"""
		
		self.data.append(self.func(entry, *args, **kwargs))

	def write(self):
		"""Convert the internal storage to a dataframe and store it on disk"""
		
		df = pd.DataFrame(self.data).explode(list(self.data[0].keys()), ignore_index=True)

		file_exists = os.path.isfile(self.filepath)

		ext = os.path.splitext(self.filepath)[-1]

		dirpath = os.path.dirname(self.filepath)
		os.makedirs(dirpath, exist_ok=True)

		if ext == '.csv':
			df.to_csv(self.filepath, mode='a', index=False, header=not file_exists)
			logging.info(f"Data {'appended' if file_exists else 'written'} to {self.filepath}")

		elif ext in ('.pqt', '.parq', '.parquet'):

			df.to_parquet(self.filepath, index=False)
			
			logging.info(f"Data written to a separate file in {self.filepath}")
		
		else:
			raise ValueError(f"Unsupported file extension: {ext}")



class DataStoring():
	"""Context manager to  store data generated in a trajectory, together with
	other auxilliary data.
	
	Stores the data as a dataframe, in either .csv or .pqt and allows to append new data to an existing one.
	Using this as a context manager means that the file is written and closed correctly at the exit.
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