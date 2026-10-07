import numpy as np

from numpy.typing import NDArray
from typing import List

from arche.control import XField
from arche.control.frames import Frame


class EEFPoint():
    def __init__(self, point: Frame, name: str = ""):
        self.point = point
        self.fields = []
        self.name = name
    
    def __repr__(self):
        
        return f"[{self.name.upper()}] EEFPoint({self.point}) || fields: {self.fields}"