import numpy as np

from numpy.typing import NDArray
from typing import List

from babybotreprise.control import XField
from babybotreprise.control.frames import Frame


class EEFPoint():
    def __init__(self, point: Frame, name: str = ""):
        self.point = point
        self.fields = []
        self.name = name
    
#    def add_field(self, field: XField):
#        assert isinstance(field, XField), f"object {field} shoult be a (V,F)Field, found instead {field.__class__.__name__} {field}"
#        self.fields.append(field)
#    
#    def add_fields(self, fields: List):
#        for field in fields:
#            self.add_field(field)
#
#    def compute_effect(self, qvel: NDArray):
#        """Sum the current effect of every field in this point."""
#
#        # NOTE: qvel could be accessed directly from the point.env.data.qvel,
#        # but this is less readable, considering that the qvel is not really
#        # a property of the point, but of the whole scene.
#
#        effect = np.zeros(6)
#
#        for field in self.fields:
#            effect += field(self.point, qvel)
#        return effect
    
    def __repr__(self):
        
        return f"[{self.name.upper()}] EEFPoint({self.point}) || fields: {self.fields}"