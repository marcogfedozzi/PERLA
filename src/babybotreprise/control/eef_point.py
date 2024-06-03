import numpy as np

from numpy.typing import NDArray
from typing import List

from functools import partial

from babybotreprise.control import TranslationalField, MisalignmentField, TMField, VField
from babybotreprise.control.utils import Frame


class EEFPoint():
    def __init__(self, point: Frame):
        self.point = point
        self.fields = []
    
    def add_field(self, field: VField):
        assert isinstance(field, VField), f"object {field} shoult be of type VField"
        self.fields.append(field)
    
    def add_fields(self, fields: List):
        for field in fields:
            self.add_field(field)

    def compute_effect(self):
        """Sum the current effect of every field in this point."""

        effect = np.zeros(6)

        for field in self.fields:
            effect += field(self.point)
        return effect