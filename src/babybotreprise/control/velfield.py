_all_ = ['TranslationalField', 'MisalignmentField', 'TMField']

import numpy as np

from numpy.typing import NDArray

from functools import partial
from babybotreprise.control.utils import Frame


class VField():
    """This class represents a vectorial field generated around a central point in SE(3).
    
    The effect of the field can be sampled at a specific point by calling the class (__call__).
    """
    def __init__(self, center: Frame,
                is_translational: bool = True, is_alignment: bool = False, 
                is_repulsive: bool = False,
                tr_func = None, al_func = None,
                radius: float = -1):
        
        self.center = center
        self.is_translational = is_translational
        self.is_alignment = is_alignment
        self.is_repulsive = is_repulsive
        self.c = 1 if not self.is_repulsive else -1

        self.radius = radius

        self.tr_func = tr_func if tr_func is not None else get_linear_func()
        self.al_func = al_func if al_func is not None else get_linear_func()

        self.get_trans_err = self._get_translational_error  if self.is_translational    else lambda x: np.zeros(3)
        self.get_ori_err   = self._get_misalignment_error   if self.is_alignment        else lambda x: np.zeros(3)


        if self.radius > 0:
            self.get_err = lambda point, eef_k: self._get_error(point, eef_k) if self._field_influence(point) else np.zeros(6)
        else:
            self.get_err = self._get_error


    def _get_misalignment_error(self, point: Frame):
        """Get the orientation error between the end effector and the target.
        
        This is used to align the end effector (better, its eef_k vector) with the segment of
        distance to this point.
        """

        xpos    = point.xpos
        xmat    = point.xmat.reshape(3, 3)
        k       = point.k

        w_k_eef = xmat @ k
        d = self.center.xpos - xpos
        d_versor = d / np.linalg.norm(d)
        
        cp = np.cross(w_k_eef, d_versor)
        cp_norm = np.linalg.norm(cp)

        theta = np.arcsin(cp_norm)
        n = cp / cp_norm
        rho = theta * n # [3,]

        return rho
    
    def _get_translational_error(self, point: Frame):
        """Get the translational error between the end effector and the target.
        
        This is used to align the end effector with the segment of distance to this point.
        """

        return self.center.xpos - point.xpos
    
    def _get_error(self, point: Frame):
        err = np.zeros(6)

        err[:3] = self.tr_func(self.get_trans_err(point))
        err[3:] = self.al_func(self.get_ori_err(point))

        return self.c * err
    
    def _field_influence(self, point: Frame):
        d = np.linalg.norm(self.center.xpos - point.xpos)
        return d < self.radius if self.radius > 0 else True
    
    def __call__(self, point: Frame):
        """Get the field effect at the specified SE(3) position."""
        
        return self.get_err(point)


TranslationalField  = partial(VField, is_translational=True, is_alignment=False)

MisalignmentField   = partial(VField, is_translational=False, is_alignment=True)

TMField             = partial(VField, is_translational=True, is_alignment=True)

def get_proportional_func(k: float = 1.0, pow: float = 1.0) -> NDArray:

    def func(x: NDArray) -> NDArray:
        d = np.linalg.norm(x)

        if d < 1e-3:
            return np.zeros_like(x)
        n = x/d

        return k * n * d**pow

    return func

get_linear_func         = partial(get_proportional_func, pow=1.0)
get_quadratic_func      = partial(get_proportional_func, pow=2.0)
get_inverse_func        = partial(get_proportional_func, pow=-1.0)
get_inverse_square_func = partial(get_proportional_func, pow=-2.0)

def get_cosine_func(k: float = 1.0, radius: float = 0.2) -> NDArray:

    def func(x: NDArray) -> NDArray:
        d = np.linalg.norm(x)
        if d > radius:
            return np.zeros_like(x)
        
        n = x/d

        return k/2 * (1 + np.cos(np.pi/radius * d)) * n

    return func

# Pipeline:
# generate the fields
# create an EEF point
# assign the fields to the EEF point
# in the loop: for each EEF point, get the fields' effects and sum them
# in the loop: compute the velocity values in joint space