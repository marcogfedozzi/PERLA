_all_ = ['TranslationalField', 'MisalignmentField', 'TMField']

import numpy as np

from numpy.typing import NDArray

from functools import partial
from babybotreprise.control.utils import Frame, ControllableFrame


class FField():
    """This class represents a vectorial field generated around a central point in SE(3).
    
    The effect of the field can be sampled at a specific point by calling the class (__call__).
    """
    def __init__(self, center: Frame,
                is_translational: bool = True, is_alignment: bool = False, 
                is_repulsive: bool = False,
                tr_func = None, al_func = None,
                radii: NDArray = np.array([0.0])):
        
        self.center = center
        self.is_translational = is_translational
        self.is_alignment = is_alignment
        self.is_repulsive = is_repulsive
        self.c = 1 if not self.is_repulsive else -1

        self.a = 0.0

        self.radii = np.asarray(radii, dtype=np.float64)

        if is_translational:
            self.get_trans_err = self._get_translational_error 
            self.tr_func = tr_func if tr_func is not None else get_linear_func()
        else: 
            self.get_trans_err = lambda x: 0
            self.tr_func = lambda x: 0

        if is_alignment:
            self.get_ori_err = self._get_misalignment_error
            self.al_func = al_func if al_func is not None else get_linear_func()
        else:
            self.get_ori_err = lambda x: 0
            self.al_func = lambda x: 0
        

        # Radii
        # if len == 1, cosine goes from radii to center
        # if len == 2, cosine goes from radii[0] to radii[1], 1 before, 0 after

        if np.all(self.radii <= 0): # Alway Active
            self.activation_func = lambda x: 1.0
        else:
            if len(self.radii) == 1:
                self.radii = np.array([0.0, self.radii[0]])
            else:
                assert self.radii[1] > self.radii[0], "The outer radius must be greater than the inner one."

            self.activation_func = get_cosine_func(self.radii[0], self.radii[1])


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

        return err
    
    def __call__(self, point: Frame):
        """Get the field effect at the specified SE(3) position."""

        self.a = self.activation_func(np.linalg.norm(self.center.xpos - point.xpos))
        
        return self.c * self.a * self._get_error(point)


TranslationalField  = partial(FField, is_translational=True, is_alignment=False)

MisalignmentField   = partial(FField, is_translational=False, is_alignment=True)

TMField             = partial(FField, is_translational=True, is_alignment=True)

def get_proportional_func(k: float = 1.0, pow: float = 1.0, s: float = 1.0, min: float = None, max: float = None, thresh: float = 1e-3) -> NDArray:

    # Only add clipping if min or max are specified, otherwise save computation
    # Note that I have to add clipping to the magnitude, before multiplying by the versor
    if min is None and max is None:
        magnitude = lambda d: (s*d)**pow
    else:
        if max is None: max = np.inf
        if min is None: min = 0.0

        magnitude = lambda d: np.clip((s*d)**pow, min, max)

    def func(x: NDArray) -> NDArray:
        d = np.linalg.norm(x)

        if d < thresh:
            return np.zeros_like(x)
        n = x/d

        return k * n * magnitude(d)
    
    return func

get_linear_func         = partial(get_proportional_func, pow=1.0)
get_quadratic_func      = partial(get_proportional_func, pow=2.0)
get_cubic_func          = partial(get_proportional_func, pow=3.0)
get_inverse_func        = partial(get_proportional_func, pow=-1.0)
get_inverse_square_func = partial(get_proportional_func, pow=-2.0)


def get_cosine_func(radius_in: float = 0.2, radius_out: float = 0.3) -> NDArray:
    """Generate a decreasing cosine function that goes from 1 to 0 in the interval [radius1, radius2]."""

    def func(x: NDArray) -> NDArray:
        d = np.linalg.norm(x)
        if d > radius_out:
            return np.zeros_like(x)
    
        if d < radius_in:
            return 1
        
        n = x/d

        return 1/2 * (1 + np.cos(np.pi/(radius_out-radius_in) * (d-radius_in)))

    return func

# Pipeline:
# generate the fields
# create an EEF point
# assign the fields to the EEF point
# in the loop: for each EEF point, get the fields' effects and sum them
# in the loop: compute the velocity values in joint space