# Control a mocap body

import numpy as np
from babybotreprise.control.frames import iFrame, ControllableFrame, StaticFrame
from babybotreprise.control.timers import GeneratorTimer, DeltaTimer, cTimer

import mimoEnv.envs.mimo_env as me
import mimoEnv.utils as me_utils

from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from numpy.typing import NDArray
from collections import deque

from typing import Callable

import logging

from functools import partial


class MocapControl:
    class StackEntry:
        def __init__(self, target: iFrame, time: float, func: Callable):
            self.target = target
            self.timer  = GeneratorTimer()(time)
            self.func   = partial(func, self.target, self.timer)

    def __init__(self, env: me.MIMoEnv, mocap_name: str, equality_name: str):
        """
        Initialize the MocapControl class.

        Args:
            env (me.MIMoEnv): The MIMoEnv environment object.
            mocap_name (str): The name of the mocap body.
        """

        self.env = env
        self.mocap = ControllableFrame(env, mocap_name)
        self.ctrl_obj_id = None
        self.timer = None
        self.wait_timer = None

        self.init_frame = None

        self.dt_timer = DeltaTimer(maxlen=100)

        self.v = 0

        self.eq_id = self.env.model.eq(equality_name).id
        
        self.env.model.eq(equality_name).active = 0

        self._move_foo = self._no_motion

        self.stack = deque()
        self.current_op: self.StackEntry = None

    def set_controlled_object(self, name: str):

        self.ctrl_obj_id = self.env.model.body(name).id

        # Move the mocap to the controlled body
        self.mocap.xpos = self.env.data.body(name).xpos
        self.mocap.xmat = self.env.data.body(name).xmat

        # Modify equality constraint setting this body as the controlled one
        self.env.model.eq_obj2id[self.eq_id] = self.ctrl_obj_id


    def add_target(self, target: iFrame, time: float, wait: float = 0):
        """
        Set the target frame and time for the motion.

        Args:
            target (Frame): The target frame.
            time (float): The time for the motion.
        """

        self.stack.append(self.StackEntry(target, time, self._reach_point))
        if wait > 0:
            self.stack.append(self.StackEntry(target, wait, self._wait_at_target))

    def init_motion(self, return_trip_time: float = -1):
        """Initialize the motion of the mocap body."""

        if return_trip_time > 0:
            self.stack.append(
                self.StackEntry(
                    StaticFrame(frame=self.mocap), return_trip_time, self._reach_point)
                )


        self.stack.append(self.StackEntry(None, 0, self._deactivate_constraint))
        self.stack.append(self.StackEntry(None, 0, self._no_motion))

        # Activate the equality constraint
        self.env.model.eq_active[self.eq_id] = 1

        self.dt_timer.reset()

        self._next_target()

    def move(self):
        """Move the mocap body."""
        self.dt_timer.step()

        done = self.current_op.func()

        if done:
            self._next_target()

    def _deactivate_constraint(self, *args, **kwargs):
        self.env.model.eq_active[self.eq_id] = 0
        return True

    def _no_motion(self, *args, **kwargs):
        """
        Do nothing.
        
        By returning False it prevents the stack from moving to the next (inexistent) target.
        """
        
        return False

    def _wait_at_target(self, target: iFrame, timer: cTimer):
        return timer()

    def _next_target(self):
        
        self.current_op = self.stack.popleft() # remove the reached target form the queue
        self.current_op.timer.reset()
        logging.debug(f"Target reached, {len(self.stack)-2} targets left")
    
    def _reach_point(self, f: iFrame, t: cTimer):

        delta_t = t.time_left()

        dt = self.dt_timer.dt

        delta_pos = f.xpos - self.mocap.xpos
        norm_delta_pos = np.linalg.norm(delta_pos) # magnitude distance


        if delta_t <= dt:
            return True
        
        if norm_delta_pos > 1e-3:
        
            n_delta_pos = delta_pos / norm_delta_pos # direction distance
            v = norm_delta_pos / delta_t
            dx = n_delta_pos * v * dt
            self.mocap.xpos += dx

        # Compute the rotation
        
        # use Slerp to interpolate between the current orientation and the target orientation, after time dt from now
        self.mocap.xquat = me_utils.quat_wfirst(
            Slerp([0, delta_t], R.from_matrix([self.mocap.xmat, f.xmat]))(dt).as_quat()
        )

        return False