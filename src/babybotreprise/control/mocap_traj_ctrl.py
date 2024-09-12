# Control a mocap body

import numpy as np
from babybotreprise.control.frames import iFrame, ControllableFrame, StaticFrame
from babybotreprise.control.timers import GeneratorTimer, DeltaTimer, cTimer, flagTimer
import babybotreprise.control.frames as bf


import mimoEnv.envs.mimo_env as me
import mimoEnv.utils as me_utils

from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from typing import List, Tuple
from numpy.typing import NDArray
from collections import deque

from typing import Callable

import logging

from functools import partial

import mujoco


class MocapControl:
    class StackEntry:
        def __init__(self, sim_data: mujoco.MjData, target: iFrame, time: float, func: Callable):
            self.target = target
            self.timer  = GeneratorTimer()(sim_data,time)
            self.func   = partial(func, self.target, self.timer)

    def __init__(self, env: me.MIMoEnv, mocap_name: str, equality_name: str,
                 MIMo_body_collision: str = "hip"):
        """
        Initialize the MocapControl class.

        Args:
            env (me.MIMoEnv): The MIMoEnv environment object.
            mocap_name (str): The name of the mocap body.
        """

        self.env = env
        self.mocap = ControllableFrame(env, mocap_name)
        self.ctrl_obj_id = None
        self.ctrl_obj_geoms_idrange = None
        self.timer = None
        self.wait_timer = None

        self.wait_before_eq_toggle = 0.5

        self.init_frame = None
        self.return_to_init_time = -1

        self.dt_timer = DeltaTimer(self.env.data, maxlen=100)

        self.v = 0

        self.eq_id = self.env.model.eq(equality_name).id
        
        self.env.model.eq(equality_name).active = 0

        self._move_foo = self._no_motion

        self.stack = deque()
        self.current_op: self.StackEntry = None

        # Collision
        if MIMo_body_collision is not None:
            self.body_collision_geoms_idrange = me_utils.get_geoms_for_body_tree(self.env.model, self.env.model.body(MIMo_body_collision).id)
            if self.body_collision_geoms_idrange is None:
                logging.error(f"Could not find body {MIMo_body_collision} for collision detection")
        else:
            self.body_collision_geoms_idrange = None

    def set_controlled_object(self, name: str):

        self.ctrl_obj_id = self.env.model.body(name).id
        self.ctrl_obj_geoms_idrange = me_utils.get_geoms_for_body_tree(self.env.model, self.ctrl_obj_id)

        logging.debug(f"Setting controlled object to {name} [{self.ctrl_obj_id}]")

        # Modify equality constraint setting this body as the controlled one
        self.env.model.eq_obj2id[self.eq_id] = self.ctrl_obj_id


    def add_target(self, target: iFrame, time: float, wait: float = 0, check_collision: bool = False):
        """
        Set the target frame and time for the motion.

        Args:
            target (Frame): The target frame.
            time (float): The time for the motion.
        """

        func = self.check_collision if check_collision else lambda x: x

        self.stack.append(self.StackEntry(self.env.data, target, time, func(self._reach_point)))
        if wait > 0:
            self.stack.append(self.StackEntry(self.env.data, target, wait, func(self._wait)))

    def return_to_init(self, time: float):
        self.return_to_init_time = time

    def init_motion(self):
        """Initialize the motion of the mocap body."""

        # Move the mocap to the controlled body
        self.mocap.xpos = self.env.data.xpos[self.ctrl_obj_id]
        self.mocap.xmat = self.env.data.xmat[self.ctrl_obj_id]

        if self.return_to_init_time > 0:
            self.stack.append(
                self.StackEntry(
                    self.env.data, 
                    StaticFrame(frame=self.mocap), self.return_to_init_time, self._reach_point)
                )
            
            self.return_to_init_time = -1 # reset for future calls

        self.stack.insert(0, self.StackEntry(self.env.data, None, 0, self._activate_constraint))
        self.stack.insert(0, self.StackEntry(self.env.data, None, self.wait_before_eq_toggle, self._wait))
        self._close_stack()


        self.dt_timer.reset()

        self._next_target()

    def _close_stack(self):
        self.stack.append(self.StackEntry(self.env.data, None, 0, self._deactivate_constraint))
        self.stack.append(self.StackEntry(self.env.data, None, 0, self._no_motion))

    def move(self):
        """Move the mocap body."""
        self.dt_timer.step()

        # WARN: if the object passes too close to the body we switch to the next target
        # this is a very naive way to detect collisions and mostly results in skipping all steps until
        # the object is dropped. This obj collision does not check whether the object is moving towards or
        # away from the body. To be improved.
        done = self.current_op.func()

        if done:
            self._next_target()

    def _activate_constraint(self, *args, **kwargs):
        self.env.model.eq_active[self.eq_id] = 1
        return True

    def _deactivate_constraint(self, *args, **kwargs):
        self.env.model.eq_active[self.eq_id] = 0
        self.ctrl_obj_id = None
        self.ctrl_obj_geoms_idrange = None

        return True
    
    def _no_motion(self, *args, **kwargs):
        """
        Do nothing.
        
        By returning False it prevents the stack from moving to the next (inexistent) target.
        """
        
        return False

    def _wait(self, target: iFrame, timer: cTimer):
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
    
    def add_linear_oscillation(self, amplitude: float, frequency: float, time: float, xz_vel_noise: Tuple[float, float] = (0, 0)):
        self.stack.append(self.StackEntry(self.env.data, self.stack[-1].target, time, self._oscillate_linear(amplitude, frequency, xz_vel_noise)))

    def _oscillate_linear(self, amplitude: float, frequency: float, xz_vel_noise: Tuple[float, float] = (0, 0)):
        def foo(f: iFrame, t: cTimer):
            delta_t = t.time_left()

            dt = self.dt_timer.dt

            if delta_t <= dt:
                return True

            self.v = amplitude * np.cos(2 * np.pi * frequency * t.time_passed_frac()) * frequency * 2 * np.pi / t.T

            frame_to_world_ori = f.xmat

            xv, zv = np.random.normal(0, 1, 2) * np.array(xz_vel_noise)

            self.mocap.xpos += frame_to_world_ori.dot(np.array([xv, self.v, zv])*dt)

            return False

        return foo
    
    def add_rotation_oscillation(self, amplitude: float, frequency: float, time: float):
        self.stack.append(self.StackEntry(self.env.data, self.stack[-1].target, time, self._oscillate_rotation(amplitude, frequency)))

    def _oscillate_rotation(self, amplitude: float, frequency: float):
        def foo(f: iFrame, t: cTimer):
            delta_t = t.time_left()

            dt = self.dt_timer.dt

            if delta_t <= dt:
                return True

            w = amplitude * np.cos(2 * np.pi * frequency * t.time_passed_frac()) * frequency * 2 * np.pi / t.T
            # rotate the mocap arund the local x axis (assumed to be aligned with the target)

            r = R.from_quat(me_utils.quat_wlast(self.mocap.xquat)) *  R.from_rotvec(np.array([w*dt, 0, 0]))

            self.mocap.xquat = me_utils.quat_wfirst(r.as_quat())

            return False

        return foo
    
    def add_oscillation(self, 
                        rotation_amp: float, rotation_freq: float, 
                        linear_amp: float, linear_freq: float, 
                        time: float, check_collision: bool = False):
        
        
        rot_func = self._oscillate_rotation(rotation_amp, rotation_freq)
        lin_func = self._oscillate_linear(linear_amp, linear_freq)

        lin_rot_oscillate = lambda f, t: (lin_func(f, t) or rot_func(f, t))

        oscillate = self.check_collision(lin_rot_oscillate) if check_collision else lin_rot_oscillate
        
        self.stack.append(self.StackEntry(self.env.data, self.stack[-1].target, time, oscillate))

    def _detect_obj_collision(self):
        """Detect whether there is a collision between the controlled object and the body.
        
        This is far from the most efficient way to do this, but it is the most straightforward.
        """

        if self.ctrl_obj_geoms_idrange is None:
            return False

        for c in self.env.data.contact: # (ncon, 1)

            if self.ctrl_obj_geoms_idrange.start <= c.geom1 < self.ctrl_obj_geoms_idrange.stop and\
                self.body_collision_geoms_idrange.start <= c.geom2 < self.body_collision_geoms_idrange.stop:
                    
                    logging.warn(f"Collision detected between controlled object [{mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)}] and body [{mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)}]")
                    return True
            
            elif self.ctrl_obj_geoms_idrange.start <= c.geom2 < self.ctrl_obj_geoms_idrange.stop and\
                self.body_collision_geoms_idrange.start <= c.geom1 < self.body_collision_geoms_idrange.stop:

                    logging.warn(f"Collision detected between controlled object [{mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)}] and body [{mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)}]")
                    return True
            
    def check_collision(self, func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            if self._detect_obj_collision():
                return True
            return result
        return wrapper

class AutonomousMocapControl(MocapControl):
    """
    A meta-controller that randomly selects the target to move around,
    as well as the parameters of its motion and the time between motions.
    """
    DEFAULT_PATH_PARAMS = {
        "raise": {"time": (1, 3), "wait": (0, 1), "offset": {"min" :(-0.1,-0.1,0.1), "max": (0.1,0.1,0.5)}, "check_collision": False},
        "approach": {"time": (1, 3), "wait": (0, 1), "offset": {"min": (0.3,0.1,0.0), "max":(0.5,0.3,0.2)}, "check_collision": False},
        "front": {"time": (1, 3), "wait": (0, 1), "offset": {"min": (0.2,-0.1,0.0), "max": (0.3,0.1,0.2)}, "check_collision": False},
        "oscillation": {
            "check_collision": False,
            "rotation": {
                "amplitude": (0, np.pi/3),
                "frequency": (1, 6),
                "time": (2, 3),
            },  
            "linear": {
                "amplitude": (0.05, 0.15),
                "frequency": (1, 3),
                "time": (2, 3),
                "xz_vel_noise": (0, 0.2)
            },
        } 
    }

    def __init__(self, env: me.MIMoEnv, mocap_name: str, equality_name: str, 
                 time_between_motions: float, num_toys: int,
                 path_params: dict = {}, offset_body: str = "upper_body"
                 ):
        super().__init__(env, mocap_name, equality_name)

        self.sched_timer = flagTimer(env.data, time_between_motions*0.9)
        self.wait_before_eq_toggle = time_between_motions*0.1
        self.num_toys = num_toys
        self.offset_body = offset_body

        self.path_params = self.DEFAULT_PATH_PARAMS

        self.path_params.update(path_params) # NO check here

    def start(self):
        self.sched_timer.on()

    def step(self):
        if self.sched_timer():
            logging.debug("Picking new item")
            self.sched_timer.off()
            self._reset_stack()
            self._sample_motion()

            self.init_motion()

        if self.current_op is not None:
            self.move()

        return False
    
    def _close_stack(self, *args, **kwargs):
        """Activate the timer for the next motion"""

        self.stack.append(self.StackEntry(self.env.data, None, 0, self._deactivate_constraint))
        self.stack.append(self.StackEntry(self.env.data, None, 0, self._activate_timer))
        self.stack.append(self.StackEntry(self.env.data, None, 0, self._no_motion))

        return self._no_motion(*args, **kwargs)
    
    def _activate_timer(self, *args, **kwargs):
        logging.debug("Reactivating timer")
        self.sched_timer.on()
        return True
    
    def _reset_stack(self):
        self.stack.clear()
        self.current_op = None
    
    def _sample_motion(self):

        moved_toy = "toy" + str(np.random.randint(0, self.num_toys))
        raised_frame = bf.StaticFrame(
            frame=bf.OffsetFrame(self.env, moved_toy, "body", 
                                offset=np.random.uniform(self.path_params["raise"]["offset"]["min"], self.path_params["raise"]["offset"]["max"]),
                                offset_in_world_coords=True)
        )

        _, oy, _ = me_utils.world_pos_to_body(self.env.data, raised_frame.xpos, self.env.data.body("upper_body").id)

        head_approach_frame = bf.OffsetFrame(self.env, self.offset_body, "body", 
                            offset=np.array([1,np.sign(oy),1]) * np.random.uniform(self.path_params["approach"]["offset"]["min"], self.path_params["approach"]["offset"]["max"]),
        )
        head_front_frame = bf.OffsetFrame(self.env, self.offset_body, "body", 
                                        offset=np.random.uniform(self.path_params["front"]["offset"]["min"], self.path_params["front"]["offset"]["max"]),
        )

        self.set_controlled_object(moved_toy)
        self.add_target(raised_frame, np.random.uniform(*self.path_params["raise"]["time"]))
        self.add_target(head_approach_frame, 
                        np.random.uniform(*self.path_params["approach"]["time"]), 
                        np.random.uniform(*self.path_params["approach"]["wait"]),
                        check_collision=self.path_params["approach"]["check_collision"])
        self.add_target(head_front_frame, 
                        np.random.uniform(*self.path_params["front"]["time"]), 
                        np.random.uniform(*self.path_params["front"]["wait"]),
                        check_collision=self.path_params["front"]["check_collision"])
        
        self.add_oscillation(
            np.random.uniform(*self.path_params["oscillation"]["rotation"]["amplitude"]), np.random.uniform(*self.path_params["oscillation"]["rotation"]["frequency"]), 
            np.random.uniform(*self.path_params["oscillation"]["linear"]["amplitude"]), np.random.uniform(*self.path_params["oscillation"]["linear"]["frequency"]), 
            np.random.uniform(*self.path_params["oscillation"]["rotation"]["time"]),
            check_collision=self.path_params["oscillation"]["check_collision"])
        
        self.add_target(head_approach_frame, 
                        np.random.uniform(*self.path_params["approach"]["time"]), 
                        np.random.uniform(*self.path_params["approach"]["wait"]),
                        check_collision=self.path_params["approach"]["check_collision"])
        self.add_target(raised_frame,
                        np.random.uniform(*self.path_params["raise"]["time"]),
                        check_collision=self.path_params["raise"]["check_collision"])
