""" Hierarchical controller for the babybot.

Coordinates multiple hierarchical operational-space goals using nullspace control.
See https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/

"""

import numpy as np
import mujoco

import mimoEnv.envs.mimo_env as me

from babybotreprise.control.controller import PoseController, PostureController

class HierarchicalController:
    """Hierarchical controller for the babybot.

    Controls multiple operational-space goals using nullspace control.
    """

    def __init__(self, env: me.MIMoEnv, controllers=[], weights=None, **kwargs):
        """
        NOTE: the order of the controllers is important, as the first one has the highest priority.
        """

        self.model = env.model
        self.data = env.data

        self.controllers = []
        self.weights = []

        if weights is None:
            weights = np.ones(len(controllers))
        else:
            assert len(controllers) == len(weights), "Invalid number of weights"

        for c, w in controllers, weights:
            self.add_controller(c, w)

    def add_controller(self, controller: PoseController | PostureController, weight=1.0):
        """Add a controller to the hierarchy."""
        assert isinstance(controller, PoseController) or isinstance(controller, PostureController), f"Invalid controller type: {type(c)}"

        self.controllers.append(controller)
        self.weights.append(weight)

    def update_priority(self, old_index, new_index):
        """Update the priority of a controller."""
        self.controllers.insert(new_index, self.controllers.pop(old_index))
        self.weights.insert(new_index, self.weights.pop(old_index))
    
    def swap_priority(self, index1, index2):
        """Swap the priority of two controllers."""
        self.controllers[index1], self.controllers[index2] = self.controllers[index2], self.controllers[index1]
        self.weights[index1], self.weights[index2] = self.weights[index2], self.weights[index1]
    
    def remove_controller(self, index):
        """Remove a controller from the hierarchy."""
        self.controllers.pop(index)
        self.weights.pop(index)

    def get_nullspaces(self):
        """
        Compute the nullspace of the controller.
        
        Q_0 = I
        Q__i = Q_{i-1} * (I - (J_i^T Q_{i-1})*(J_i^T Q_{i-1}^(T+)))

        Where J^(T+) := M_xee @ J_ee @ M^(-1)
        """
        nullspace = np.eye(self.env.model.nu)

        # TODO

        return nullspace

    def step(self):
        """Step all controllers."""
        ctrl = np.zeros((self.env.model.nu), dtype=np.float64) # control signal

        for controller in self.controllers:
            ctrl += controller.step()

        return ctrl