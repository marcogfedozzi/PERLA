import numpy as np

import babybotreprise as bbr
from mimoEnv.envs.mimo_env import MIMoEnv

from babybotreprise.control.utils import JointGroup
from collections import deque

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import ticker

from numpy.typing import NDArray
from abc import ABC, abstractmethod

class JointPlotter(ABC):
    def __init__(self, env: MIMoEnv, joint_group: JointGroup, win_size: int = 100, target_joint_values: dict = None, * args, **kwargs):
        self.env = env
        self.joint_group = joint_group
        self.win_size = win_size

        self.ranges: NDArray = self._get_ranges()

        self.fig, self.ax = plt.subplots(figsize=(10, 10), layout='constrained')

        # Buffer construction #
        self.buffer = np.zeros((len(self.joint_group['joint_names']), win_size, 2))
        self.buffer[:, :, 0] = np.arange(win_size)
        self.buffer[:, :, 1] = np.arange(len(self.joint_group['joint_names']))[:, None] + 1/3

        self.col = LineCollection(self.buffer, array=np.arange(len(self.joint_group['joint_names'])), cmap='cool', linewidth=1)
        self.ax.add_collection(self.col)
        # ------------------- #

        # Visual constructions #
        delim_lines_low = np.zeros_like(self.buffer)
        delim_lines_low[:, :, 0] = np.arange(win_size)
        delim_lines_low[:, :, 1] = np.arange(len(self.joint_group['joint_names']))[:, None]

        delim_lines_high = np.zeros_like(self.buffer)
        delim_lines_high[:, :, 0] = np.arange(win_size)
        delim_lines_high[:, :, 1] = np.arange(len(self.joint_group['joint_names']))[:, None] + 2/3

        midline = np.zeros((len(self.joint_group['joint_names']), win_size, 2))
        midline[:, :, 0] = np.arange(win_size)
        midline[:, :, 1] = np.arange(len(self.joint_group['joint_names']))[:, None] + 1/3

        for i in range(0, delim_lines_low.shape[0], 1):
            self.ax.fill_between(delim_lines_low[i, :, 0], delim_lines_low[i, :, 1], delim_lines_high[i, :, 1], color='gray', alpha=0.1)

        self.ax.add_collection(LineCollection(midline, color='gray', linewidth=0.5, linestyles='--'))
        # -------------------- #

        # Target Joints #
        target_jp = []
        for i, jnt_name in enumerate(self.joint_group['joint_names']):
            if jnt_name in target_joint_values:
                target_jp.append((target_joint_values[jnt_name]-self.ranges[i, 0])/(self.ranges[i, 1] - self.ranges[i, 0])*2/3+self.buffer[i, -1, 1]) # offset by plot-related 0 value of i-th joint
                
        if len(target_jp) > 0:
            tgt_jnt_buff = np.zeros((len(target_jp), win_size, 2))
            tgt_jnt_buff[:, :, 0] = np.arange(win_size)
            tgt_jnt_buff[:, :, 1] = np.array(target_jp)[:, None]
            self.ax.add_collection(LineCollection(tgt_jnt_buff, color='red', linewidth=0.5, linestyles='--', alpha=0.8))
        # ------------- #

        self.ax.set_xlim(0, self.win_size)

        ticks = np.arange(len(self.joint_group['joint_names'])*3)/3.0

        minor_labels = [f"{val:.2f}" for val in self.ranges.flatten()]
        major_labels = [x.replace('robot:', '').replace('left', 'L').replace('right','R') for x in self.joint_group['joint_names']]

        self.ax.set_yticks(ticks[np.setdiff1d(np.arange(len(ticks)), np.arange(1, len(ticks), 3))], labels=minor_labels, minor=True)
        self.ax.set_yticks(ticks[1::3], labels=major_labels, minor=False)
        self.ax.tick_params(axis='y', which='major', labelsize=8)
        self.ax.tick_params(axis='y', which='minor', labelsize=6)

        self.ax.set_xticks(np.arange(0, self.win_size, 10), labels=np.arange(-self.win_size, 0, 10))

        [self.ax.spines[side].set_visible(False) for side in self.ax.spines]
        self.ax.grid(visible=True, axis='y', color='#AAAAAA', linestyle='--', linewidth=0.5)
        self.ax.grid(visible=True, axis='x', color='#EEEEEE', linestyle='--', linewidth=0.5)
        plt.draw()


    def _normalize_ranges(self, qpos: np.ndarray) -> np.ndarray:
        return (qpos - self.ranges[:,0]) / (self.ranges[:, 1] - self.ranges[:, 0]) * 2/3 - 1/3
    
    def _vshift_qpos(self, qpos: np.ndarray) -> np.ndarray:
        return qpos + np.arange(len(self.joint_group['joint_names'])) + 1/3
    
    def _update_buffer(self, qpos: np.ndarray) -> None:
        self.buffer[:, :-1, 1] = self.buffer[:, 1:, 1]
        self.buffer[:, -1, 1] = qpos
    
    def plot(self):
        
        qvalues = self._get_values()
        qvalues = self._normalize_ranges(qvalues)
        qvalues = self._vshift_qpos(qvalues)
        self._update_buffer(qvalues)

        self.col.set_segments(self.buffer)

        self.ax.draw_artist(self.col) # redraw only the joint signals

        self.fig.canvas.flush_events()

    @abstractmethod
    def _get_values(self):
        pass
    
    @abstractmethod
    def _get_ranges(self):
        pass

class QposJointPlotter(JointPlotter):
    def _get_ranges(self):
        return self.env.model.jnt_range[self.joint_group['joint_ids']]
    
    def _get_values(self):
        return self.env.data.qpos[self.joint_group['q_ids']]

class QvelJointPlotter(JointPlotter):
    def __init__(self, env: MIMoEnv, joint_group: JointGroup, win_size: int = 100, target_joint_posture: dict = None, rangelim: float = 5.0):
        self.rangelim = rangelim
        super().__init__(env, joint_group, win_size, target_joint_posture)

    def _get_ranges(self):
        return np.ones((len(self.joint_group['joint_ids']), 2)) * self.rangelim * [-1, 1]
    
    def _get_values(self):
        return self.env.data.qvel[self.joint_group['dof_ids']]
    
class QaccJointPlotter(JointPlotter):
    def __init__(self, env: MIMoEnv, joint_group: JointGroup, win_size: int = 100, target_joint_posture: dict = None, rangelim: float = 5.0):
        self.rangelim = rangelim
        super().__init__(env, joint_group, win_size, target_joint_posture)
        
    def _get_ranges(self):
        return np.ones((len(self.joint_group['joint_ids']), 2)) * self.rangelim * [-1, 1]
    
    def _get_values(self):
        return self.env.data.qacc[self.joint_group['dof_ids']]
    
class CtrlJointPlotter(JointPlotter):
    def _get_ranges(self):
        return self.env.model.actuator_ctrlrange[self.joint_group['actuator_ids']]
    
    def _get_values(self):
        return self.env.data.ctrl[self.joint_group['actuator_ids']]