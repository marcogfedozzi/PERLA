__all__ = ['TouchPlotter']

import matplotlib.pyplot as plt
from mimoEnv.envs.mimo_env import MIMoEnv
import mimoEnv.utils as me_utils


class TouchPlotter:
    def __init__(self, env:MIMoEnv,  limit=1.0, title="Touch sensor points", s_size=10):
        self.env = env
        self.title = title
        self.limit = limit

        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.s_size = s_size


        plt.show(block=False)
        

    def plot_touch_sensors(self):

        self.ax.clear()
        self.ax.set_title(self.title)
        self.ax.set_xlim([-self.limit, self.limit])
        self.ax.set_ylim([-self.limit, self.limit])
        self.ax.set_zlim([-self.limit, self.limit])
        self.ax.set_box_aspect((1, 1, 1))

        for body_id in self.env.touch.sensor_positions:
            # Get points in body coordinates
            pts = self.env.touch.sensor_positions[body_id]

            # Get points in world coordinates
            w_pts = me_utils.body_pos_to_world(self.env.data, pts, body_id)

            self.ax.scatter(w_pts[:, 0], w_pts[:, 1], w_pts[:, 2], s=self.s_size)

        plt.draw()
        plt.pause(0.001)

        # TODO: check why all points are at [0,0,0]