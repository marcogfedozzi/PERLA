import numpy as np
import matplotlib.pyplot as plt

poap = np.pi/3
azap = np.pi/8

N = 1000
r = 0.5
MIN_RADIUS = 0.1

center = np.array([0.1, 0.0, 0.2])
#center = np.array([0.0, 0.0, 0.0])


polar = np.random.uniform(-poap, poap, N)
azimuth = np.random.uniform(-azap+np.pi/2, azap+np.pi/2, N)
radius = np.random.uniform(MIN_RADIUS, r, N)

point = np.zeros((N, 3), dtype=np.float64)

point[:, 0] = radius * np.sin(azimuth) * np.cos(polar)
point[:, 1] = radius * np.sin(azimuth) * np.sin(polar)
point[:, 2] = radius * np.cos(azimuth)

point += center

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(point[:, 0], point[:, 1], point[:, 2])
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.show()