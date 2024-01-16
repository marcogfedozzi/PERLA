import gymnasium as gym
from matplotlib.pyplot import imshow

env = gym.make('Humanoid-v4', render_mode='human')

state, info = env.reset()

for _ in range(1000):
		img  = env.render()
		action = env.action_space.sample()
		state, reward, terminate, truncate, info = env.step(action)
		if terminate or truncate:
				env.reset()

breakpoint()