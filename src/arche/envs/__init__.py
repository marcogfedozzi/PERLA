from gymnasium.envs.registration import register
from .toy_motion import *

register(id='MIMoToysEnv-v0',
         entry_point='perla.envs:MIMoToysEnv',
         max_episode_steps=None,
         kwargs={
                 "render_mode": "human",
                },
        ) 
