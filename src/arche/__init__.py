#__all__ = ['actors', 'vision', 'control', 'visualizers', 'coordinated_actor', 'envs', 'training', 'utils']
# 
#def __dir__():
#    return __all__
#
#from .actors import *
#from .vision import *
#from .training import *
#from .visualizers import *
#from .control import *
#from .reflexes import *
#from .envs import *
#from .utils import *
#from .analysis import DataStoring

# root __init__.py
from . import actors, control, envs, behaviors, training, utils, vision, visualizers
from .analysis import DataStoring

__all__ = [
    "actors",
    "vision",
    "control",
    "visualizers",
    "reflexes",
    "envs",
    "training",
    "utils",
    "DataStoring",
]