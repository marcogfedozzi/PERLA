
from collections import deque
from babybotreprise.training.utils import order_td_modules
from tensordict.nn import TensorDictModule

heads = {
    'd': {
        'in_keys': [('2', 'green'), ('3', 'orange')],
        'out_keys': [('4', 'white')]
    },
    'b': {
        'in_keys':  [('1', 'blue'), ('5', 'red')],
        'out_keys': [('2', 'green')]
    },
    'c': {
        'in_keys':  [('2', 'green'),('6', 'pink')],
        'out_keys': [('3', 'orange')]
    },
    'a': {
        'in_keys':  [(0,'red')],
        'out_keys': [('1', 'blue'), ('5', 'red')]
    },
    'e': TensorDictModule(lambda x: x, in_keys=('2', 'green'), out_keys=[('6', 'pink'), ('7', 'violet')])
}


# Kahn algorithm
out = order_td_modules(heads)

print(out)