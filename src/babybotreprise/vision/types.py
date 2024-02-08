from typing import TypedDict, List, Tuple

class GaussParams(TypedDict):
    ksize: int
    sigma: float
    
class GaborParams(TypedDict):
    ksize:  int     | List[ int ]
    sigma:  float   | List[float]
    theta:  float   | List[float]
    lambd:  float   | List[float]
    gamma:  float   | List[float]
    psi:    float   | List[float]