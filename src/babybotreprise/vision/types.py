from typing import TypedDict, List, Tuple

class GaussParams(TypedDict):
    kernel_size:   int
    sigma: float | List[float]

class DoGParams(TypedDict): # Difference of Gaussians
    kernel_size:   int
    inner_sigma: float | List[float]
    outer_sigma: float | List[float]
    
class GaborParams(TypedDict):
    kernel_size:      int # all kernels need to have the same size to benefit from parallelism
    sigma:  float   | List[float]
    theta:  float   | List[float]
    lambd:  float   | List[float]
    gamma:  float   | List[float]
    psi:    float   | List[float]
