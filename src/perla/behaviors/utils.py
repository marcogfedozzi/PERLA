__all__ = ["get_line_distance"]

from numpy import cross
from numpy.typing import NDArray
from numpy.linalg import norm

def get_line_distance(x0: NDArray, x1_line: NDArray, x2_line: NDArray = None, t_line: NDArray = None) -> float:

	if t_line is None:
		assert x2_line is not None, "Either a second point or the line vector must be provided"

		t_line = x2_line - x1_line

	return norm(cross(t_line, x1_line - x0), axis=-1) / norm(t_line, axis=-1)
