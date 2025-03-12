__all__ = ["ToysPath"]

import numpy as np
from typing import Dict, Tuple, List
from random import uniform
from dataclasses import dataclass

@dataclass
class MidPointR:
    @dataclass
    class _Offset:
        min: Tuple[float, float, float]
        max: Tuple[float, float, float]

    time: Tuple[float, float]
    wait: Tuple[float, float]
    offset: _Offset
    check_collision: bool

@dataclass
class OscillationR:
    @dataclass
    class _Rotation:
        amplitude: Tuple[float, float]
        frequency: Tuple[float, float]
        time: Tuple[float, float]

    @dataclass
    class _Linear:
        amplitude: Tuple[float, float]
        frequency: Tuple[float, float]
        time: Tuple[float, float]
        xz_vel_noise: Tuple[float, float]

    rotation: _Rotation
    linear: _Linear
    check_collision: bool

@dataclass
class MidPoint:
    time: float
    wait: float
    offset: Tuple[float, float, float]
    check_collision: bool

@dataclass
class Oscillation:
    @dataclass
    class _Rotation:
        amplitude: float
        frequency: float
        time: float
    @dataclass
    class _Linear:
        amplitude: float
        frequency: float
        time: float
        xz_vel_noise: Tuple[float, float]

    rotation: _Rotation
    linear: _Linear
    check_collision: bool

class ToysPath:
    def __init__(self, points: Dict[str, MidPointR | OscillationR], time_between_motions: float, offset_body: str, name: str = ""):
        self._points = self._sample_points_from_ranges(points)

        self.name = name
        self._time_between_motions = time_between_motions
        self._offset_body = offset_body

    def _sample_points_from_ranges(self, points: Dict[str, MidPointR | OscillationR]) -> List[MidPoint | Oscillation]:
        sampled_points = []
        for k, point in points.items():
            if isinstance(point, MidPointR):
                sampled_points.append(
                    MidPoint(
                        time = uniform(*point.time),
                        wait = uniform(*point.wait),
                        offset = np.random.uniform(point.offset.min, point.offset.max),
                        check_collision = point.check_collision
                    )
                )
            elif isinstance(point, OscillationR):
                sampled_points.append(
                    Oscillation(
                        rotation = Oscillation._Rotation(
                            amplitude = uniform(*point.rotation.amplitude),
                            frequency = uniform(*point.rotation.frequency),
                            time = uniform(*point.rotation.time)
                        ),
                        linear = Oscillation._Linear(
                            amplitude = uniform(*point.linear.amplitude),
                            frequency = uniform(*point.linear.frequency),
                            time = uniform(*point.linear.time),
                            xz_vel_noise = point.linear.xz_vel_noise
                        ),
                        check_collision = point.check_collision
                    )
                )
        return sampled_points
    
    @property
    def points(self) -> List[MidPoint | Oscillation]:
        return self._points
    @points.setter
    def points(self, value):
        raise AttributeError("Cannot set points directly.")
    
    @property
    def time_between_motions(self) -> float:
        return self._time_between_motions

    @time_between_motions.setter
    def time_between_motions(self, value: float):
        raise AttributeError("Cannot set time_between_motions directly.")

    @property
    def num_toys(self) -> int:
        return self._num_toys

    @num_toys.setter
    def num_toys(self, value: int):
        raise AttributeError("Cannot set num_toys directly.")

    @property
    def offset_body(self) -> str:
        return self._offset_body

    @offset_body.setter
    def offset_body(self, value: str):
        raise AttributeError("Cannot set offset_body directly.")

"""
def get_path(path_name: str) -> ToysPath:
    path = {}
    if path_name in ["torso", "sitting"]:
        path = TORSO_PATH
    elif path_name in ["eye", "supine"]:
        path = EYE_PATH
    elif path_name in ["test",]:
        path = TEST_PATH
    elif path_name in ["example",]:
        path = EXAMPLE_PATH
    else:
        raise ValueError(f"Unknown path name: {path_name}")
    
    return ToysPath(**path)


TORSO_PATH = dict(
    points=[
        MidPointR(time=(3,7), wait=(0,3), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
        MidPointR(time=(3,7), wait=(0,3), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(3,7), wait=(0,3), offset=MidPointR._Offset(min=(0.2,-0.1,0.0), max=(0.3,0.1,0.2)), check_collision=True),
        OscillationR(
            rotation=OscillationR._Rotation(amplitude=(0, np.pi/3), frequency=(1, 6), time=(6, 10)),
            linear=OscillationR._Linear(amplitude=(0.05, 0.15), frequency=(1, 3), time=(6, 10), xz_vel_noise=(0, 0.2)),
            check_collision=True
        ),
        MidPointR(time=(3,7), wait=(0,3), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(3,7), wait=(0,3), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
    ],
    offset_body="upper_body",
    time_between_motions=3
)

EYE_PATH = dict(
    points=[
        MidPointR(time=(1,5), wait=(0, 3), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
        MidPointR(time=(3,10), wait=(0,3), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(3,10), wait=(0,3), offset=MidPointR._Offset(min=(0.2,-0.1,0), max=(0.3,0.1,0)), check_collision=True),
        OscillationR(
            rotation=OscillationR._Rotation(amplitude=(0, np.pi/3), frequency=(1, 6), time=(3, 7)),
            linear=OscillationR._Linear(amplitude=(0.05, 0.15), frequency=(1, 3), time=(3, 7), xz_vel_noise=(0, 0.2)),
            check_collision=True
        ),
        MidPointR(time=(3,10), wait=(0,3), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(3,10), wait=(0,3), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
    ],
    offset_body="left_eye",
    time_between_motions=3
)

TEST_PATH = dict(
    points=[
        MidPointR(time=(1,1), wait=(0,0), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
        MidPointR(time=(2,2), wait=(0,0), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(2,2), wait=(0,0), offset=MidPointR._Offset(min=(0.2,-0.1,0), max=(0.3,0.1,0)), check_collision=True),
        MidPointR(time=(2,2), wait=(0,0), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(2,2), wait=(0,0), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
    ],
    offset_body="left_eye",
    time_between_motions=3
)


EXAMPLE_PATH = dict(
    points=[
        MidPointR(time=(1,1), wait=(0,0), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
        MidPointR(time=(2,5), wait=(0,0), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(2,5), wait=(0,0), offset=MidPointR._Offset(min=(0.2,-0.1,0), max=(0.3,0.1,0)), check_collision=True),
        OscillationR(
            rotation=OscillationR._Rotation(amplitude=(0, np.pi/3), frequency=(1, 4), time=(3, 7)),
            linear=OscillationR._Linear(amplitude=(0.05, 0.15), frequency=(1, 3), time=(3, 7), xz_vel_noise=(0, 0.2)),
            check_collision=True
        ),
        MidPointR(time=(2,5), wait=(0,0), offset=MidPointR._Offset(min=(0.3,0.1,0.0), max=(0.5,0.3,0.2)), check_collision=False),
        MidPointR(time=(2,5), wait=(0,0), offset=MidPointR._Offset(min=(-0.1,-0.1,0.1), max=(0.1,0.1,0.3)), check_collision=False),
    ],
    offset_body="left_eye",
    time_between_motions=3
)
"""
