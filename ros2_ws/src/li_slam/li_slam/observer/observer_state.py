from dataclasses import dataclass, field
import numpy as np

@dataclass
class ObserverState:

    R: np.ndarray = field(
        default_factory=lambda: np.eye(3, dtype=np.float64))

    v: np.ndarray = field(
        default_factory=lambda: np.zeros(3))

    x: np.ndarray = field(
        default_factory=lambda: np.zeros(3))

    landmarks: dict = field(default_factory=dict)

# Field dataclass creates a new instance of the class with 
# default values for the attributes.

# The default_factory argument is used to specify a function 
# that will be called to create a default value for the attribute 
# if no value is provided when creating an instance of the class.