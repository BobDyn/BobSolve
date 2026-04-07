import numpy as np

from abc import ABC, abstractmethod

from typing import Tuple


class TimeIntegrator(ABC):
    """
    Base class for all time integration methods.

    Time integrators solve initial value problems of the form

        dx/dt = f(x, t)

    by advancing the state forward in time using a specific
    numerical integration algorithm.

    Subclasses implement a specific time stepping method such as
    Euler forward, multi-step methods, or Runge-Kutta methods.

    Attributes
    ----------
    integrator_type : str
        Identifier describing the integration method.
    """

    integrator_type = "generic"

    @abstractmethod
    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrate the associated problem forward in time.

        Returns
        -------
        t : np.ndarray
            Time vector containing the integration points.

        x : np.ndarray
            Solution trajectory where each row corresponds to the
            state vector at the associated time in t.

        Notes
        -----
        The exact numerical method used depends on the subclass
        implementation.
        """
        ...