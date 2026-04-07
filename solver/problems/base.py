import numpy as np

from abc import ABC, abstractmethod


class Problem(ABC):
    """
    Base class for all mathematical problems.

    Subclasses must implement:
        residual(x)

    Optional:
        jacobian(x)
    """

    problem_type = "generic"

    @abstractmethod
    def residual(self, x: np.ndarray) -> np.ndarray:
        """
        Compute the residual F(x).
        """
        ...

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """
        Compute the Jacobian dF/dx.

        Optional for subclasses.
        """
        raise NotImplementedError(
            "Jacobian not implemented for this problem."
        )

    def _normalize_vector(self, x):
        """
        Utility method for converting inputs to a 1D float array.
        """

        return np.atleast_1d(np.asarray(x, dtype=float))