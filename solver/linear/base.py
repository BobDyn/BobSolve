from abc import ABC, abstractmethod


class LinearSolver(ABC):
    """
    Base class for linear system solvers.

    Solves systems of the form

        A x = b
    """

    @abstractmethod
    def solve(self, A, b):
        """
        Solve the linear system A x = b.

        Parameters
        ----------
        A : np.ndarray
            Square system matrix.

        b : np.ndarray
            Right-hand side vector.

        Returns
        -------
        np.ndarray
            Solution vector x.
        """
        ...