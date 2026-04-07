import numpy as np

from typing import Callable, Optional

from solver.problems.base import Problem


class NonlinearProblem(Problem):
    """
    Nonlinear problem of the form

        F(x) = 0

    where F : R^n -> R^n

    This class defines a system of nonlinear equations together with
    an initial guess for the solution. It provides the residual operator
    and optionally the Jacobian required by Newton-type solvers.

    Parameters
    ----------
    F : Callable[[np.ndarray], np.ndarray]
        Residual function. Must map a vector x of shape (n,) to
        a vector of the same shape.

    x0 : array_like
        Initial guess for the solution, normalized (formatted) upon initialization.

    jac : Callable[[np.ndarray], np.ndarray], optional
        Function returning the Jacobian matrix dF/dx of shape
        (n, n) evaluated at x. If not provided, solvers may
        approximate the Jacobian using finite differences or
        automatic differentiation.

    Attributes
    ----------
    x0 : np.ndarray
        Normalized (formatted) initial guess.

    n : int
        Dimension of the problem.

    problem_type : str
        Identifier for the problem type ("nonlinear").
    """

    problem_type = "nonlinear"

    def __init__(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None
    ) -> None:

        self.F = F
        self.jac = jac

        self.x0 = self._normalize_vector(x0)
        self.n = self.x0.size

        # Consistency check
        test = self.residual(self.x0)

        if test.shape != (self.n,):
            raise ValueError("F(x) must return vector of shape (n,)")

    def residual(self, x: np.ndarray) -> np.ndarray:
        """
        Compute the residual vector F(x).

        Parameters
        ----------
        x : np.ndarray
            State vector of shape (n,).

        Returns
        -------
        np.ndarray
            Residual vector of shape (n,).
        """

        x = self._normalize_vector(x)

        r = np.atleast_1d(np.asarray(self.F(x), dtype=float))

        if r.shape != (self.n,):
            raise ValueError("Residual must return vector of shape (n,)")

        return r

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """
        Compute the Jacobian matrix dF/dx.

        Parameters
        ----------
        x : np.ndarray
            State vector of shape (n,).

        Returns
        -------
        np.ndarray
            Jacobian matrix of shape (n, n).
        """

        if self.jac is None:
            raise NotImplementedError(
                "Jacobian not provided. Please pass autodiff implementation from ../residuals/autodiff.py"  # Implement intelligent autodiff at some point
            )

        x = self._normalize_vector(x)

        J = np.asarray(self.jac(x), dtype=float)

        if J.shape != (self.n, self.n):
            raise ValueError("Jacobian must have shape (n, n)")

        return J