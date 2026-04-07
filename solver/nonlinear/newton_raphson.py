import numpy as np

from solver.nonlinear.base import NonlinearSolver
from solver.linear.dense_lu import DenseLUSolver


class NewtonRaphsonSolver(NonlinearSolver):
    """
    Newton-Raphson solver for nonlinear systems of equations.

    This solver computes the root of a nonlinear residual function

        F(x) = 0

    using the classical Newton iteration

        J(x_k) dx = -F(x_k)
        x_{k+1} = x_k + dx

    where
        F(x) : residual vector
        J(x) : Jacobian matrix
        dx   : Newton step

    The residual, Jacobian, and initial guess are provided by the
    NonlinearProblem object passed at construction.

    Parameters
    ----------
    problem : NonlinearProblem
        Problem definition providing:

            problem.F(x)   : residual function
            problem.jac(x) : Jacobian function
            problem.x0     : initial guess

    tol : float, optional
        Convergence tolerance. Default is 1e-8.

    max_iter : int, optional
        Maximum number of Newton iterations. Default is 50.

    linear_solver : LinearSolver, optional
        Linear solver used to solve the Newton step

            J(x_k) dx = -F(x_k)

        If not provided, DenseLUSolver is used (Gaussian elimination).

    Attributes
    ----------
    problem : NonlinearProblem
        The problem being solved.

    tol : float
        Convergence tolerance.

    max_iter : int
        Maximum allowed iterations.

    linear_solver : LinearSolver
        Linear solver used for Newton updates.
    """

    solver_type = "newton"

    def __init__(self, problem, tol=1e-8, max_iter=50, linear_solver=None):

        self.problem = problem
        self.tol = tol
        self.max_iter = max_iter
        self.linear_solver = linear_solver or DenseLUSolver()

    def solve(self):
        """
        Solve the nonlinear system using Newton-Raphson iteration.

        Returns
        -------
        x : np.ndarray
            Estimated solution vector.

        converged : bool
            True if convergence criteria were satisfied.

        iterations : int
            Number of Newton iterations performed.

        residual_norm : float
            Euclidean norm of the final residual vector.

        Notes
        -----
        Convergence is declared when either

            ||F(x)|| < tol

        or

            ||dx|| < tol

        where ||x|| denotes the Euclidean norm.
        """

        x = np.asarray(self.problem.x0, dtype=float)

        if x.ndim != 1:
            raise ValueError("Initial guess must be a one-dimensional vector.")

        # Shortening function call here significantly improves readability
        norm = np.linalg.norm

        for iteration in range(1, self.max_iter + 1):

            # Residual evaluation
            f = np.asarray(self.problem.F(x), dtype=float)
            residual_norm = norm(f)

            if residual_norm < self.tol:
                return x, True, iteration - 1, residual_norm

            # Jacobian evaluation
            J = np.asarray(self.problem.jac(x), dtype=float)

            # Newton step
            dx = self.linear_solver.solve(J, -f)

            # Update iterate
            x = x + dx

            # Step convergence check
            if norm(dx) < self.tol:
                f = np.asarray(self.problem.F(x), dtype=float)
                return x, True, iteration, norm(f)

        # Maximum iterations reached
        f = np.asarray(self.problem.F(x), dtype=float)

        return x, False, self.max_iter, norm(f)