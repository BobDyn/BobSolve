import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver


class EulerBackwardIntegrator(TimeIntegrator):
    """
    Backward Euler (implicit Euler) time integration method.

    Solves an initial value problem

        dx/dt = f(x, t)

    using the first-order implicit update

        x_{n+1} = x_n + dt * f(x_{n+1}, t_{n+1})

    where

        dt = (t_f - t_0) / N

    Because the right-hand side depends on the unknown future
    state x_{n+1}, the update equation is implicit and requires
    solving a nonlinear system at each timestep.

    The nonlinear system solved at each step is

        R(x_{n+1}) = x_{n+1} - x_n - dt * f(x_{n+1}, t_{n+1})

    which is solved using a Newton–Raphson method.

    Parameters
    ----------
    problem : ODEProblem
        Problem instance defining the ODE system. Must provide

            f(x, t) : RHS function
            x0      : initial state
            t0      : initial time
            tf      : final time

    N : int
        Number of time steps used for the integration.

    tol : float, optional
        Convergence tolerance for the Newton solver.

    max_iter : int, optional
        Maximum number of Newton iterations allowed
        for each timestep.

    Attributes
    ----------
    problem : ODEProblem
        The ODE problem being solved.

    N : int
        Number of integration steps.

    tol : float
        Newton solver convergence tolerance.

    max_iter : int
        Maximum Newton iterations allowed per timestep.

    Notes
    -----
    Backward Euler is a first-order time integration method
    with global truncation error of order

        O(dt)

    meaning the error decreases linearly as the timestep size
    decreases.

    Because the method is implicit, a nonlinear solve is required
    at every timestep.
    """

    integrator_type = "euler_backward"

    def __init__(self, problem, N, tol=1e-8, max_iter=50):

        self.problem = problem
        self.N = int(N)

        self.tol = tol
        self.max_iter = max_iter

    def solve(self):
        """
        Integrate the ODE system using the backward Euler method.

        Returns
        -------
        t : ndarray
            Time vector of length N+1.

        x : ndarray
            Solution array of shape (N+1, m), where m is the
            dimension of the state vector.

        Notes
        -----
        The first row of x corresponds to the initial condition
        provided in the problem definition.

        At each timestep the nonlinear residual

            R(x_{n+1}) = x_{n+1} - x_n - dt * f(x_{n+1}, t_{n+1})

        is constructed and solved using a Newton–Raphson method.
        """

        f = self.problem.f
        x0 = self.problem.x0

        t0 = self.problem.t0
        tf = self.problem.tf

        dt = (tf - t0) / self.N

        t = np.zeros(self.N + 1)
        x = np.zeros((self.N + 1, len(x0)))

        t[0] = t0
        x[0] = x0

        for n in range(self.N):

            t[n + 1] = t[n] + dt
            x_n = x[n]

            def residual(x_next):
                """
                Residual function for the backward Euler step.

                Parameters
                ----------
                x_next : ndarray
                    Candidate solution for x_{n+1}.

                Returns
                -------
                ndarray
                    Residual vector

                        R(x_{n+1}) = x_{n+1} - x_n - dt * f(x_{n+1}, t_{n+1})
                """

                return x_next - x_n - dt * np.asarray(
                    f(x_next, t[n + 1]), dtype=float
                )

            def jacobian(x_next):
                """
                Finite-difference approximation of the Jacobian
                of the backward Euler residual.

                Parameters
                ----------
                x_next : ndarray
                    Current Newton iterate.

                Returns
                -------
                ndarray
                    Approximate Jacobian matrix dR/dx.
                """

                eps = 1e-8
                m = len(x_next)

                J = np.zeros((m, m))
                f0 = residual(x_next)

                for j in range(m):

                    dx = np.zeros(m)
                    dx[j] = eps

                    J[:, j] = (residual(x_next + dx) - f0) / eps

                return J

            nonlinear_problem = NonlinearProblem(
                F=residual,
                x0=x_n,
                jac=jacobian
            )

            solver = NewtonRaphsonSolver(
                problem=nonlinear_problem,
                tol=self.tol,
                max_iter=self.max_iter
            )

            x_next, converged, *_ = solver.solve()

            if not converged:
                raise RuntimeError(
                    "Newton solver failed to converge during backward Euler step."
                )

            x[n + 1] = x_next

        return t, x