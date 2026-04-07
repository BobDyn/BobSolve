import numpy as np

from solver.time_integrators.base import TimeIntegrator


class ThreePointForwardIntegrator(TimeIntegrator):
    """
    Three-point forward finite difference method for ODE integration.

    Solves an initial value problem

        dx/dt = f(x, t)

    using the multi-step update

        x_{n+2} = 4 x_{n+1} - 3 x_n + 2 dt f(x_{n+1}, t_{n+1})

    The first step is generated using a single Euler forward step
    to initialize the method.

    Parameters
    ----------
    problem : ODEProblem
        Problem instance defining the ODE system.

    N : int
        Number of time steps.

    Attributes
    ----------
    problem : ODEProblem
        The ODE problem being solved.

    N : int
        Number of integration steps.

    Notes
    -----
    This method is a second-order accurate explicit multi-step
    integrator with global truncation error

        O(dt^2)

    meaning the error decreases quadratically with timestep size.
    """

    integrator_type = "three_point_forward"

    def __init__(self, problem, N):

        self.problem = problem
        self.N = int(N)

    def solve(self):
        """
        Integrate the ODE system using the three-point forward method.

        Returns
        -------
        t : ndarray
            Time vector with length N+1.

        x : ndarray
            Solution array where each row contains the state vector
            at the corresponding time in t.

        Notes
        -----
        Because the method requires two initial points, the first
        step is computed using Euler forward before the three-point
        recurrence relation is applied.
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

        # First step using Euler (x[n - 1] must exist)
        t[1] = t0 + dt
        x[1] = x[0] + dt * np.asarray(f(x[0], t[0]), dtype=float)

        for n in range(1, self.N):
            t[n + 1] = t[n] + dt

            x[n + 1] = (
                x[n - 1]
                + 2 * dt * np.asarray(f(x[n], t[n]), dtype=float)
            )

        return t, x