import numpy as np

from solver.time_integrators.base import TimeIntegrator


class EulerForwardIntegrator(TimeIntegrator):
    """
    Explicit Euler time integration method.

    Solves an initial value problem

        dx/dt = f(x, t)

    using the first-order explicit Euler update

        x_{n+1} = x_n + dt * f(x_n, t_n)

    where

        dt = (t_f - t_0) / N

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

    Attributes
    ----------
    problem : ODEProblem
        The ODE problem being solved.

    N : int
        Number of integration steps.

    Notes
    -----
    Euler forward is a first-order method with global truncation
    error of order

        O(dt)

    meaning the error decreases linearly as the timestep size
    decreases.
    """

    integrator_type = "euler_forward"

    def __init__(self, problem, N):

        self.problem = problem
        self.N = int(N)

    def solve(self):
        """
        Integrate the ODE system using Euler forward.

        Returns
        -------
        t : ndarray
            Time vector with length N+1.

        x : ndarray
            Solution array of shape (N+1, m) where m is the
            dimension of the state vector.

        Notes
        -----
        The first element of x corresponds to the initial
        condition provided in the problem definition.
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
            x[n + 1] = x[n] + dt * f(x[n], t[n])

        return t, x