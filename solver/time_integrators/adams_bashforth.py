import numpy as np

from solver.time_integrators.base import TimeIntegrator


class AdamsBashforthIntegrator(TimeIntegrator):
    """
    Second-order Adams-Bashforth (AB2) explicit time integration method.

    Solves an initial value problem

        dx/dt = f(x, t)

    using the two-step explicit update

        x_{n+1} = x_n + dt * (3/2 f(x_n, t_n) - 1/2 f(x_{n-1}, t_{n-1}))

    where

        dt = (t_f - t_0) / N

    Because this is a multistep method, it requires a starting value
    for x_1. This implementation uses a single forward Euler step:

        x_1 = x_0 + dt * f(x_0, t_0)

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
    Adams-Bashforth 2 (AB2) is a second-order explicit multistep method.

    - Global truncation error: O(dt^2)
    - Requires one startup step (Euler Forward)
    - Does not require nonlinear solves (explicit method)

    Compared to one-step methods (e.g., Runge-Kutta), AB2 reuses
    previously computed derivatives, reducing computational cost.

    However, it is less stable than implicit methods and is not suitable
    for stiff systems.
    """

    integrator_type = "adams_bashforth_2"

    def __init__(self, problem, N):

        self.problem = problem
        self.N = int(N)

    def solve(self):
        """
        Integrate the ODE system using the AB2 method.

        Returns
        -------
        t : ndarray
            Time vector of length N+1.

        x : ndarray
            Solution array of shape (N+1, m), where m is the
            dimension of the state vector.

        Notes
        -----
        - The first row corresponds to the initial condition.
        - The first step (n = 0 -> 1) is computed using Euler Forward.
        - Subsequent steps use the AB2 update formula.
        """

        f = self.problem.f
        x0 = np.asarray(self.problem.x0, dtype=float)

        t0 = self.problem.t0
        tf = self.problem.tf

        dt = (tf - t0) / self.N

        # time + state storage
        t = np.zeros(self.N + 1)
        x = np.zeros((self.N + 1, len(x0)))

        t[0] = t0
        x[0] = x0

        # First step: Euler Forward
        if self.N > 0:
            t[1] = t[0] + dt
            x[1] = x[0] + dt * np.asarray(f(x[0], t[0]), dtype=float)

        # AB2 steps
        for n in range(1, self.N):

            t[n + 1] = t[n] + dt

            f_n = np.asarray(f(x[n], t[n]), dtype=float)
            f_nm1 = np.asarray(f(x[n - 1], t[n - 1]), dtype=float)

            x[n + 1] = x[n] + dt * (1.5 * f_n - 0.5 * f_nm1)

        return t, x