from solver.problems.base import Problem


class ODEProblem(Problem):
    """
    Initial value ODE problem

        dx/dt = f(x,t)

    with

        x(t0) = x0

    Parameters
    ----------
    f : callable
        ODE RHS function f(x,t)

    x0 : array_like
        Initial state

    t0 : float
        Initial time

    tf : float
        Final time
    """

    problem_type = "ode"

    def __init__(self, f, x0, t0, tf):

        self.f = f
        self.x0 = self._normalize_vector(x0)

        self.t0 = float(t0)
        self.tf = float(tf)

    def residual(self, x):
        """
        Not used for explicit ODE solvers.

        Exists only for compatibility with the Problem interface.
        """
        raise NotImplementedError(
            "ODE problems are solved using time integrators."
        )