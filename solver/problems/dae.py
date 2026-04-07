from solver.problems.base import Problem


class DAEProblem(Problem):
    """
    Index-1 DAE initial value problem

        dy/dt = f(y, z, t)
        0     = g(y, z, t)

    with

        y(t0) = y0
        z(t0) = z0

    This class represents the continuous DAE system.
    Time integrators construct nonlinear problems from it.
    """

    problem_type = "dae"

    def __init__(self, f, g, y0, z0, t0, tf):

        self.f = f
        self.g = g

        self.y0 = self._normalize_vector(y0)
        self.z0 = self._normalize_vector(z0)

        self.t0 = float(t0)
        self.tf = float(tf)

        self.ny = self.y0.size
        self.nz = self.z0.size

    def residual(self, x):
        """
        Not used for DAE problems.

        Exists only for compatibility with the Problem interface.
        """
        raise NotImplementedError(
            "DAE problems are solved using time integrators."
        )