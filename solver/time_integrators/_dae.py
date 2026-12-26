"""Time grids and error control shared by index-1 DAE methods."""

from abc import abstractmethod
from math import isclose, isfinite

import numpy as np

from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.problems.nonlinear import NonlinearProblem
from solver.residuals import finite_difference_jacobian
from solver.time_integrators.base import TimeIntegrator


def solve_stage(residual, guess):
    """Return the stage values only when Newton converges."""
    problem = NonlinearProblem(residual, guess, jac=finite_difference_jacobian(residual))
    x, converged, iterations, norm = NewtonRaphsonSolver(problem).solve()
    if not converged or not np.isfinite(norm):
        raise RuntimeError(f"DAE stage failed after {iterations} Newton iterations (residual {norm})")
    return x


class DAEIntegrator(TimeIntegrator):
    """Advance accepted stages while keeping timestamps and intervals consistent."""

    def __init__(self, problem, h):
        if not isfinite(h) or h <= 0:
            raise ValueError("The time step must be finite and positive")
        self.problem = problem
        self.h = h

    @staticmethod
    @abstractmethod
    def advance(problem, y, z, t, h):
        """Solve one interval with the selected numerical method."""

    def step(self, y_n, z_n, t_n):
        return self.advance(self.problem, y_n, z_n, t_n, self.h)

    @abstractmethod
    def _trial(self, y, z, t, h):
        """Return the accepted state or None, and the next step size."""

    def solve(self):
        dae = self.problem
        y, z = dae.y0.copy(), dae.z0.copy()
        t, h = dae.t0, self.h
        times = [t]
        states = [np.concatenate([y, z])]
        while t < dae.tf:
            # Use the same interval for the equations and the recorded timestamp.
            remaining = dae.tf - t
            final = h >= remaining or isclose(h, remaining, rel_tol=1e-13)
            if final:
                h = remaining
            if not isfinite(h) or t + h <= t:
                raise RuntimeError("Time step cannot advance the solution")
            accepted, next_h = self._trial(y, z, t, h)
            if accepted is not None:
                y, z = accepted
                t = dae.tf if final else t + h
                times.append(t)
                states.append(np.concatenate([y, z]))
            h = next_h
        self.n_steps = len(times) - 1
        return np.array(times), np.array(states)


class FixedDAE(DAEIntegrator):
    """Accept each converged stage on the prescribed grid."""

    def _trial(self, y, z, t, h):
        return self.advance(self.problem, y, z, t, h), self.h


class AdaptiveDAE(DAEIntegrator):
    """Estimate local error by step doubling and apply Richardson extrapolation."""

    def __init__(self, problem, p, tol, h0, safety):
        super().__init__(problem, h0)
        if not all(isfinite(v) and v > 0 for v in (p, tol, safety)):
            raise ValueError("Order, tolerance and safety must be finite and positive")
        self.p, self.tol, self.safety = p, tol, safety

    def _single_step(self, y, z, t, h):
        full = self.advance(self.problem, y, z, t, h)
        mid = self.advance(self.problem, y, z, t, h / 2)
        half = self.advance(self.problem, *mid, t + h / 2, h / 2)
        coarse, fine = np.concatenate(full), np.concatenate(half)
        err = np.max(np.abs(fine - coarse))
        scale = 2 ** self.p
        improved = (scale * fine - coarse) / (scale - 1)
        return err, improved[:self.problem.ny], improved[self.problem.ny:]

    def _trial(self, y, z, t, h):
        err, y_new, z_new = self._single_step(y, z, t, h)
        if err >= self.tol:
            return None, h / 2
        factor = self.safety * (self.tol / max(err, 1e-14)) ** (1 / (self.p + 1))
        return (y_new, z_new), h * factor
