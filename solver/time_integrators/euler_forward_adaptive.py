import numpy as np

from solver.time_integrators.base import TimeIntegrator


class EulerForwardAdaptiveIntegrator(TimeIntegrator):
    """
    Adaptive explicit Euler time integration using step doubling
    and Richardson extrapolation.

    This method compares:
        - one full step of size h
        - two half steps of size h/2

    to estimate local error and adapt the timestep.

    Parameters
    ----------
    problem : ODEProblem
        Problem instance defining the ODE system.

    tol : float
        Local error tolerance.

    h0 : float
        Initial timestep.

    safety : float, optional (default=0.9)
        Safety factor for timestep update.

    Notes
    -----
    Uses infinity norm for error estimation:

        err = max(|x_half2 - x_full|)

    Richardson extrapolation (order = 1):

        x_rich = 2*x_half2 - x_full
    """

    integrator_type = "euler_forward_adaptive"

    def __init__(self, problem, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.tol = tol
        self.h = h0
        self.safety = safety

    def _single_step(self, x, t, h):
        f = self.problem.f

        # One full step
        x_full = x + h * f(x, t)

        # Two half steps
        x_mid = x + 0.5 * h * f(x, t)
        x_half2 = x_mid + 0.5 * h * f(x_mid, t + 0.5 * h)

        # Error estimate (infinity norm)
        err_vec = x_half2 - x_full
        err = np.max(np.abs(err_vec))

        # Richardson extrapolation (order = 1)
        x_rich = 2.0 * x_half2 - x_full

        return err, x_rich

    def solve(self):
        f = self.problem.f

        x = self.problem.x0.copy()
        t = self.problem.t0
        tf = self.problem.tf

        h = self.h
        tol = self.tol
        safety = self.safety

        t_hist = [t]
        x_hist = [x.copy()]

        while t < tf:

            # Prevent overshooting final time
            h = min(h, tf - t)

            err, x_new = self._single_step(x, t, h)

            if err < tol:
                # Accept step
                t = t + h
                x = x_new.copy()

                t_hist.append(t)
                x_hist.append(x.copy())

                # Robust step update
                if err < 1e-14:
                    h = 2.0 * h
                else:
                    h = safety * h * (tol / err)

            else:
                # Reject step → shrink
                h = 0.5 * h

        return np.array(t_hist), np.array(x_hist)