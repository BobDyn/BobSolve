import numpy as np

from solver.time_integrators.base import TimeIntegrator


class AdamsBashforthAdaptiveIntegrator(TimeIntegrator):
    """
    Adaptive second-order Adams-Bashforth (AB2) integrator.

    Uses:
    - Heun (RK2) for startup
    - Variable-step AB2 thereafter
    - Step doubling for error estimation
    - Richardson extrapolation (order = 2)

    Notes
    -----
    - Explicit multistep method
    - Not suitable for stiff problems (will reduce step size heavily)
    """

    integrator_type = "adams_bashforth_adaptive"

    def __init__(self, problem, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.tol = tol
        self.h = h0
        self.safety = safety

    # Heun step (startup)
    def _heun_step(self, x, t, h):
        f = self.problem.f

        f0 = np.asarray(f(x, t), dtype=float)
        x_pred = x + h * f0
        f1 = np.asarray(f(x_pred, t + h), dtype=float)

        return x + 0.5 * h * (f0 + f1)

    # Variable-step AB2
    def _ab2_step(self, t_nm1, x_nm1, t_n, x_n, h):
        f = self.problem.f

        h_prev = t_n - t_nm1
        r = h / h_prev

        f_nm1 = np.asarray(f(x_nm1, t_nm1), dtype=float)
        f_n = np.asarray(f(x_n, t_n), dtype=float)

        return x_n + h * ((1.0 + 0.5 * r) * f_n - 0.5 * r * f_nm1)

    # Step doubling
    def _single_step(self, t_nm1, x_nm1, t_n, x_n, h):

        # one full step
        x_full = self._ab2_step(t_nm1, x_nm1, t_n, x_n, h)

        # two half steps
        h2 = 0.5 * h

        x_mid = self._ab2_step(t_nm1, x_nm1, t_n, x_n, h2)
        t_mid = t_n + h2

        x_half2 = self._ab2_step(t_n, x_n, t_mid, x_mid, h2)

        err = np.max(np.abs(x_half2 - x_full))

        # Richardson (order = 2)
        x_rich = (4.0 * x_half2 - x_full) / 3.0

        return err, x_rich

    # Solve
    def solve(self):

        f = self.problem.f

        x = np.asarray(self.problem.x0, dtype=float)
        t = self.problem.t0
        tf = self.problem.tf

        h = self.h
        tol = self.tol
        safety = self.safety

        t_hist = [t]
        x_hist = [x.copy()]

        # STARTUP (Heun)
        while True:

            h_use = min(h, tf - t)

            x_full = self._heun_step(x, t, h_use)

            x_mid = self._heun_step(x, t, 0.5 * h_use)
            x_half2 = self._heun_step(x_mid, t + 0.5 * h_use, 0.5 * h_use)

            err = np.max(np.abs(x_half2 - x_full))
            x_new = (4.0 * x_half2 - x_full) / 3.0

            if err < tol:
                t = t + h_use
                x = x_new.copy()

                t_hist.append(t)
                x_hist.append(x.copy())

                if err < 1e-14:
                    h = 2.0 * h_use
                else:
                    h = safety * h_use * (tol / err) ** 0.5

                break
            else:
                h *= 0.5

        # MAIN AB2 LOOP
        while t < tf:

            h_use = min(h, tf - t)

            err, x_new = self._single_step(
                t_hist[-2], x_hist[-2],
                t_hist[-1], x_hist[-1],
                h_use
            )

            if err < tol:
                t = t + h_use
                x = x_new.copy()

                t_hist.append(t)
                x_hist.append(x.copy())

                if err < 1e-14:
                    h = 2.0 * h_use
                else:
                    h = safety * h_use * (tol / err) ** 0.5

            else:
                h *= 0.5

        return np.array(t_hist), np.array(x_hist)