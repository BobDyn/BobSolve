import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver


class EulerBackwardAdaptiveIntegrator(TimeIntegrator):
    """
    Adaptive backward Euler (implicit Euler) integrator using
    step doubling and Richardson extrapolation.

    Solves:

        dx/dt = f(x, t)

    using:

        x_{n+1} = x_n + h f(x_{n+1}, t_{n+1})

    with Newton-Raphson at each step.

    Adaptive strategy:
    ------------------
    - One full step (h)
    - Two half steps (h/2, h/2)
    - Error estimate via infinity norm
    - Richardson extrapolation (order = 1)
    - Accept/reject + update step size

    Parameters
    ----------
    problem : ODEProblem
        ODE system definition.

    tol : float
        Local error tolerance.

    h0 : float
        Initial step size.

    newton_tol : float
        Newton solver tolerance.

    max_iter : int
        Maximum Newton iterations.

    safety : float
        Safety factor (typically 0.9).
    """

    integrator_type = "euler_backward_adaptive"

    def __init__(
        self,
        problem,
        tol=1e-6,
        h0=1e-2,
        newton_tol=1e-8,
        max_iter=50,
        safety=0.9,
    ):
        self.problem = problem
        self.tol = tol
        self.h = h0

        self.newton_tol = newton_tol
        self.max_iter = max_iter

        self.safety = safety

    # Implicit Newton solve for one step
    def _implicit_step(self, x, t, h):
        f = self.problem.f

        def residual(x_next):
            return x_next - x - h * np.asarray(f(x_next, t + h), dtype=float)

        def jacobian(x_next):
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
            x0=x,
            jac=jacobian,
        )

        solver = NewtonRaphsonSolver(
            problem=nonlinear_problem,
            tol=self.newton_tol,
            max_iter=self.max_iter,
        )

        x_next, converged, *_ = solver.solve()

        if not converged:
            raise RuntimeError("Newton failed to converge")

        return x_next

    # Step-doubling error estimate
    def _single_step(self, x, t, h):
        # One full step
        x_full = self._implicit_step(x, t, h)

        # Two half steps
        x_mid = self._implicit_step(x, t, h / 2.0)
        x_half2 = self._implicit_step(x_mid, t + h / 2.0, h / 2.0)

        # Error estimate (∞-norm)
        err_vec = x_half2 - x_full
        err = np.max(np.abs(err_vec))

        # Richardson extrapolation (order = 1)
        x_rich = 2.0 * x_half2 - x_full

        return err, x_rich

    # Main adaptive loop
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

            # Enforce final time (production-style)
            h = min(h, tf - t)

            # Try step (handle Newton failure)
            try:
                err, x_new = self._single_step(x, t, h)
            except RuntimeError:
                h *= 0.5
                continue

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
                # Reject step
                h *= 0.5

        return np.array(t_hist), np.array(x_hist)