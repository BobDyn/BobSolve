import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class RadauIIAAdaptiveIntegrator(TimeIntegrator):
    """
    Adaptive 2-stage Radau IIA (order 3) for index-1 DAEs:

        dy/dt = f(y, z, t)
        0     = g(y, z, t)

    Uses step-doubling + Richardson extrapolation.
    """

    integrator_type = "radau_iia_adaptive"

    def __init__(self, problem, p=3, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.p = p
        self.tol = tol
        self.h = h0
        self.safety = safety

    # Single Radau step (implicit, 2-stage system)
    def _radau_step(self, y_n, z_n, t_n, h):

        f = self.problem.f
        g = self.problem.g
        ny = self.problem.ny

        # Radau IIA coefficients (order 3)
        c1 = 1/3
        c2 = 1

        A11 = 5/12
        A12 = -1/12
        A21 = 3/4
        A22 = 1/4

        def F(X):
            """
            Unknown vector:
                [y1, z1, y2, z2]
            """
            y1 = X[0:ny]
            z1 = X[ny:2*ny]
            y2 = X[2*ny:3*ny]
            z2 = X[3*ny:4*ny]

            t1 = t_n + c1*h
            t2 = t_n + c2*h

            f1 = f(y1, z1, t1)
            f2 = f(y2, z2, t2)

            # Stage equations
            r1 = y1 - y_n - h*(A11*f1 + A12*f2)
            r2 = y2 - y_n - h*(A21*f1 + A22*f2)

            # Algebraic constraints
            r3 = g(y1, z1, t1)
            r4 = g(y2, z2, t2)

            return np.concatenate([r1, r2, r3, r4])

        # Initial guess (important for convergence)
        x0 = np.concatenate([y_n, z_n, y_n, z_n])

        nlp = NonlinearProblem(F, x0, jac=finite_difference_jacobian(F))
        solver = NewtonRaphsonSolver(nlp)

        X_sol, *_ = solver.solve()

        # Extract stage 2 solution (Radau endpoint)
        y2 = X_sol[2*ny:3*ny]
        z2 = X_sol[3*ny:4*ny]

        return y2, z2

    # Adaptive step (same structure as your theta method)
    def _single_step(self, y, z, t, h):

        # Full step
        y_full, z_full = self._radau_step(y, z, t, h)

        # Two half steps
        y_mid, z_mid = self._radau_step(y, z, t, 0.5*h)
        y_half, z_half = self._radau_step(y_mid, z_mid, t + 0.5*h, 0.5*h)

        x_full = np.concatenate([y_full, z_full])
        x_half = np.concatenate([y_half, z_half])

        # Error estimate
        err_vec = x_half - x_full
        err = np.max(np.abs(err_vec))

        # Richardson extrapolation
        x_rich = (2**self.p * x_half - x_full) / (2**self.p - 1)

        ny = self.problem.ny
        y_new = x_rich[:ny]
        z_new = x_rich[ny:]

        return err, y_new, z_new

    # Main solve loop (identical pattern)
    def solve(self):

        dae = self.problem

        y = dae.y0.copy()
        z = dae.z0.copy()
        t = dae.t0
        tf = dae.tf

        h = self.h
        tol = self.tol
        safety = self.safety

        ts = [t]
        xs = [np.concatenate([y, z])]

        n_steps = 0

        while t < tf:

            h = min(h, tf - t)

            err, y_new, z_new = self._single_step(y, z, t, h)

            if err < tol:
                # Accept step
                t += h
                y, z = y_new, z_new

                ts.append(t)
                xs.append(np.concatenate([y, z]))

                # Adaptive update
                h = safety * h * (tol / max(err, 1e-14))**(1/(self.p + 1))

                n_steps += 1

            else:
                # Reject step
                h *= 0.5

        self.n_steps = n_steps

        return np.array(ts), np.array(xs)