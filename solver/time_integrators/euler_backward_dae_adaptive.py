import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class EulerBackwardDAEAdaptiveIntegrator(TimeIntegrator):

    integrator_type = "euler_backward_dae_adaptive"

    def __init__(self, problem, p=1, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.p = p
        self.tol = tol
        self.h = h0
        self.safety = safety

    def _implicit_step(self, y_n, z_n, t_n, h):

        f = self.problem.f
        g = self.problem.g
        ny = self.problem.ny
        t_np1 = t_n + h

        def F(x):
            y = x[:ny]
            z = x[ny:]

            r1 = y - y_n - h * f(y, z, t_np1)
            r2 = g(y, z, t_np1)

            return np.concatenate([r1, r2])

        x0 = np.concatenate([y_n, z_n])

        nlp = NonlinearProblem(F, x0, jac=finite_difference_jacobian(F))
        solver = NewtonRaphsonSolver(nlp)

        x_sol, *_ = solver.solve()

        y_next = x_sol[:ny]
        z_next = x_sol[ny:]

        return y_next, z_next

    def _single_step(self, y, z, t, h):

        # Full step
        y_full, z_full = self._implicit_step(y, z, t, h)

        # Two half steps
        y_mid, z_mid = self._implicit_step(y, z, t, 0.5 * h)
        y_half, z_half = self._implicit_step(y_mid, z_mid, t + 0.5*h, 0.5 * h)

        x_full = np.concatenate([y_full, z_full])
        x_half = np.concatenate([y_half, z_half])

        # Error
        err_vec = x_half - x_full
        err = np.max(np.abs(err_vec))

        # Richardson
        x_rich = (2**self.p * x_half - x_full) / (2**self.p - 1)

        ny = self.problem.ny
        y_new = x_rich[:ny]
        z_new = x_rich[ny:]

        return err, y_new, z_new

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
                # accept
                t += h
                y, z = y_new, z_new

                ts.append(t)
                xs.append(np.concatenate([y, z]))

                h = safety * h * (tol / max(err, 1e-14))**(1/(self.p + 1))

                n_steps += 1

            else:
                # reject
                h *= 0.5

        self.n_steps = n_steps

        return np.array(ts), np.array(xs)