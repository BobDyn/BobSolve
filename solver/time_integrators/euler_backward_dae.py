import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class EulerBackwardDAEIntegrator(TimeIntegrator):
    """
    Backward Euler for index-1 DAEs:

        y_{n+1} = y_n + h f(y_{n+1}, z_{n+1}, t_{n+1})
        0       = g(y_{n+1}, z_{n+1}, t_{n+1})
    """

    integrator_type = "euler_backward_dae"

    def __init__(self, problem, h):
        self.problem = problem
        self.h = h

    def step(self, y_n, z_n, t_n):
        f = self.problem.f
        g = self.problem.g

        ny = self.problem.ny
        h = self.h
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
        
        x_next, *_ = solver.solve()
        x_next = np.asarray(x_next, dtype=float).flatten()

        y_next = x_next[:ny]
        z_next = x_next[ny:]

        return y_next, z_next
    
    def solve(self):
        dae = self.problem
        h = self.h

        t = dae.t0
        y = dae.y0.copy()
        z = dae.z0.copy()

        ts = [t]
        xs = [np.concatenate([y, z])]

        n_steps = 0

        while t < dae.tf - 1e-12:

            if t + h > dae.tf:
                h = dae.tf - t

            y, z = self.step(y, z, t)

            t += h
            n_steps += 1

            ts.append(t)
            xs.append(np.concatenate([y, z]))

        self.n_steps = n_steps

        return np.array(ts), np.array(xs)