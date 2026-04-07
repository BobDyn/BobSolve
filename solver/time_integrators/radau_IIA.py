import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class RadauIIAIntegrator(TimeIntegrator):
    """
    Third-order Radau IIA method for index-1 DAEs.
    """

    integrator_type = "radau_iia"

    def __init__(self, problem, h):
        self.problem = problem
        self.h = h

    def step(self, y_n, z_n, t_n):
        f = self.problem.f
        g = self.problem.g

        ny = self.problem.ny
        nz = self.problem.nz
        h = self.h

        def unpack(x):
            Yint = x[0:ny]
            Zint = x[ny:ny+nz]
            Y1   = x[ny+nz:2*ny+nz]
            Z1   = x[2*ny+nz:]
            return Yint, Zint, Y1, Z1

        def F(x):
            Yint, Zint, Y1, Z1 = unpack(x)

            f_int = f(Yint, Zint, t_n + h/3)
            f_1   = f(Y1,   Z1,   t_n + h)

            r1 = Yint - y_n - h * (5/12 * f_int - 1/12 * f_1)
            r2 = Y1   - y_n - h * (3/4  * f_int + 1/4  * f_1)

            r3 = g(Yint, Zint, t_n + h/3)
            r4 = g(Y1,   Z1,   t_n + h)

            return np.concatenate([r1, r3, r2, r4])

        # initial guess: copy previous state
        x0 = np.concatenate([y_n, z_n, y_n, z_n])

        nlp = NonlinearProblem(F, x0, jac=finite_difference_jacobian(F))

        solver = NewtonRaphsonSolver(nlp)
        
        x_next, *_ = solver.solve()
        x_next = np.asarray(x_next, dtype=float).flatten()

        _, _, y_next, z_next = unpack(x_next)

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