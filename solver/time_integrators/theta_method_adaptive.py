import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class ThetaMethodAdaptiveIntegrator(TimeIntegrator):

    integrator_type = "theta_method_adaptive"

    def __init__(self, problem, theta, p, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.theta = theta
        self.p = p
        self.tol = tol
        self.h = h0
        self.safety = safety

    def _theta_step(self, x_n, t_n, h):

        f = self.problem.f
        t_np1 = t_n + h
        nl_eqn = lambda var: -var + x_n + h * self.theta * f(var, t_np1) + h * (1 - self.theta) * f(x_n, t_n)

        nlp = NonlinearProblem(F=nl_eqn, x0=x_n, jac=finite_difference_jacobian(nl_eqn))
        nlp_solver = NewtonRaphsonSolver(problem=nlp, tol=1e-8, max_iter=50)

        nlp_soln = nlp_solver.solve()

        return nlp_soln[0]

    def _single_step(self, x, t, h):

        # Full step
        x_full = self._theta_step(x, t, h)

        # Two half steps
        x_mid = self._theta_step(x, t, 0.5 * h)
        x_half2 = self._theta_step(x_mid, t + 0.5 * h, 0.5 * h)

        # Error estimate
        err_vec = x_half2 - x_full
        err = np.max(np.abs(err_vec))

        # Richardson extrapolation
        x_rich = (2**self.p * x_half2 - x_full) / (2**self.p - 1)
        
        return err, x_rich

    def solve(self):

        x = self.problem.x0.copy()
        t = self.problem.t0
        tf = self.problem.tf

        h = self.h
        tol = self.tol
        safety = self.safety

        t_hist = [t]
        x_hist = [x.copy()]

        while t < tf:

            h = min(h, tf - t)

            err, x_new = self._single_step(x, t, h)

            if err < tol:
                # Accept step
                t += h
                x = x_new.copy()

                t_hist.append(t)
                x_hist.append(x.copy())

                # Update timestep
                h = safety * h * (tol / max(err, 1e-14))**(1 / (self.p + 1))

            else:
                # Reject step
                h *= 0.5

        return np.array(t_hist), np.array(x_hist)