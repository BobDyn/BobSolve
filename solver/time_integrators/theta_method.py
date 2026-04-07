import numpy as np

from solver.time_integrators.base import TimeIntegrator
from solver.problems.nonlinear import NonlinearProblem
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.residuals.autodiff import finite_difference_jacobian


class ThetaMethodIntegrator(TimeIntegrator):
    
    integrator_type = "theta_method"

    def __init__(self, problem, N, theta):
        self.problem = problem
        self.N = int(N)
        self.theta = theta

    def solve(self):

        f = self.problem.f
        x0 = self.problem.x0

        t0 = self.problem.t0
        tf = self.problem.tf

        dt = (tf - t0) / self.N

        t = np.zeros(self.N + 1)
        x = np.zeros((self.N + 1, len(x0)))

        t[0] = t0
        x[0] = x0

        for n in range(self.N):

            t[n + 1] = t[n] + dt

            nl_eqn = lambda var: -var + x[n] + dt * self.theta * f(var, t[n + 1]) + dt * (1 - self.theta) * f(x[n], t[n])

            nlp = NonlinearProblem(F=nl_eqn, x0=x[n], jac=finite_difference_jacobian(nl_eqn))
            nlp_solver = NewtonRaphsonSolver(problem=nlp, tol=1e-8, max_iter=50)

            nlp_soln = nlp_solver.solve()

            x[n + 1] = nlp_soln[0]

        return t, x