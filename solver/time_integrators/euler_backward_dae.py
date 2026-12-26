import numpy as np

from solver.time_integrators._dae import FixedDAE, solve_stage


def backward_euler_step(dae, y_n, z_n, t_n, h):
    """Solve the differential and algebraic equations at the right endpoint."""
    t = t_n + h

    def residual(x):
        y, z = x[:dae.ny], x[dae.ny:]
        return np.concatenate([y - y_n - h * dae.f(y, z, t), dae.g(y, z, t)])

    x = solve_stage(residual, np.concatenate([y_n, z_n]))
    return x[:dae.ny], x[dae.ny:]


class EulerBackwardDAEIntegrator(FixedDAE):
    """Fixed-step backward Euler for index-1 DAEs."""

    integrator_type = "euler_backward_dae"
    advance = staticmethod(backward_euler_step)
