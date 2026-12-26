import numpy as np

from solver.time_integrators._dae import FixedDAE, solve_stage


def radau_step(dae, y_n, z_n, t_n, h):
    """Solve two coupled Radau IIA stages at one third and one full step."""
    width = dae.ny + dae.nz

    def unpack(x):
        first, last = x[:width], x[width:]
        return first[:dae.ny], first[dae.ny:], last[:dae.ny], last[dae.ny:]

    def residual(x):
        y1, z1, y2, z2 = unpack(x)
        t1, t2 = t_n + h / 3, t_n + h
        f1, f2 = dae.f(y1, z1, t1), dae.f(y2, z2, t2)
        return np.concatenate([
            y1 - y_n - h * (5/12 * f1 - 1/12 * f2),
            dae.g(y1, z1, t1),
            y2 - y_n - h * (3/4 * f1 + 1/4 * f2),
            dae.g(y2, z2, t2),
        ])

    stages = solve_stage(residual, np.concatenate([y_n, z_n, y_n, z_n]))
    _, _, y2, z2 = unpack(stages)
    return y2, z2


class RadauIIAIntegrator(FixedDAE):
    """Third-order Radau IIA for index-1 DAEs."""

    integrator_type = "radau_iia"
    advance = staticmethod(radau_step)
