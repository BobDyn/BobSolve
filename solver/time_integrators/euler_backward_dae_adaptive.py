from solver.time_integrators._dae import AdaptiveDAE
from solver.time_integrators.euler_backward_dae import backward_euler_step


class EulerBackwardDAEAdaptiveIntegrator(AdaptiveDAE):
    """Adaptive EulerBackwardDAE with step doubling for index-1 DAEs."""

    integrator_type = "euler_backward_dae_adaptive"
    advance = staticmethod(backward_euler_step)

    def __init__(self, problem, p=1, tol=1e-4, h0=1e-2, safety=0.9):
        super().__init__(problem, p, tol, h0, safety)
