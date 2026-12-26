from solver.time_integrators._dae import AdaptiveDAE
from solver.time_integrators.radau_IIA import radau_step


class RadauIIAAdaptiveIntegrator(AdaptiveDAE):
    """Adaptive RadauIIA with step doubling for index-1 DAEs."""

    integrator_type = "radau_iia_adaptive"
    advance = staticmethod(radau_step)

    def __init__(self, problem, p=3, tol=1e-4, h0=1e-2, safety=0.9):
        super().__init__(problem, p, tol, h0, safety)
