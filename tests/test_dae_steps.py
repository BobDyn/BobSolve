"""Index-1 examples with known endpoints and unequal state dimensions."""

import unittest

import numpy as np

from solver.problems.dae import DAEProblem
from solver.time_integrators.euler_backward_dae import EulerBackwardDAEIntegrator
from solver.time_integrators.euler_backward_dae_adaptive import EulerBackwardDAEAdaptiveIntegrator
from solver.time_integrators.radau_IIA import RadauIIAIntegrator
from solver.time_integrators.radau_IIA_adaptive import RadauIIAAdaptiveIntegrator


def ramp(ny, nz):
    return DAEProblem(
        f=lambda y, z, t: np.ones(ny),
        g=lambda y, z, t: z - y.sum() - t,
        y0=np.zeros(ny), z0=np.zeros(nz), t0=0.0, tf=0.25,
    )


class DAEIntegrationTests(unittest.TestCase):
    def test_roundoff_does_not_create_an_extra_step(self):
        problem = ramp(1, 1)
        problem.tf = 1.0
        for scheme in (EulerBackwardDAEIntegrator, RadauIIAIntegrator):
            integrator = scheme(problem, 0.1)
            t, x = integrator.solve()
            self.assertEqual(integrator.n_steps, 10)
            self.assertEqual(t[-1], problem.tf)
            np.testing.assert_allclose(x[:, 0], t, atol=1e-8)

    def test_invalid_steps(self):
        for h in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                EulerBackwardDAEIntegrator(ramp(1, 1), h)
            with self.assertRaises(ValueError):
                RadauIIAAdaptiveIntegrator(ramp(1, 1), h0=h)

    def test_state_layout_and_last_partial_step(self):
        for ny, nz in [(1, 2), (2, 1), (1, 1)]:
            problem = ramp(ny, nz)
            for method in (
                EulerBackwardDAEIntegrator(problem, 0.1),
                RadauIIAIntegrator(problem, 0.1),
                EulerBackwardDAEAdaptiveIntegrator(problem, h0=0.1),
                RadauIIAAdaptiveIntegrator(problem, h0=0.1),
            ):
                with self.subTest(method=method.integrator_type, ny=ny, nz=nz):
                    t, x = method.solve()
                    self.assertEqual(t[-1], problem.tf)
                    self.assertEqual(len(t), method.n_steps + 1)
                    self.assertTrue(np.all(np.diff(t) > 0))
                    self.assertEqual(x.shape, (len(t), ny + nz))
                    expected = np.r_[np.ones(ny), (ny + 1) * np.ones(nz)]
                    np.testing.assert_allclose(x, np.outer(t, expected), atol=1e-9)

    def test_coupled_decay(self):
        problem = DAEProblem(
            f=lambda y, z, t: -z, g=lambda y, z, t: z - y,
            y0=[1.0], z0=[1.0], t0=0.0, tf=1.0,
        )
        for method in (EulerBackwardDAEAdaptiveIntegrator, RadauIIAAdaptiveIntegrator):
            integrator = method(problem, h0=0.5, tol=1e-4)
            t, x = integrator.solve()
            self.assertLess(t[1], 0.5)
            np.testing.assert_allclose(x[:, 0], np.exp(-t), atol=1e-4)
            np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-8)
