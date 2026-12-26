import unittest

import numpy as np

from solver.residuals import finite_difference_jacobian


class ResidualTests(unittest.TestCase):
    def test_rectangular_jacobian(self):
        def residual(x):
            return np.array([x[0] ** 2, x[1] - x[0], x[1] * x[0]])

        x = np.array([2.0, 0.0])
        jac = finite_difference_jacobian(residual)
        np.testing.assert_allclose(jac(x), [[4, 0], [-1, 1], [0, 2]], rtol=1e-5)
        np.testing.assert_array_equal(x, [2.0, 0.0])
