import numpy as np

from solver.linear.base import LinearSolver


class DenseLUSolver(LinearSolver):
    """
    Dense linear solver using numpy's LU-based solver (Gaussian elimination).
    """

    def solve(self, A, b):
        return np.linalg.solve(A, b)