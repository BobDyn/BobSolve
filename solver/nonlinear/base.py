from abc import ABC, abstractmethod


class NonlinearSolver(ABC):
    """
    Base class for all numerical nonlinear solvers.

    A solver is responsible for computing the solution of a given
    Problem instance. Subclasses implement specific numerical
    algorithms.

    Subclasses must implement the 'solve' method.

    Attributes
    ----------
    solver_type : str
        Identifier describing the solver category.
    """

    solver_type = "generic"

    @abstractmethod
    def solve(self, problem):
        """
        Solve the given problem.

        Parameters
        ----------
        problem : Problem
            Instance of a Problem subclass defining the mathematical
            system to solve.

        Returns
        -------
        Any
            Solver-specific result, typically the computed solution vector.

        Notes
        -----
        The exact behavior depends on the solver implementation. Return
        type and shape are flexible. Some solvers may return additional
        diagnostic information such as iteration counts, residual norms,
        or convergence flags.
        """
        ...