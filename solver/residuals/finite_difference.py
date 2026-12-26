import numpy as np


def finite_difference_jacobian(func):
    """
    Construct a numerical Jacobian function using forward finite differences.

    This returns a callable J(x) that approximates the Jacobian of the
    residual function F(x).

    The perturbation for each variable follows the rule:

        db_i = max(1e-6, 1e-5 * abs(x_i))

    Parameters
    ----------
    func : callable
        Residual function F(x). Must accept a vector x of shape (n,)
        and return a vector of shape (n,).

    Returns
    -------
    jac : callable
        Function that computes the numerical Jacobian J(x).
    """

    def jac(x):

        x = np.asarray(x, dtype=float)
        f0 = np.asarray(func(x), dtype=float)

        n = x.size
        m = f0.size

        J = np.zeros((m, n))

        for j in range(n):

            db = max(1e-6, 1e-5 * abs(x[j]))

            x_pert = x.copy()
            x_pert[j] += db

            f_pert = np.asarray(func(x_pert), dtype=float)

            J[:, j] = (f_pert - f0) / db

        return J

    return jac