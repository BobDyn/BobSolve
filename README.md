# BobSolve

BobSolve contains Python reference implementations of numerical methods for
nonlinear systems, ordinary differential equations (ODEs) and
differential-algebraic equations (DAEs). Each problem definition is separate
from the algorithm that solves it.

## Run an example

From the repository root in a Python virtual environment, install the
[dependencies](requirements.txt).

```sh
python -m pip install -r requirements.txt
```

The following system finds the intersection of the unit circle with the line
`x = y`. The initial estimate selects the positive root.

```python
import numpy as np

from solver.nonlinear.newton_raphson import NewtonRaphsonSolver
from solver.problems.nonlinear import NonlinearProblem
from solver.residuals import finite_difference_jacobian


def residual(point):
    x, y = point
    return np.array([x**2 + y**2 - 1.0, x - y])


problem = NonlinearProblem(
    F=residual,
    x0=np.array([0.5, 0.2]),
    jac=finite_difference_jacobian(residual),
)
solver = NewtonRaphsonSolver(problem=problem, tol=1e-8, max_iter=25)
solution, converged, iterations, residual_norm = solver.solve()

assert converged
np.testing.assert_allclose(solution, [1 / np.sqrt(2)] * 2, atol=1e-8, rtol=0)
print(solution)
```

The expected solution is approximately `[0.70710678 0.70710678]`.

## Implementation guide

| Task | Source |
| --- | --- |
| Define a nonlinear system, ODE or DAE | [Problem classes](solver/problems/) |
| Approximate a Jacobian with forward differences | [Residual helper](solver/residuals/finite_difference.py) |
| Solve a dense linear system | [LU factorization](solver/linear/dense_lu.py) |
| Iterate on a nonlinear residual | [Newton–Raphson](solver/nonlinear/newton_raphson.py) |
| Integrate an ODE | [Euler, Heun, Adams–Bashforth, theta and Radau methods](solver/time_integrators/) |
| Define implicit DAE stages | [Backward Euler](solver/time_integrators/euler_backward_dae.py) and [Radau IIA](solver/time_integrators/radau_IIA.py) |
| Change DAE step sizing or error control | [Time stepping](solver/time_integrators/_dae.py) and [regression tests](tests/test_dae_steps.py) |

Run `make test` or `python -m unittest discover -s tests` from the repository root.

For vehicle studies and their supported solvers, see the
[BobSim documentation](https://bobdyn.org/bobsim/section-reference).

## License

[GNU General Public License v3.0](LICENSE)
