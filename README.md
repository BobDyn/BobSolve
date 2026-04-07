# BobSolve

**BobSolve** is an open-source numerical methods library focused on solving nonlinear systems, ODEs, and DAEs.

It provides clean, from-scratch implementations of core algorithms used in simulation, with an emphasis on clarity, stability, and physical modeling applications.

BobSolve is part of the broader **BobDyn** ecosystem and serves as the numerical foundation for simulation workflows.

---

## Overview

BobSolve focuses on:

* Nonlinear system solvers (Newton-Raphson)
* Time integration methods (explicit, implicit, adaptive)
* Differential-Algebraic Equation (DAE) solvers
* Modular problem definitions (ODE, DAE, nonlinear)
* Clear separation between problems, solvers, and linear algebra

> ⚠️ **Current Status:**
> Core solvers are implemented and functional.
> The library is actively evolving toward improved robustness and expanded method coverage.

---

## Intended Use

BobSolve is **not intended to replace production-grade numerical libraries** such as SciPy or Sundials.

Instead, it serves as a **transparent, educational reference implementation** of core numerical methods used in simulation.

The focus is on:

* clarity of implementation
* direct correspondence between theory and code
* facilitating understanding of solver behavior

This makes BobSolve particularly useful for:

* learning numerical methods
* debugging and validating simulation workflows
* exploring solver behavior in a controlled setting

For production applications, highly optimized and extensively tested libraries should be used.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/BobDyn/BobSolve.git
cd BobSolve
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Getting Started

### Example: Solve a nonlinear system

```python
from nonlinear.newton_raphson import NewtonRaphson
from problems.nonlinear import NonlinearProblem

def F(x):
    return ...

problem = NonlinearProblem(F, x0=[...])
solver = NewtonRaphson()

solution = solver.solve(problem)
```

---

## Repository Structure

```text
BobSolve/
├── linear/             # Linear system solvers (e.g., LU decomposition)
├── nonlinear/          # Nonlinear solvers (Newton-Raphson)
├── time_integrators/   # ODE and DAE time integration methods
├── problems/           # Problem definitions (ODE, DAE, nonlinear)
├── residuals/          # Residual evaluation and autodiff tools
├── submissions/        # Coursework and derivations (reference material)
```

---

## Core Components

### 🔢 Linear Solvers

* Dense LU decomposition
* Modular interface for extending linear solvers

---

### 🔁 Nonlinear Solvers

* Newton-Raphson method
* Designed for reuse across:

  * standalone nonlinear systems
  * implicit time integrators
  * DAE solvers

---

### ⏱ Time Integrators

Includes:

* Explicit methods:

  * Euler Forward
  * Adams-Bashforth
  * Heun

* Implicit methods:

  * Euler Backward
  * Theta Method
  * Radau IIA

* Adaptive variants for error-controlled integration

* DAE-compatible solvers

---

### 📐 Problem Definitions

* `NonlinearProblem`
* `ODEProblem`
* `DAEProblem`

These provide a unified interface between mathematical formulation and solver implementation.

---

### 🧮 Residuals

* Automatic differentiation tools
* Residual evaluation for nonlinear systems

---

## Modeling Philosophy

BobSolve follows a strict design philosophy:

* **Clarity over abstraction**
  Algorithms are implemented to be readable and understandable

* **From-scratch implementations**
  No reliance on black-box solver libraries

* **Separation of concerns**

  * Problems define equations
  * Solvers define algorithms
  * Linear algebra is modular

* **Simulation-oriented design**
  Built to support real-world physics simulations (e.g., vehicle dynamics)

---

## Example Use Cases

* Solve nonlinear systems arising from implicit equations
* Integrate stiff ODE systems
* Solve index-1 DAEs
* Prototype and analyze numerical methods
* Support simulation workflows (BobDyn)

---

## Submissions

The `submissions/` directory contains coursework and derivations used in developing the methods in this library.

These provide:

* theoretical background
* method derivations
* validation examples

---

## Roadmap

* Improve solver robustness and convergence handling
* Expand DAE solver capabilities
* Add Jacobian-free methods
* Improve adaptive step-size control
* Integrate with BobSim workflows

---

## License

This project is licensed under the GNU General Public License v3.0 (GPLv3).

See the [LICENSE](LICENSE) file for details.

---

## Related Projects

* **BobLib** – Modelica-based vehicle dynamics library
* **BobSim** – Simulation orchestration and DOE workflows
* **BobDocs** – Documentation and examples

---

## Author

Developed as part of the **BobDyn** project.
