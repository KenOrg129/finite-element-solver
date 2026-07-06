"""fem — a small, readable finite element solver.

Currently supports:

- 1D Poisson / bar problems with linear (P1) line elements.
- 2D Poisson problems with linear (P1) triangular elements.

The package is intentionally compact and dependency-light (NumPy + SciPy)
so it can serve both as a teaching reference and as a starting point for
more advanced solvers.
"""

from fem.mesh import Mesh, interval_mesh, rectangle_mesh
from fem.assembly import assemble_poisson
from fem.boundary import apply_dirichlet
from fem.solver import solve_poisson_1d, solve_poisson_2d

__all__ = [
    "Mesh",
    "interval_mesh",
    "rectangle_mesh",
    "assemble_poisson",
    "apply_dirichlet",
    "solve_poisson_1d",
    "solve_poisson_2d",
]

__version__ = "0.1.0"
