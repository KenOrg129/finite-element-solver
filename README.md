# finite-element-solver

A small, readable finite element solver in Python (NumPy + SciPy). It solves
Poisson-type problems

```
-div(kappa grad u) = f   in the domain
                 u = g   on the boundary (Dirichlet)
```

with linear (P1) elements:

- **1D**: line elements on an interval
- **2D**: triangular elements on structured rectangle meshes (or any
  user-supplied simplicial mesh)

The code is intentionally compact so each stage of the FEM pipeline — meshing,
element matrices, assembly, boundary conditions, solve — is easy to follow and
extend.

## Installation

```bash
pip install -e .          # library only
pip install -e ".[dev]"   # library + pytest
```

## Quick start

```python
import numpy as np
from fem import solve_poisson_2d

# -Laplace(u) = 2*pi^2 sin(pi x) sin(pi y) on the unit square, u = 0 on boundary
def f(nodes):
    return 2 * np.pi**2 * np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])

mesh, u = solve_poisson_2d(nx=32, ny=32, f=f)
print(u.max())  # ~1.0 (exact solution is sin(pi x) sin(pi y))
```

Lower-level building blocks are also exposed:

```python
from fem import rectangle_mesh, assemble_poisson, apply_dirichlet
import scipy.sparse.linalg as spla

mesh = rectangle_mesh(nx=16, ny=16)
K, b = assemble_poisson(mesh, f=1.0, kappa=2.0)
K, b = apply_dirichlet(K, b, mesh.boundary_nodes, values=0.0)
u = spla.spsolve(K.tocsc(), b)
```

## Package layout

| Module | Purpose |
| --- | --- |
| `fem/mesh.py` | `Mesh` dataclass + `interval_mesh` / `rectangle_mesh` generators |
| `fem/elements.py` | Element stiffness matrices and consistent load vectors (P1 line & triangle) |
| `fem/assembly.py` | Global sparse assembly (`assemble_poisson`) |
| `fem/boundary.py` | Dirichlet boundary conditions via symmetric elimination |
| `fem/solver.py` | High-level `solve`, `solve_poisson_1d`, `solve_poisson_2d` |

## Examples

```bash
python examples/poisson_1d.py
python examples/poisson_2d.py   # saves a contour plot if matplotlib is installed
```

## Tests

The test suite verifies the solver against exact/manufactured solutions and
checks the expected O(h²) convergence rate:

```bash
pytest
```

## Extending

Natural next steps this structure supports:

- Neumann/Robin boundary conditions (add boundary-edge assembly)
- Quadratic (P2) elements (extend `fem/elements.py`)
- Unstructured meshes (construct `Mesh` from any nodes/connectivity, e.g. Gmsh)
- Time-dependent problems (add a mass matrix and time stepping)
