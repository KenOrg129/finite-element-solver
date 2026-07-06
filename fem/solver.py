"""High-level convenience solvers."""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from fem.assembly import SourceTerm, assemble_poisson
from fem.boundary import DirichletValue, apply_dirichlet
from fem.mesh import Mesh, interval_mesh, rectangle_mesh


def solve(
    mesh: Mesh,
    f: SourceTerm = 0.0,
    kappa: float = 1.0,
    dirichlet_values: DirichletValue = 0.0,
) -> np.ndarray:
    """Solve the Poisson problem on ``mesh`` with Dirichlet conditions.

        -div(kappa grad u) = f  in the domain
                         u = g  on the boundary nodes of the mesh

    Returns the nodal solution vector of length ``mesh.n_nodes``.
    """
    if mesh.boundary_nodes.size == 0:
        raise ValueError(
            "mesh has no boundary nodes; a pure Neumann Poisson problem is singular"
        )
    K, b = assemble_poisson(mesh, f=f, kappa=kappa)
    K_bc, b_bc = apply_dirichlet(
        K, b, mesh.boundary_nodes, values=dirichlet_values, nodes=mesh.nodes
    )
    return spla.spsolve(K_bc.tocsc(), b_bc)


def solve_poisson_1d(
    a: float = 0.0,
    b: float = 1.0,
    n_elements: int = 64,
    f: SourceTerm = 1.0,
    kappa: float = 1.0,
    dirichlet_values: DirichletValue = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``-kappa u'' = f`` on ``[a, b]`` with Dirichlet endpoints.

    Returns ``(x, u)`` where ``x`` are the node coordinates.
    """
    mesh = interval_mesh(a, b, n_elements)
    u = solve(mesh, f=f, kappa=kappa, dirichlet_values=dirichlet_values)
    return mesh.nodes[:, 0], u


def solve_poisson_2d(
    nx: int = 32,
    ny: int = 32,
    width: float = 1.0,
    height: float = 1.0,
    f: SourceTerm = 1.0,
    kappa: float = 1.0,
    dirichlet_values: DirichletValue = 0.0,
) -> tuple[Mesh, np.ndarray]:
    """Solve the Poisson problem on a rectangle with Dirichlet boundary.

    Returns ``(mesh, u)`` with the nodal solution ``u``.
    """
    mesh = rectangle_mesh(nx=nx, ny=ny, width=width, height=height)
    u = solve(mesh, f=f, kappa=kappa, dirichlet_values=dirichlet_values)
    return mesh, u
