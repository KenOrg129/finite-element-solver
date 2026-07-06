"""Boundary condition handling."""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp

DirichletValue = Callable[[np.ndarray], np.ndarray] | float


def apply_dirichlet(
    K: sp.csr_matrix,
    b: np.ndarray,
    dirichlet_nodes: np.ndarray,
    values: DirichletValue = 0.0,
    nodes: np.ndarray | None = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Impose Dirichlet conditions ``u = g`` on the given nodes.

    Uses the symmetric elimination approach: known values are moved to the
    right-hand side, and constrained rows/columns are replaced by identity.

    Parameters
    ----------
    K, b:
        Assembled stiffness matrix and load vector.
    dirichlet_nodes:
        Indices of constrained nodes.
    values:
        Either a constant or a callable ``g(coords) -> values`` evaluated at
        the constrained node coordinates (requires ``nodes``).
    nodes:
        Full ``(n_nodes, dim)`` coordinate array; required when ``values``
        is a callable.

    Returns
    -------
    K_bc, b_bc:
        Modified system with boundary conditions applied. The original
        inputs are not mutated.
    """
    dirichlet_nodes = np.asarray(dirichlet_nodes, dtype=int)
    n = b.shape[0]

    if callable(values):
        if nodes is None:
            raise ValueError("nodes must be provided when values is a callable")
        g = np.asarray(values(nodes[dirichlet_nodes]), dtype=float).reshape(-1)
        if g.shape[0] != dirichlet_nodes.shape[0]:
            raise ValueError("boundary value function must return one value per node")
    else:
        g = np.full(dirichlet_nodes.shape[0], float(values))

    u_known = np.zeros(n)
    u_known[dirichlet_nodes] = g

    # Move known contributions to the RHS, then zero out rows/columns.
    b_bc = b - K @ u_known

    mask = np.ones(n, dtype=bool)
    mask[dirichlet_nodes] = False

    diag = sp.diags(mask.astype(float))
    K_bc = (diag @ K @ diag).tolil()
    K_bc[dirichlet_nodes, dirichlet_nodes] = 1.0
    b_bc[dirichlet_nodes] = g

    return K_bc.tocsr(), b_bc
