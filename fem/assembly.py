"""Global assembly of the finite element system."""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp

from fem.elements import line_load, line_stiffness, triangle_load, triangle_stiffness
from fem.mesh import Mesh

SourceTerm = Callable[[np.ndarray], np.ndarray] | float


def _evaluate_source(f: SourceTerm, nodes: np.ndarray) -> np.ndarray:
    """Evaluate the source term at every mesh node."""
    if callable(f):
        values = np.asarray(f(nodes), dtype=float).reshape(-1)
        if values.shape[0] != nodes.shape[0]:
            raise ValueError(
                "source function must return one value per node "
                f"(got {values.shape[0]} values for {nodes.shape[0]} nodes)"
            )
        return values
    return np.full(nodes.shape[0], float(f))


def assemble_poisson(
    mesh: Mesh,
    f: SourceTerm = 0.0,
    kappa: float = 1.0,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble the stiffness matrix and load vector for the Poisson problem.

        -div(kappa grad u) = f   on the mesh domain

    Parameters
    ----------
    mesh:
        A 1D or 2D simplicial :class:`~fem.mesh.Mesh`.
    f:
        Source term. Either a constant or a callable ``f(nodes) -> values``
        taking the ``(n_nodes, dim)`` coordinate array.
    kappa:
        Constant diffusion coefficient.

    Returns
    -------
    K:
        Sparse ``(n_nodes, n_nodes)`` stiffness matrix (CSR).
    b:
        Dense load vector of length ``n_nodes``.
    """
    if mesh.dim not in (1, 2):
        raise NotImplementedError(f"unsupported mesh dimension: {mesh.dim}")

    f_nodes = _evaluate_source(f, mesh.nodes)

    nodes_per_element = mesh.elements.shape[1]
    n_entries = mesh.n_elements * nodes_per_element * nodes_per_element
    rows = np.empty(n_entries, dtype=int)
    cols = np.empty(n_entries, dtype=int)
    data = np.empty(n_entries, dtype=float)
    b = np.zeros(mesh.n_nodes)

    idx = 0
    for element in mesh.elements:
        coords = mesh.nodes[element]
        if mesh.dim == 1:
            ke = line_stiffness(coords[0, 0], coords[1, 0], kappa)
            fe = line_load(coords[0, 0], coords[1, 0], f_nodes[element[0]], f_nodes[element[1]])
        else:
            ke = triangle_stiffness(coords, kappa)
            fe = triangle_load(coords, f_nodes[element])

        n = nodes_per_element
        rows[idx : idx + n * n] = np.repeat(element, n)
        cols[idx : idx + n * n] = np.tile(element, n)
        data[idx : idx + n * n] = ke.ravel()
        idx += n * n
        b[element] += fe

    K = sp.coo_matrix((data, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes)).tocsr()
    return K, b
