"""Element-level stiffness matrices and load vectors for P1 elements."""

from __future__ import annotations

import numpy as np


def line_stiffness(x0: float, x1: float, kappa: float = 1.0) -> np.ndarray:
    """Stiffness matrix of a linear 1D element on ``[x0, x1]``.

    Discretizes ``-d/dx (kappa du/dx)`` with constant ``kappa`` per element.
    """
    h = float(x1 - x0)
    if h <= 0:
        raise ValueError("element must have positive length (x1 > x0)")
    return (kappa / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])


def line_load(x0: float, x1: float, f0: float, f1: float) -> np.ndarray:
    """Consistent load vector for a linear 1D element.

    Uses the exact integral of the linearly-interpolated source term
    (equivalent to the element mass matrix applied to nodal values of f).
    """
    h = float(x1 - x0)
    return (h / 6.0) * np.array([2.0 * f0 + f1, f0 + 2.0 * f1])


def triangle_area(coords: np.ndarray) -> float:
    """Signed area of a triangle given its ``(3, 2)`` vertex coordinates."""
    (x0, y0), (x1, y1), (x2, y2) = coords
    return 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))


def triangle_gradients(coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Gradients of the P1 basis functions on a triangle.

    Returns
    -------
    grads:
        ``(3, 2)`` array; row ``i`` is the (constant) gradient of the basis
        function attached to vertex ``i``.
    area:
        The (positive) area of the triangle.
    """
    (x0, y0), (x1, y1), (x2, y2) = coords
    signed_area = triangle_area(coords)
    if np.isclose(signed_area, 0.0):
        raise ValueError("degenerate triangle with zero area")
    b = np.array([y1 - y2, y2 - y0, y0 - y1])
    c = np.array([x2 - x1, x0 - x2, x1 - x0])
    grads = np.column_stack([b, c]) / (2.0 * signed_area)
    return grads, abs(signed_area)


def triangle_stiffness(coords: np.ndarray, kappa: float = 1.0) -> np.ndarray:
    """Stiffness matrix of a P1 triangle for ``-div(kappa grad u)``."""
    grads, area = triangle_gradients(coords)
    return kappa * area * (grads @ grads.T)


def triangle_load(coords: np.ndarray, f_vertices: np.ndarray) -> np.ndarray:
    """Consistent load vector for a P1 triangle.

    Integrates the linear interpolant of ``f`` exactly using the element
    mass matrix ``(area / 12) * [[2,1,1],[1,2,1],[1,1,2]]``.
    """
    _, area = triangle_gradients(coords)
    mass = (area / 12.0) * (np.ones((3, 3)) + np.eye(3))
    return mass @ np.asarray(f_vertices, dtype=float)
