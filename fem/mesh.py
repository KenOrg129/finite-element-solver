"""Mesh data structures and simple structured mesh generators."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    """A simplicial mesh (line elements in 1D, triangles in 2D).

    Attributes
    ----------
    nodes:
        Array of node coordinates with shape ``(n_nodes, dim)``.
    elements:
        Integer connectivity array with shape ``(n_elements, dim + 1)``.
        Each row lists the node indices of one element.
    boundary_nodes:
        Sorted array of node indices lying on the mesh boundary.
    """

    nodes: np.ndarray
    elements: np.ndarray
    boundary_nodes: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    def __post_init__(self) -> None:
        self.nodes = np.atleast_2d(np.asarray(self.nodes, dtype=float))
        self.elements = np.asarray(self.elements, dtype=int)
        self.boundary_nodes = np.asarray(self.boundary_nodes, dtype=int)
        if self.elements.ndim != 2:
            raise ValueError("elements must be a 2D connectivity array")
        expected_nodes_per_element = self.dim + 1
        if self.elements.shape[1] != expected_nodes_per_element:
            raise ValueError(
                f"expected {expected_nodes_per_element} nodes per element for a "
                f"{self.dim}D simplicial mesh, got {self.elements.shape[1]}"
            )
        if self.elements.min(initial=0) < 0 or self.elements.max(initial=-1) >= self.n_nodes:
            raise ValueError("element connectivity references non-existent nodes")

    @property
    def dim(self) -> int:
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elements(self) -> int:
        return self.elements.shape[0]


def interval_mesh(a: float = 0.0, b: float = 1.0, n_elements: int = 10) -> Mesh:
    """Uniform 1D mesh of the interval ``[a, b]`` with linear line elements."""
    if n_elements < 1:
        raise ValueError("n_elements must be >= 1")
    if not b > a:
        raise ValueError("interval requires b > a")

    nodes = np.linspace(a, b, n_elements + 1).reshape(-1, 1)
    elements = np.column_stack([np.arange(n_elements), np.arange(1, n_elements + 1)])
    boundary = np.array([0, n_elements], dtype=int)
    return Mesh(nodes=nodes, elements=elements, boundary_nodes=boundary)


def rectangle_mesh(
    nx: int = 10,
    ny: int = 10,
    width: float = 1.0,
    height: float = 1.0,
) -> Mesh:
    """Structured triangular mesh of the rectangle ``[0, width] x [0, height]``.

    Each grid cell is split into two right triangles with counter-clockwise
    node ordering (positive area).
    """
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    x = np.linspace(0.0, width, nx + 1)
    y = np.linspace(0.0, height, ny + 1)
    xx, yy = np.meshgrid(x, y)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])

    def node_id(i: int, j: int) -> int:
        return j * (nx + 1) + i

    triangles: list[tuple[int, int, int]] = []
    for j in range(ny):
        for i in range(nx):
            n00 = node_id(i, j)
            n10 = node_id(i + 1, j)
            n01 = node_id(i, j + 1)
            n11 = node_id(i + 1, j + 1)
            triangles.append((n00, n10, n11))
            triangles.append((n00, n11, n01))

    on_boundary = (
        np.isclose(nodes[:, 0], 0.0)
        | np.isclose(nodes[:, 0], width)
        | np.isclose(nodes[:, 1], 0.0)
        | np.isclose(nodes[:, 1], height)
    )
    boundary = np.flatnonzero(on_boundary)

    return Mesh(nodes=nodes, elements=np.array(triangles, dtype=int), boundary_nodes=boundary)
