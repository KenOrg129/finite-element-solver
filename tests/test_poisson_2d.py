"""Verification tests for the 2D Poisson solver against exact solutions."""

import numpy as np

from fem import rectangle_mesh, solve_poisson_2d
from fem.assembly import assemble_poisson
from fem.elements import triangle_gradients, triangle_stiffness


def exact_sin_product(nodes):
    return np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])


def sin_source(nodes):
    return 2.0 * np.pi**2 * exact_sin_product(nodes)


def test_manufactured_solution_accuracy():
    # -Laplace(u) = 2 pi^2 sin(pi x) sin(pi y)  =>  u = sin(pi x) sin(pi y)
    mesh, u = solve_poisson_2d(nx=32, ny=32, f=sin_source)
    error = np.max(np.abs(u - exact_sin_product(mesh.nodes)))
    assert error < 5e-3


def test_manufactured_solution_converges_quadratically():
    errors = []
    for n in (8, 16, 32):
        mesh, u = solve_poisson_2d(nx=n, ny=n, f=sin_source)
        errors.append(np.max(np.abs(u - exact_sin_product(mesh.nodes))))
    rate1 = np.log2(errors[0] / errors[1])
    rate2 = np.log2(errors[1] / errors[2])
    assert rate1 > 1.7 and rate2 > 1.7  # O(h^2) convergence


def test_boundary_values_are_enforced():
    def g(coords):
        return coords[:, 0] + 2.0 * coords[:, 1]

    mesh, u = solve_poisson_2d(nx=8, ny=8, f=0.0, dirichlet_values=g)
    assert np.allclose(u[mesh.boundary_nodes], g(mesh.nodes[mesh.boundary_nodes]))
    # Harmonic extension of a linear boundary function is that linear function.
    assert np.allclose(u, g(mesh.nodes), atol=1e-10)


def test_stiffness_matrix_symmetric_and_kernel_contains_constants():
    mesh = rectangle_mesh(nx=6, ny=5)
    K, _ = assemble_poisson(mesh, f=1.0)
    assert np.max(np.abs((K - K.T).toarray())) < 1e-13
    # Without boundary conditions, constants lie in the kernel of K.
    ones = np.ones(mesh.n_nodes)
    assert np.max(np.abs(K @ ones)) < 1e-12


def test_element_stiffness_reference_triangle():
    # Unit right triangle: known analytical stiffness matrix.
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    ke = triangle_stiffness(coords)
    expected = 0.5 * np.array(
        [[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    assert np.allclose(ke, expected)


def test_triangle_gradients_partition_of_unity():
    coords = np.array([[0.2, 0.1], [1.3, 0.4], [0.5, 1.7]])
    grads, area = triangle_gradients(coords)
    assert area > 0
    # Basis functions sum to 1, so gradients sum to 0.
    assert np.allclose(grads.sum(axis=0), 0.0)


def test_rectangle_mesh_structure():
    mesh = rectangle_mesh(nx=3, ny=2, width=3.0, height=2.0)
    assert mesh.n_nodes == 4 * 3
    assert mesh.n_elements == 3 * 2 * 2
    # All triangles positively oriented.
    for element in mesh.elements:
        (x0, y0), (x1, y1), (x2, y2) = mesh.nodes[element]
        signed = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        assert signed > 0
