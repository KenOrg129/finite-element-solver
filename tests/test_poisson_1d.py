"""Verification tests for the 1D Poisson solver against exact solutions."""

import numpy as np
import pytest

from fem import interval_mesh, solve_poisson_1d
from fem.assembly import assemble_poisson


def test_constant_source_matches_exact_solution():
    # -u'' = 1 on (0, 1), u(0) = u(1) = 0  =>  u(x) = x(1 - x)/2
    x, u = solve_poisson_1d(0.0, 1.0, n_elements=32, f=1.0)
    exact = x * (1.0 - x) / 2.0
    # P1 FEM with the consistent load is nodally exact for this problem.
    assert np.allclose(u, exact, atol=1e-12)


def test_sinusoidal_source_converges_quadratically():
    # -u'' = pi^2 sin(pi x)  =>  u(x) = sin(pi x)
    def f(nodes):
        return np.pi**2 * np.sin(np.pi * nodes[:, 0])

    errors = []
    for n in (8, 16, 32):
        x, u = solve_poisson_1d(0.0, 1.0, n_elements=n, f=f)
        errors.append(np.max(np.abs(u - np.sin(np.pi * x))))

    rate1 = np.log2(errors[0] / errors[1])
    rate2 = np.log2(errors[1] / errors[2])
    assert rate1 > 1.8 and rate2 > 1.8  # O(h^2) convergence


def test_nonzero_dirichlet_values():
    # -u'' = 0, u(0) = 2, u(1) = 5  =>  u(x) = 2 + 3x
    def g(coords):
        return 2.0 + 3.0 * coords[:, 0]

    x, u = solve_poisson_1d(0.0, 1.0, n_elements=16, f=0.0, dirichlet_values=g)
    assert np.allclose(u, 2.0 + 3.0 * x, atol=1e-12)


def test_kappa_scales_solution():
    # -kappa u'' = 1  =>  u = x(1-x)/(2 kappa)
    x, u = solve_poisson_1d(0.0, 1.0, n_elements=16, f=1.0, kappa=4.0)
    assert np.allclose(u, x * (1.0 - x) / 8.0, atol=1e-12)


def test_stiffness_matrix_is_symmetric():
    mesh = interval_mesh(0.0, 1.0, 10)
    K, _ = assemble_poisson(mesh, f=1.0)
    assert (K - K.T).nnz == 0


def test_invalid_interval_raises():
    with pytest.raises(ValueError):
        interval_mesh(1.0, 0.0, 4)
    with pytest.raises(ValueError):
        interval_mesh(0.0, 1.0, 0)
