"""Solve -u'' = pi^2 sin(pi x) on (0, 1) with u(0) = u(1) = 0.

The exact solution is u(x) = sin(pi x).

Run:
    python examples/poisson_1d.py
"""

import numpy as np

from fem import solve_poisson_1d


def main() -> None:
    def source(nodes: np.ndarray) -> np.ndarray:
        return np.pi**2 * np.sin(np.pi * nodes[:, 0])

    x, u = solve_poisson_1d(0.0, 1.0, n_elements=64, f=source)
    exact = np.sin(np.pi * x)
    error = np.max(np.abs(u - exact))

    print(f"nodes:          {len(x)}")
    print(f"max |u - u_ex|: {error:.3e}")
    print(f"u(0.5) ~ {u[len(x) // 2]:.6f} (exact: 1.0)")


if __name__ == "__main__":
    main()
