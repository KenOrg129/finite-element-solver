"""Solve the 2D Poisson problem on the unit square with a manufactured solution.

    -Laplace(u) = 2 pi^2 sin(pi x) sin(pi y),  u = 0 on the boundary
    exact solution: u = sin(pi x) sin(pi y)

Run:
    python examples/poisson_2d.py

If matplotlib is installed, a contour plot is saved to poisson_2d.png.
"""

import numpy as np

from fem import solve_poisson_2d


def main() -> None:
    def source(nodes: np.ndarray) -> np.ndarray:
        return 2.0 * np.pi**2 * np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])

    mesh, u = solve_poisson_2d(nx=48, ny=48, f=source)
    exact = np.sin(np.pi * mesh.nodes[:, 0]) * np.sin(np.pi * mesh.nodes[:, 1])
    error = np.max(np.abs(u - exact))

    print(f"nodes:          {mesh.n_nodes}")
    print(f"elements:       {mesh.n_elements}")
    print(f"max |u - u_ex|: {error:.3e}")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        tcf = ax.tricontourf(
            mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.elements, u, levels=20, cmap="viridis"
        )
        fig.colorbar(tcf, ax=ax, label="u")
        ax.set_title("2D Poisson solution")
        ax.set_aspect("equal")
        fig.savefig("poisson_2d.png", dpi=150, bbox_inches="tight")
        print("saved plot to poisson_2d.png")
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
