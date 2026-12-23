import time

import cvxpy as cp
import numpy as np
from deblur import load_image, my_fista, figure_path
import matplotlib.pyplot as plt


def pylops_to_numpy(Op):
    """
    Convertit un opérateur pylops en matrice numpy dense, colonne par colonne,
    à partir des vecteurs de la base canonique. Possible seulement pour n petit.
    """
    n_in = Op.shape[1]   # colonnes
    n_out = Op.shape[0]  # lignes
    print(f"Converting pylops operator of shape ({n_out}, {n_in}) to numpy...")

    A_np = np.zeros((n_out, n_in), dtype=np.float64)
    e = np.zeros(n_in, dtype=np.float64)

    for i in range(n_in):
        e[i] = 1.0
        A_np[:, i] = Op.matvec(e)
        e[i] = 0.0

    print("Conversion done.")
    return A_np


def solve_cvxpy(A_np, b, eps_value=0.1):
    n = A_np.shape[1]
    x_var = cp.Variable(n)

    objective = cp.Minimize(
        0.5 * cp.sum_squares(A_np @ x_var - b) + eps_value * cp.norm1(x_var)
    )
    problem = cp.Problem(objective)

    print("Solving with CVXPY (CLARABEL)...")
    start = time.time()
    problem.solve(solver=cp.CLARABEL, verbose=False)
    elapsed = time.time() - start

    print(f"  Status : {problem.status}")
    print(f"  Solve time: {elapsed:.2f} s")
    print(f"  Optimal value: {problem.value:.4f}")

    return x_var.value, elapsed


def run_cvxpy(kind, sizes, eps=0.1):
    for s in sizes:
        Wop, A, b, im, imblur = load_image(kind, s)
        x_cvx, t_cvx = solve_cvxpy(pylops_to_numpy(A), b, eps)

        start = time.time()
        x_f, _ = my_fista(A, b, 0.0, eps=eps, niter=500, acceleration=True)
        t_f = time.time() - start

        F = lambda x: 0.5 * np.sum((A @ x - b) ** 2) + eps * np.abs(x).sum()
        print(f"{kind} {im.shape}: CVXPY {t_cvx:.2f}s F={F(x_cvx):.2f} | "
              f"FISTA {t_f:.2f}s F={F(x_f):.2f}")

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, img, title in zip(
                axes, [im, imblur, (Wop.H * x_cvx).reshape(Wop.dims)],
                ["Original", "Floue", "Défloutée (CVXPY)"]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
        plt.tight_layout()
        plt.savefig(figure_path("cvxpy", f"cvxpy_{kind}_{s}.pdf"))
        plt.close(fig)


run_cvxpy("castle", [20, 15, 10])
run_cvxpy("dog", [12, 9])   # dog, 9 : arrêté par le système sur 8 Go de mémoire