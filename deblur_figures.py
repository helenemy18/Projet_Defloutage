import numpy as np
from deblur import load_image, my_fista, figure_path
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "legend.fontsize": 10})
cache = {}


def problem(eps=0.1, blur=1.0):
    """Construit le problème et calcule F* une seule fois."""
    if (eps, blur) not in cache:
        _, A, b, _, _ = load_image("dog", 3, blur)
        _, costs = my_fista(A, b, 0.0, eps=eps, niter=5000, acceleration=True)
        cache[eps, blur] = (A, b, costs.min())
    return cache[eps, blur]


def curve(ax, label, color, eps=0.1, blur=1.0, alpha=1.0, fista=True):
    A, b, opt = problem(eps, blur)
    _, gap = my_fista(A, b, opt, eps=eps, niter=100,
                      acceleration=fista, alpha_multiplier=alpha)
    ax.loglog(np.arange(1, len(gap) + 1), gap, color=color,
              ls="-" if fista else "--", label=label)


def save(fig, ax, name):
    ax.set_xlabel("Itération $k$")
    ax.set_ylabel(r"$F(x_k) - F^*$")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path("comparaisons", name))
    plt.close(fig)


# 1. Effet d'epsilon
fig, ax = plt.subplots(figsize=(6, 4))
for i, eps in enumerate([1e-4, 1e-2, 0.1, 1.0]):
    curve(ax, rf"FISTA, $\epsilon={eps:g}$", f"C{i}", eps=eps)
curve(ax, r"ISTA, $\epsilon=0.1$", "C2", fista=False)
save(fig, ax, "fig_epsilon.pdf")

# 2. Effet du pas
fig, ax = plt.subplots(figsize=(6, 4))
for i, a in enumerate([0.2, 0.5, 1.0, 1.5]):
    curve(ax, rf"FISTA, $\alpha={a:g}/L$", f"C{i}", alpha=a)
curve(ax, r"ISTA, $\alpha=1.5/L$", "C3", alpha=1.5, fista=False)
ax.set_ylim(top=1e10)  # FISTA à 1.5/L sort du cadre: ça diverge
save(fig, ax, "fig_step.pdf")

# 3. Effet du flou
fig, ax = plt.subplots(figsize=(6, 4))
for i, (s, name) in enumerate([(10, "faible"), (1, "de base"), (0.1, "fort")]):
    curve(ax, f"FISTA, flou {name}", f"C{i}", blur=s)
    curve(ax, f"ISTA, flou {name}", f"C{i}", blur=s, fista=False)
save(fig, ax, "fig_blur.pdf")