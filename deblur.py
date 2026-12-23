from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pylops


def figure_path(subfolder, name):
    """Renvoie figures/subfolder/name, en créant le dossier si nécessaire."""
    folder = Path("figures") / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


# =============================================================================
# CHARGEMENT D'IMAGE
# =============================================================================

def load_image(kind="dog", sampling=3, blur_scale=1.0):
    file_name, channel = ("dog_rgb.npy", 2) if kind == "dog" else ("chateau.npy", 1)
    im = np.load(file_name)[::sampling, ::sampling, channel]
    Nz, Nx = im.shape

    nh = [15, 25]
    hz = np.exp(-0.1 * blur_scale * np.linspace(-(nh[0] // 2), nh[0] // 2, nh[0]) ** 2)
    hx = np.exp(-0.3 * blur_scale * np.linspace(-(nh[1] // 2), nh[1] // 2, nh[1]) ** 2)
    hz /= np.trapezoid(hz)
    hx /= np.trapezoid(hx)
    h = hz[:, np.newaxis] * hx[np.newaxis, :]

    Cop = pylops.signalprocessing.Convolve2D(
        (Nz, Nx), h=h, offset=(nh[0] // 2, nh[1] // 2), dtype="float32")
    Wop = pylops.signalprocessing.DWT2D((Nz, Nx), wavelet="haar", level=3)
    imblur = Cop * im
    return Wop, Cop * Wop.H, imblur.ravel(), im, imblur


# =============================================================================
# ALGORITHMES ISTA / FISTA
# =============================================================================

def my_fista(A, b, opt_cost, eps=1e-1, niter=100, tol=1e-10, acceleration=False, alpha_multiplier=1.0):
    """
    Algorithmes ISTA (acceleration=False) et FISTA (acceleration=True).
    Renvoie la solution x et l'historique de l'écart F(x_k) - opt_cost.
    """
    n = A.shape[1]
    x = np.zeros(n)
    opt_gap_cost = []

    ATA = A.H * A
    L = ATA.eigs(neigs=1, symmetric=True)[0].real
    alpha = alpha_multiplier/L

    def soft_threshold(y, threshold):
        return np.sign(y) * np.maximum(np.abs(y) - threshold, 0)

    def compute_cost(x_eval):
        residual = A @ x_eval - b
        return 0.5 * np.linalg.norm(residual)**2 + eps * np.linalg.norm(x_eval, 1)

    if acceleration == False:  # ISTA
        for k in range(niter):
            grad_f1 = A.H @ (A @ x - b)
            x_new = soft_threshold(x - alpha * grad_f1, alpha * eps)

            current_cost = compute_cost(x_new)
            opt_gap = current_cost - opt_cost
            opt_gap_cost.append(opt_gap)

            # Vérification de la convergence:
            if np.linalg.norm(x_new - x) < tol:
                x = x_new
                break

            x = x_new

    else:  # FISTA
        y = x.copy()
        Lambda = 1.0

        for k in range(niter):
            x_old = x.copy()

            grad_f1 = A.H @ (A @ y - b)
            x = soft_threshold(y - alpha * grad_f1, alpha * eps)

            current_cost = compute_cost(x)
            opt_gap = current_cost - opt_cost
            opt_gap_cost.append(opt_gap)

            # Mise à jour du terme d'inertie
            Lambda_new = (1 + np.sqrt(1 + 4 * Lambda**2)) / 2
            y = x + ((Lambda - 1) / Lambda_new) * (x - x_old)
            Lambda = Lambda_new

            # Vérification de la convergence
            if np.linalg.norm(x - x_old) < tol:
                break

    return x, np.array(opt_gap_cost)


# =============================================================================
# LANCEMENT ET VISUALISATION
# =============================================================================

def run_program(A, b, Wop, eps_value=0.1, my_iter=100, alpha_multiplier=1.0, tag="base"):
    _, costs = my_fista(A, b, 0.0, eps=eps_value, niter=5000, acceleration=True)
    opt_cost = costs.min()

    _, gap_ista = my_fista(A, b, opt_cost, eps=eps_value, niter=my_iter,
                           alpha_multiplier=alpha_multiplier)
    x, gap_fista = my_fista(A, b, opt_cost, eps=eps_value, niter=my_iter,
                            acceleration=True, alpha_multiplier=alpha_multiplier)

    k = np.arange(1, len(gap_ista) + 1)
    plt.figure(figsize=(6, 4))
    plt.loglog(k, gap_ista, "C0", label="ISTA")
    plt.loglog(np.arange(1, len(gap_fista) + 1), gap_fista, "C1", label="FISTA")
    plt.loglog(k, gap_ista[0] / k, "C0--", label="1/k")
    plt.loglog(k, gap_fista[0] / k**2, "C1--", label="1/k²")
    plt.xlabel("Itération k")
    plt.ylabel("F(x_k) - F*")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path("convergence", f"convergence_{tag}.pdf"))
    plt.close()
    return (Wop.H * x).reshape(Wop.dims)


def visualise_results(im, imblur, imrec, cmap="viridis", tag="base"):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, img, title in zip(axes, [im, imblur, imrec],
                              ["Original", "Floue", "Défloutée (FISTA)"]):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title)
    psnr = 10 * np.log10(255**2 / np.mean((im.astype(float) - imrec) ** 2))
    print(f"{tag}: PSNR = {psnr:.2f} dB")
    plt.tight_layout()
    plt.savefig(figure_path("images", f"images_{tag}.pdf"))
    plt.close(fig)


def experiment(tag, kind="dog", sampling=3, blur=1.0, eps=0.1, alpha=1.0):
    Wop, A, b, im, imblur = load_image(kind, sampling, blur)
    rec = run_program(A, b, Wop, eps_value=eps, alpha_multiplier=alpha, tag=tag)
    visualise_results(im, imblur, rec, "viridis" if kind == "dog" else "gray", tag)


if __name__ == "__main__":
    for eps in [1e-4, 1e-2, 0.1, 1.0]:
        experiment(f"eps{eps}", eps=eps)
    for a in [0.2, 0.5, 1.5]:
        experiment(f"alpha{a}", alpha=a)
    for blur in [0.1, 10]:
        experiment(f"blur{blur}", blur=blur)
    experiment("castle_s1", kind="castle", sampling=1)