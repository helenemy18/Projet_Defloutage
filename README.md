# Défloutage d’images par régularisation ℓ1

Projet numérique du cours d’optimisation de l’ENSTA Paris.

On reconstruit une image nette à partir d’une observation floue en résolvant le problème inverse

    min_x  1/2 ||C Wᴴ x − b||² + ε ||x||₁

où `C` est un flou gaussien, `Wᴴ` la transformée inverse en ondelettes de Haar et `b` l’image floue.

## Contenu

| Fichier | Rôle |
|---|---|
| `deblur.py` | Construction du problème, ISTA et FISTA, expériences principales |
| `figures.py` | Courbes de convergence selon ε, le pas et le flou |
| `cvxpy_deblur.py` | Comparaison avec le solveur CLARABEL via CVXPY |

Le chargement des images et l’opérateur de flou proviennent d’un script fourni dans le cadre du cours.

## Installation

NumPy 2.0 ou plus récent est nécessaire (`np.trapezoid`).

```bash
pip install "numpy>=2.0" matplotlib pylops cvxpy
```

Les images `dog_rgb.npy` et `chateau.npy`, fournies avec le cours, doivent être placées dans le même dossier que les scripts.

## Utilisation

Depuis le dossier du projet :

```bash
python deblur.py         # reconstructions et PSNR
python figures.py        # figures du rapport
python cvxpy_deblur.py   # comparaison avec CVXPY
```

La comparaison avec CVXPY construit une matrice dense : elle peut prendre plusieurs minutes et demander beaucoup de mémoire.

## Principaux résultats

- Au pas 1/L, FISTA converge plus vite qu’ISTA.
- Au pas 1,5/L, FISTA diverge alors qu’ISTA converge.
- Sur les petites images testées, FISTA atteint une valeur de l’objectif très proche de celle de CLARABEL, en beaucoup moins de temps.
- Une meilleure valeur de l’objectif ne garantit pas un meilleur PSNR.

## Auteure

Hélène GHALEB, ENSTA Paris
