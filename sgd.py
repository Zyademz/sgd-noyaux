"""Moindres carrés par descente de gradient, SGD, moyenne des itérés et noyaux.

Notations du rapport : y = <x, w*> + eps, H = E[x x'], ||x|| <= R, Var(eps) = s^2.
On suit l'écart delta_t = w_t - w* ; l'excès de risque est <delta, H delta> / 2.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


# --- Dimension finie --------------------------------------------------------

def sample_inputs(h, repeats, rng):
    """x = sqrt(h) * signes : E[x x'] = diag(h) et ||x||^2 = R^2 = sum(h) exactement."""
    return np.sqrt(h) * rng.choice([-1.0, 1.0], size=(repeats, len(h)))


def excess_risk(delta, h):
    return 0.5 * (delta**2 * h).sum(-1)


def gradient_descent_risk(h, delta0, gamma, t):
    """Excès de risque exact de la descente de gradient après t étapes."""
    t = np.asarray(t)[..., None]
    return 0.5 * (h * (1 - gamma * h) ** (2 * t) * delta0**2).sum(-1)


def run_sgd(h, delta0, gamma, n, s, repeats, rng, checkpoints=()):
    """Lance `repeats` SGD en parallèle. gamma : constante, ou fonction de t >= 1.

    Renvoie, à chaque étape de `checkpoints` (et à n), l'excès de risque moyen du
    dernier itéré w_t et de la moyenne (w_0 + ... + w_{t-1}) / t.
    """
    step = gamma if callable(gamma) else (lambda t: gamma)
    delta = np.tile(np.asarray(delta0, float), (repeats, 1))
    total = np.zeros_like(delta)
    checkpoints = sorted({*map(int, checkpoints), n})
    last, averaged = [], []
    for t in range(1, n + 1):
        total += delta
        x = sample_inputs(h, repeats, rng)
        residual = (x * delta).sum(1) - s * rng.normal(size=repeats)
        delta -= step(t) * residual[:, None] * x
        if t == checkpoints[len(last)]:
            last.append(excess_risk(delta, h).mean())
            averaged.append(excess_risk(total / t, h).mean())
    return np.array(checkpoints), np.array(last), np.array(averaged)


def plateau(gamma, s, R2):
    """Proposition 2 : excès de risque limite des itérés, quand ||x|| = R."""
    return gamma * s**2 * R2 / (2 * (2 - gamma * R2))


def averaged_bound(h, delta0, gamma, n, s):
    """Théorème 1 : borne sur l'excès de risque de la moyenne des n premiers itérés."""
    R2 = h.sum()
    D = ((1 - (1 - gamma * h) ** n) ** 2).sum()
    return (s * np.sqrt(D) / (1 - np.sqrt(gamma * R2))
            + np.linalg.norm(delta0) / np.sqrt(gamma)) ** 2 / (2 * n)


# --- Arrêt précoce et ridge -------------------------------------------------

def ridge_filter(mu, lam):
    return mu / (mu + lam)


def early_stopping_filter(mu, gamma, t):
    return 1 - (1 - gamma * mu) ** t


def fixed_design_risk(filt, coordinates, s):
    """Risque moyen de y -> filt * y dans la base propre de K / n (points fixés)."""
    n = len(coordinates)
    return ((1 - filt) ** 2 * coordinates**2).sum() / n + s**2 * (filt**2).sum() / n


# --- Noyaux -----------------------------------------------------------------

def gaussian_gram(X, Z, sigma):
    sq = (X**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * X @ Z.T
    return np.exp(-np.maximum(sq, 0.0) / (2 * sigma**2))


def kernel_ridge(K, y, lam):
    A = K.copy()
    A[np.diag_indices(len(K))] += len(K) * lam
    return cho_solve(cho_factor(A, lower=True), y)


def kernel_sgd(K, y, gamma, order=None):
    """SGD dans le RKHS : f <- f - gamma (f(x_i) - y_i) k(x_i, .), depuis f = 0.

    Un passage dans l'ordre `order` (par défaut 0, 1, ...). Renvoie les
    coefficients du dernier itéré et de la moyenne f_0, ..., f_{T-1}.
    """
    order = np.arange(len(y)) if order is None else np.asarray(order)
    T = len(order)
    alpha, averaged = np.zeros(len(y)), np.zeros(len(y))
    for t, i in enumerate(order, start=1):
        update = -gamma * (K[i] @ alpha - y[i])
        alpha[i] += update
        # Cette mise à jour est présente dans f_t, ..., f_{T-1}.
        averaged[i] += update * (T - t) / T
    return alpha, averaged
