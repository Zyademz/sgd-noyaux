"""Vérifications numériques des énoncés du rapport."""

import numpy as np

from sgd import (
    averaged_bound,
    early_stopping_filter,
    excess_risk,
    fixed_design_risk,
    gaussian_gram,
    gradient_descent_risk,
    kernel_ridge,
    kernel_sgd,
    plateau,
    ridge_filter,
    run_sgd,
    sample_inputs,
)

H = 1.0 / np.arange(1, 11)
H = H / H.sum()
DELTA0 = np.ones(10)


def test_inputs_have_the_right_covariance_and_norm():
    x = sample_inputs(H, 200_000, np.random.default_rng(0))
    assert np.allclose((x**2).sum(1), 1.0)
    assert np.abs(x.T @ x / len(x) - np.diag(H)).max() < 0.005


def test_gradient_descent():
    """Proposition 1 : formule exacte, et les deux bornes."""
    gamma, w = 1.0, DELTA0.copy()
    for _ in range(50):
        w = w - gamma * H * w
    assert np.isclose(excess_risk(w, H), gradient_descent_risk(H, DELTA0, gamma, 50))
    t = np.arange(1, 5000)
    risk = gradient_descent_risk(H, DELTA0, gamma, t)
    assert np.all(risk <= (DELTA0**2).sum() / (4 * np.e * gamma * t))
    assert np.all(risk <= (1 - gamma * H.min()) ** (2 * t) * excess_risk(DELTA0, H) + 1e-15)


def test_one_step_identity():
    """Identité (3) : elle est exacte quand ||x|| = R."""
    rng, gamma, s = np.random.default_rng(1), 0.7, 0.5
    x = sample_inputs(H, 1_000_000, rng)
    delta = rng.normal(size=10)
    new = delta - gamma * ((x @ delta) - s * rng.normal(size=len(x)))[:, None] * x
    exact = (delta**2).sum() - gamma * (2 - gamma) * (delta**2 * H).sum() + gamma**2 * s**2
    assert np.isclose((new**2).sum(1).mean(), exact, rtol=2e-3)


def test_plateau():
    """Proposition 2 : le risque moyen des itérés tend vers une valeur explicite."""
    s, rng = 0.5, np.random.default_rng(2)
    for gamma in (0.2, 0.8):
        _, last, _ = run_sgd(H, DELTA0, gamma, 6000, s, 200, rng, range(2000, 6001, 10))
        assert np.isclose(last.mean(), plateau(gamma, s, 1.0), rtol=0.05)


def test_averaging_bound():
    """Théorème 1, pour plusieurs pas, tailles et niveaux de bruit."""
    rng = np.random.default_rng(3)
    for gamma in (0.05, 0.25, 0.6):
        for s in (0.0, 0.5, 2.0):
            n, _, averaged = run_sgd(H, DELTA0, gamma, 3000, s, 100, rng, (10, 100, 1000))
            for k, risk in zip(n, averaged):
                assert risk <= averaged_bound(H, DELTA0, gamma, k, s)


def test_noise_covariance_bound():
    """Lemme 1 : la récurrence à matrice fixe garde une covariance <= gamma s^2 I."""
    gamma, C = 0.8, np.zeros(10)
    for _ in range(10_000):
        C = (1 - gamma * H) ** 2 * C + gamma**2 * H
        assert np.all(C <= gamma)


def test_effective_dimension_bound():
    """D_n <= min(d, 2 N(1 / (gamma n)))."""
    for h in (H, 0.5 ** np.arange(1, 40)):
        for gamma in (0.01, 0.5):
            for n in (1, 10, 1000):
                D = (early_stopping_filter(h, gamma, n) ** 2).sum()
                assert D <= min(len(h), 2 * ridge_filter(h, 1 / (gamma * n)).sum())


def test_filters_are_equivalent():
    """Proposition 3 : ridge <= arrêt précoce <= 2 ridge, avec lambda = 1 / (gamma t)."""
    mu = np.linspace(1e-9, 1, 20_001)
    for gamma in (0.1, 1.0):
        for t in (1, 2, 5, 100, 10_000):
            r = ridge_filter(mu, 1 / (gamma * t))
            e = early_stopping_filter(mu, gamma, t)
            assert np.all(r <= e + 1e-12) and np.all(e <= 2 * r + 1e-12)


def test_early_stopping_risk():
    """Risque de l'arrêt précoce <= 4 fois celui du ridge, et formule du filtre."""
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, size=(80, 3))
    K, y = gaussian_gram(X, X, 1.0), rng.normal(size=80)
    mu, U = np.linalg.eigh(K / 80)
    mu = np.maximum(mu, 0)
    fitted = np.zeros(80)
    for _ in range(30):
        fitted = fitted - K @ (fitted - y) / 80
    assert np.allclose(fitted, U @ (early_stopping_filter(mu, 1.0, 30) * (U.T @ y)))
    assert np.allclose(K @ kernel_ridge(K, y, 1 / 30), U @ (ridge_filter(mu, 1 / 30) * (U.T @ y)))
    for t in (1, 10, 100, 10_000):
        for s in (0.1, 3.0):
            early = fixed_design_risk(early_stopping_filter(mu, 1.0, t), U.T @ y, s)
            assert early <= 4 * fixed_design_risk(ridge_filter(mu, 1 / t), U.T @ y, s)


def test_kernel_sgd_is_sgd():
    """Avec le noyau linéaire, on retrouve la SGD ordinaire et sa moyenne."""
    rng = np.random.default_rng(5)
    X = sample_inputs(H, 60, rng)
    y = X @ np.ones(10) + 0.1 * rng.normal(size=60)
    order = rng.integers(60, size=150)
    alpha, averaged = kernel_sgd(X @ X.T, y, 0.4, order)
    w, total = np.zeros(10), np.zeros(10)
    for i in order:
        total += w
        w = w - 0.4 * (X[i] @ w - y[i]) * X[i]
    assert np.allclose(X.T @ alpha, w)
    assert np.allclose(X.T @ averaged, total / 150)


def test_tail_average_formula():
    """Moyenne de la seconde moitié = 2 * moyenne totale - moyenne de la première."""
    rng = np.random.default_rng(6)
    X = sample_inputs(H, 40, rng)
    y = X @ np.ones(10)
    order = rng.integers(40, size=100)
    K = X @ X.T
    iterates, w = [], np.zeros(10)
    for i in order:
        iterates.append(w)
        w = w - 0.4 * (X[i] @ w - y[i]) * X[i]
    tail = 2 * kernel_sgd(K, y, 0.4, order)[1] - kernel_sgd(K, y, 0.4, order[:50])[1]
    assert np.allclose(X.T @ tail, np.mean(iterates[50:], axis=0))
