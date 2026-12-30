"""Reproduit toutes les figures et tous les chiffres du rapport.

    python experiments.py              # tout
    python experiments.py kernel       # seulement certaines expériences

Écrit les figures dans figures/ et les valeurs dans results.json.
"""

import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator
from sklearn.datasets import load_digits

from sgd import (
    averaged_bound,
    early_stopping_filter,
    fixed_design_risk,
    gaussian_gram,
    gradient_descent_risk,
    kernel_ridge,
    kernel_sgd,
    plateau,
    ridge_filter,
    run_sgd,
)

BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#9b5de5"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#ececec", "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def spectrum(d, condition):
    """Valeurs propres géométriques, de conditionnement donné et de somme 1 (R = 1)."""
    h = condition ** (-np.arange(d) / (d - 1))
    return h / h.sum()


def exp_paths(d=20, condition=50.0, n=100_000, s=0.5, repeats=100):
    """Figure 1 : gradient exact, SGD à pas constant, et moyenne des itérés."""
    h, delta0 = spectrum(d, condition), np.ones(d) / np.sqrt(d)
    ts = np.unique(np.geomspace(1, n, 60).astype(int))
    rng = np.random.default_rng(0)
    _, big, averaged = run_sgd(h, delta0, 0.5, n, s, repeats, rng, ts)
    _, small, _ = run_sgd(h, delta0, 0.02, n, s, repeats, rng, ts)
    gd = gradient_descent_risk(h, delta0, 1.0, ts)
    bound = np.array([averaged_bound(h, delta0, 0.5, t, s) for t in ts])
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.loglog(ts, big, color=ORANGE, label=r"SGD, $\gamma$ = 0,5")
    ax.loglog(ts, small, color=PURPLE, label=r"SGD, $\gamma$ = 0,02")
    ax.loglog(ts, averaged, color=BLUE, label=r"Moyenne des itérés, $\gamma$ = 0,5")
    ax.loglog(ts, bound, color=BLUE, lw=1.2, ls="--", label="Borne du théorème 1")
    ax.loglog(ts, gd, color=AQUA, label="Gradient exact (sans bruit)")
    ax.set_ylim(1e-6, 30)
    ax.set_xlabel("Nombre d'étapes t")
    ax.set_ylabel("Excès de risque")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig1_trajectoires")
    tail = ts >= 1000
    return {"n": n, "s": s, "last_0.5": float(big[-10:].mean()), "plateau_0.5": plateau(0.5, s, 1),
            "last_0.02": float(small[-10:].mean()), "plateau_0.02": plateau(0.02, s, 1),
            "averaged_final": float(averaged[-1]), "bound_final": float(bound[-1]),
            "optimal_order_s2d_2n": s**2 * d / (2 * n), "slope_averaged": slope(ts[tail], averaged[tail])}


def exp_steps(d=20, n=10_000, s=0.5, repeats=200):
    """Figure 2 : plateau selon le pas, et effet du conditionnement."""
    gammas = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5])
    h, delta0 = spectrum(d, 10.0), np.ones(d) / np.sqrt(d)
    rng = np.random.default_rng(0)
    measured = []
    for g in gammas:
        # Assez d'étapes pour oublier le point de départ, même avec un petit pas.
        steps = int(max(n, 10 / (g * h.min())))
        measured.append(run_sgd(h, delta0, g, steps, s, repeats, rng,
                                np.linspace(steps // 2, steps, 100))[1].mean())
    conditions = np.array([1.0, 10.0, 100.0, 1e3, 1e4])
    averaged, decreasing, bounds = [], [], []
    for c in conditions:
        h = spectrum(d, c)
        averaged.append(run_sgd(h, delta0, 0.25, n, s, repeats, rng)[2][-1])
        bounds.append(averaged_bound(h, delta0, 0.25, n, s))
        # Pas décroissant classique 1 / (mu t), plafonné à 1/2 pour rester stable.
        mu = h.min()
        decreasing.append(run_sgd(h, delta0, lambda t: min(0.5, 1 / (mu * t)), n, s, repeats,
                                  rng)[1][-1])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    grid = np.geomspace(0.008, 1.6, 200)
    axes[0].loglog(grid, plateau(grid, s, 1), color=ORANGE, label="Formule de la proposition 2")
    axes[0].loglog(gammas, measured, "o", color=INK, ms=6, label="Simulation")
    axes[0].set_title("Plateau de la SGD")
    axes[0].set_xlabel(r"Pas $\gamma$")
    axes[0].set_ylabel("Excès de risque")
    axes[0].xaxis.set_major_formatter(COMMA)
    axes[1].loglog(conditions, decreasing, "-s", color=ORANGE, ms=5, label=r"Pas $1/(\mu t)$, dernier itéré")
    axes[1].loglog(conditions, averaged, "-o", color=BLUE, ms=5, label="Pas constant, moyenne")
    axes[1].loglog(conditions, bounds, color=BLUE, lw=1.2, ls="--", label="Borne du théorème 1")
    axes[1].set_title(f"Après {n} étapes")
    axes[1].set_xlabel(r"Conditionnement $L/\mu$")
    for ax in axes:
        ax.legend(fontsize=9)
    save(fig, "fig2_pas")
    return {"gamma": gammas.tolist(), "measured": np.array(measured).tolist(),
            "formula": plateau(gammas, s, 1).tolist(), "condition": conditions.tolist(),
            "averaged": np.array(averaged).tolist(), "bound": np.array(bounds).tolist(),
            "decreasing": np.array(decreasing).tolist()}


# Même cible que dans le projet krr-random-features : f* = sum_j c_j k(z_j, .) est
# dans le RKHS du noyau gaussien (sigma = 1), et la variance de f*(X) vaut environ 1.
_rng = np.random.default_rng(2026)
CENTERS = _rng.uniform(-1, 1, size=(10, 5))
COEFS = _rng.normal(size=10)
COEFS = 2.2 * (COEFS - COEFS.mean())


def make_data(n, seed, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 5))
    f = gaussian_gram(X, CENTERS, 1.0) @ COEFS
    return X, f, f + noise * rng.normal(size=n)


def exp_early_stopping(n=500, s=0.1, gamma=1.0):
    """Figure 3 : arrêter tôt revient à régulariser."""
    X, f, _ = make_data(n, 0)
    mu, U = np.linalg.eigh(gaussian_gram(X, X, 1.0) / n)
    mu, coordinates = np.maximum(mu, 0), U.T @ f
    ts = np.unique(np.geomspace(1, 1e8, 400).astype(int))
    early = np.array([fixed_design_risk(early_stopping_filter(mu, gamma, t), coordinates, s) for t in ts])
    ridge = np.array([fixed_design_risk(ridge_filter(mu, 1 / (gamma * t)), coordinates, s) for t in ts])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    grid = np.geomspace(1e-5, 1, 400)
    axes[0].semilogx(grid, early_stopping_filter(grid, gamma, 1000), color=BLUE, label="Arrêt à t = 1000")
    axes[0].semilogx(grid, ridge_filter(grid, 1e-3), color=ORANGE, label=r"Ridge, $\lambda$ = 1/1000")
    axes[0].set_xlabel(r"Valeur propre $\mu$")
    axes[0].set_title("Part conservée de chaque direction")
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[1].loglog(ts, early, color=BLUE, label="Gradient arrêté à t")
    axes[1].loglog(ts, ridge, color=ORANGE, label=r"Ridge, $\lambda = 1/(\gamma t)$")
    axes[1].set_xlabel("Nombre d'étapes t")
    axes[1].set_title("Risque exact (points fixés)")
    for ax in axes:
        ax.legend(fontsize=9)
    save(fig, "fig3_arret_precoce")
    ratio = early / ridge
    return {"n": n, "max_ratio": float(ratio.max()), "min_ratio": float(ratio.min()),
            "best_early": float(early.min()), "t_early": int(ts[early.argmin()]),
            "best_ridge": float(ridge.min()), "t_ridge": int(ts[ridge.argmin()])}


def exp_kernel(ns=(250, 500, 1000, 2000, 4000), repeats=5):
    """Figure 4 : un seul passage de SGD moyennée contre KRR, lambda = 1 / (gamma n)."""
    X_test, f_test, _ = make_data(3000, 10_000)
    rules = {"1/sqrt(n)": lambda n: n**-0.5, "1/2": lambda n: 0.5}
    out = {f"{method} {rule}": [] for rule in rules for method in ("sgd", "krr")}
    for n in ns:
        acc = {k: [] for k in out}
        for seed in range(repeats):
            X, _, y = make_data(n, seed)
            K, K_test = gaussian_gram(X, X, 1.0), gaussian_gram(X_test, X, 1.0)
            for rule, gamma in rules.items():
                _, averaged = kernel_sgd(K, y, gamma(n))
                ridge = kernel_ridge(K, y, 1 / (gamma(n) * n))
                acc[f"sgd {rule}"].append(np.mean((K_test @ averaged - f_test) ** 2))
                acc[f"krr {rule}"].append(np.mean((K_test @ ridge - f_test) ** 2))
        for k in out:
            out[k].append(float(np.mean(acc[k])))
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    for rule, name, sgd_color, krr_color in (("1/sqrt(n)", r"$\gamma = 1/\sqrt{n}$", BLUE, ORANGE),
                                             ("1/2", r"$\gamma = 1/2$", AQUA, PURPLE)):
        ax.loglog(ns, out[f"sgd {rule}"], "-o", color=sgd_color, ms=5, label=f"SGD moyennée, {name}")
        ax.loglog(ns, out[f"krr {rule}"], "--s", color=krr_color, ms=5,
                  label=r"KRR, $\lambda = 1/(\gamma n)$, " + name)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Nombre de données n (vues une seule fois)")
    ax.set_ylabel("Excès de risque")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig4_noyaux")
    return {"n": list(ns), "risk": out, "slope": {k: slope(ns, v) for k, v in out.items()}}


def exp_digits(n=1200, passes=(1, 2, 5, 10, 20, 50), repeats=10, gamma=0.5):
    """Figure 5 : reconnaître si un chiffre manuscrit est pair ou impair."""
    data, labels = load_digits(return_X_y=True)
    target = np.where(labels % 2 == 0, 1.0, -1.0)
    lams = np.logspace(-7, -1, 13)
    errors = {"last": [], "averaged": [], "tail": [], "ridge": []}
    for seed in range(repeats):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(data))
        train, test = order[:n], order[n:]
        X, y = data[train], target[train]
        sq = -2 * np.log(gaussian_gram(X[:300], X[:300], 100.0)) * 100.0**2
        sigma = np.sqrt(np.median(sq[np.triu_indices(300, 1)])) / 2
        K, K_test = gaussian_gram(X, X, sigma), gaussian_gram(data[test], X, sigma)

        def error(alpha):
            return float(np.mean(np.sign(K_test @ alpha) != target[test]))

        stream = np.concatenate([rng.permutation(n) for _ in range(max(passes))])
        results = [kernel_sgd(K, y, gamma, stream[: p * n]) for p in passes]
        errors["last"].append([error(a) for a, _ in results])
        errors["averaged"].append([error(a) for _, a in results])
        # Moyenne de la seconde moitié : 2 * (moyenne totale) - (moyenne de la première).
        halves = [kernel_sgd(K, y, gamma, stream[: p * n // 2])[1] for p in passes]
        errors["tail"].append([error(2 * a - b) for (_, a), b in zip(results, halves)])
        # lambda choisi par validation croisée à 5 blocs, sans regarder le test.
        folds = np.array_split(rng.permutation(n), 5)
        scores = []
        for lam in lams:
            wrong = 0
            for fold in folds:
                rest = np.setdiff1d(np.arange(n), fold)
                a = kernel_ridge(K[np.ix_(rest, rest)], y[rest], lam)
                wrong += np.sum(np.sign(K[np.ix_(fold, rest)] @ a) != y[fold])
            scores.append(wrong)
        errors["ridge"].append(error(kernel_ridge(K, y, lams[int(np.argmin(scores))])))
    mean = {k: 100 * np.mean(v, axis=0) for k, v in errors.items()}
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.plot(passes, mean["averaged"], "-o", color=BLUE, ms=5, label="SGD, moyenne de tous les itérés")
    ax.plot(passes, mean["tail"], "-^", color=PURPLE, ms=5, label="SGD, moyenne de la seconde moitié")
    ax.plot(passes, mean["last"], "-s", color=AQUA, ms=5, label="SGD, dernier itéré")
    ax.axhline(mean["ridge"], color=ORANGE, label="KRR (validation croisée)")
    ax.set_xscale("log")
    ax.set_xticks(passes, [str(p) for p in passes])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Nombre de passages sur les données")
    ax.set_ylabel("Erreur de test (%)")
    ax.legend()
    save(fig, "fig5_chiffres")
    return {"n": n, "passes": list(passes), "averaged": mean["averaged"].tolist(),
            "last": mean["last"].tolist(), "tail": mean["tail"].tolist(), "ridge": float(mean["ridge"]),
            "std_ridge": float(100 * np.std(errors["ridge"], ddof=1))}


EXPERIMENTS = {"paths": exp_paths, "steps": exp_steps, "early_stopping": exp_early_stopping,
               "kernel": exp_kernel, "digits": exp_digits}

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    results = {}
    if os.path.exists("results.json"):
        with open("results.json") as f:
            results = json.load(f)
    for name in sys.argv[1:] or EXPERIMENTS:
        start = time.perf_counter()
        results[name] = EXPERIMENTS[name]()
        print(f"{name} : terminé en {time.perf_counter() - start:.0f} s", flush=True)
        with open("results.json", "w") as f:
            json.dump(results, f, indent=2)
