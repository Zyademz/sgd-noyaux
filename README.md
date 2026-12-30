# Apprendre une donnée à la fois : pourquoi moyenner la SGD

La descente de gradient stochastique (SGD) n'utilise qu'une donnée par étape. À pas constant, elle ne converge pas : elle oscille autour de la solution. Il suffit pourtant de **moyenner les itérés** pour retrouver une erreur en 1/n. Ce projet démontre pourquoi, jusqu'aux noyaux, et le vérifie par simulation.

📄 **[Lire le rapport (PDF)](rapport.pdf)** : preuves complètes, expériences, limites.

![Trajectoires](figures/fig1_trajectoires.png)

## Résultats

- **Le plateau de la SGD se calcule exactement.** La formule est vérifiée à moins de 2 % près, pour des pas allant de 0,01 à 1,5.
- **La moyenne converge en 1/n**, sans dépendre du conditionnement (théorème de Bach et Moulines, preuve complète dans un espace de Hilbert).
- **S'arrêter tôt, c'est régulariser.** Le gradient arrêté après t étapes a un risque au plus 4 fois celui de la régression ridge avec λ = 1/(γt). En simulation, le rapport ne dépasse pas 1,24.
- **Un seul passage avec un noyau** suit la vitesse de la KRR, avec une erreur 35 à 48 % plus grande.
- **Moyenner n'est pas toujours mieux.** Sur de vraies images, avec peu de bruit, le dernier itéré bat la moyenne après un passage. Ne moyenner que la seconde moitié corrige presque tout l'écart.

![Pas et conditionnement](figures/fig2_pas.png)

## Reproduire

```bash
pip install -r requirements.txt
python experiments.py   # figures et chiffres du rapport, environ 1 minute
pytest                  # vérifie numériquement les énoncés du rapport
```

| Fichier | Contenu |
|---|---|
| `sgd.py` | gradient, SGD, moyenne des itérés, arrêt précoce, version à noyau |
| `experiments.py` | toutes les expériences |
| `test_sgd.py` | tests |
| `results.json` | valeurs numériques obtenues |
| `rapport.tex`, `rapport.pdf` | rapport |

## Références principales

- F. Bach, E. Moulines, *Non-strongly-convex smooth stochastic approximation with convergence rate O(1/n)*, NIPS 2013, [arXiv:1306.2119](https://arxiv.org/abs/1306.2119).
- A. Dieuleveut, F. Bach, *Nonparametric stochastic approximation with large step-sizes*, Annals of Statistics 2016, [arXiv:1408.0361](https://arxiv.org/abs/1408.0361).

Ce projet prolonge [krr-random-features](https://github.com/Zyademz/krr-random-features).

---

**In English.** Constant step-size SGD for least squares: an exact formula for its plateau, a self-contained proof in a Hilbert space of the O(1/n) rate of averaged SGD (Bach and Moulines, 2013), early stopping as ridge regularisation, and single-pass kernel SGD, with experiments. The report is in French.

Zyade Mziouid, Télécom SudParis et M1 MFA (Université Paris Cité)
