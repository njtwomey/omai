"""Friedman's regularised discriminant analysis from its definition, in numpy: each class's scatter is mixed with the
pooled scatter and divided by the same mix of their counts, then shrunk towards a scaled identity or its own diagonal,
and rows are scored by the Gaussian log posterior. With a diagonal target taken all the way the posterior is that of
sklearn's GaussianNB without variance smoothing."""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.naive_bayes import GaussianNB

REFERENCE: dict[str, str] = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}


def _posterior(x: FloatArray, y: FloatArray, q: FloatArray, mix: float, gamma: float, diagonal: bool) -> FloatArray:
    classes = np.unique(y)
    d = x.shape[1]
    total = np.zeros((d, d))
    scatters: list[FloatArray] = []
    for c in classes:
        rows = x[y == c] - x[y == c].mean(axis=0)
        scatters.append(np.asarray(rows.T @ rows, dtype=np.float64))
        total += scatters[-1]
    scores = np.zeros((q.shape[0], classes.size))
    for k, c in enumerate(classes):
        members = x[y == c]
        n_k = members.shape[0]
        cov = (mix * scatters[k] + (1 - mix) * total) / (mix * n_k + (1 - mix) * x.shape[0])
        target = np.diag(np.diag(cov)) if diagonal else np.eye(d) * np.trace(cov) / d
        cov = (1 - gamma) * cov + gamma * target
        delta = q - members.mean(axis=0)
        distance = np.sum(delta * np.linalg.solve(cov, delta.T).T, axis=1)
        _, logdet = np.linalg.slogdet(cov)
        scores[:, k] = np.log(n_k / x.shape[0]) - 0.5 * (distance + logdet)
    scores -= scores.max(axis=1, keepdims=True)
    proba = np.exp(scores)
    return np.asarray(proba / proba.sum(axis=1, keepdims=True), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(6151)
    d = 3
    xs: list[FloatArray] = []
    ys: list[FloatArray] = []
    for c, n in enumerate([30, 8, 17]):
        mix = g.normal(size=(d, d)) * 0.6 + np.eye(d)
        xs.append(np.asarray(g.normal(size=(n, d)) @ mix + g.normal(size=d) * 1.5, dtype=np.float64))
        ys.append(np.full(n, float(c)))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    q = np.vstack([g.normal(size=(7, d)) * 1.5, x[:3] + 0.05])
    out: list[Case] = []
    for mix, gamma, diagonal in [(0.3, 0.0, False), (0.8, 0.4, False), (0.0, 0.0, False), (0.5, 0.7, True)]:
        output = {"proba": _posterior(x, y, q, mix, gamma, diagonal)}
        name = f"scatter/{mix}-{gamma}-{'diagonal' if diagonal else 'identity'}"
        out.append(case(name, "rda", [x, y, q], output, mix=mix, gamma=gamma, diagonal=diagonal))
    naive = GaussianNB(var_smoothing=0.0).fit(x, y)
    out.append(case("naive-bayes", "naive", [x, y, q], {"proba": naive.predict_proba(q)}))
    return out
