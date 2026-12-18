"""Recommenders against closed forms and scikit-learn.

EASE (Steck's closed form), SLIM (one non-negative elastic net per item, scikit-learn's `ElasticNet(positive=True)`),
user-based nearest neighbours (cosine, shrunk, numpy), SVD++ (the stochastic gradient updates of Surprise's `SVDpp`,
restated in numpy with fixed starting factors) and LightGCN (propagation over the user-item graph and the BPR loss,
numpy).
"""

import numpy as np
import sklearn
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from sklearn.linear_model import ElasticNet

REFERENCE: dict[str, str] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}


def taken_matrix(g: np.random.Generator, users: int, items: int, rate: float) -> FloatArray:
    """A binary user by item matrix in which every user and every item has at least one entry."""
    x = (g.uniform(size=(users, items)) < rate).astype(np.float64)
    for item in range(items):
        x[item % users, item] = 1.0
    for user in range(users):
        x[user, user % items] = 1.0
    return x


def rows_of(x: FloatArray) -> FloatArray:
    """The rows [user, item] of the ones of a matrix."""
    users, items = np.nonzero(x)
    return np.stack([users, items], axis=1).astype(np.float64)


def ease(x: FloatArray, lam: float) -> FloatArray:
    """Steck (2019), Algorithm 1: B = I - P diagMat(1 / diag(P)) with P = (X'X + lambda I)^-1, zero diagonal."""
    p = np.linalg.inv(x.T @ x + lam * np.eye(x.shape[1]))
    b = -p / np.diag(p)[None, :]
    np.fill_diagonal(b, 0.0)
    return b


def slim(x: FloatArray, l1: float, l2: float) -> FloatArray:
    """One elastic net per item on the other items, non-negative: sklearn's scaling is 1 / (2 n) on the squares."""
    users, items = x.shape
    w = np.zeros((items, items))
    for j in range(items):
        design = x.copy()
        design[:, j] = 0.0
        model = ElasticNet(
            alpha=(l1 + l2) / users,
            l1_ratio=l1 / (l1 + l2),
            positive=True,
            fit_intercept=False,
            tol=1e-13,
            max_iter=50000,
        ).fit(design, x[:, j])
        w[:, j] = model.coef_
    return w


def user_neighbours(x: FloatArray, k: int, shrinkage: float) -> tuple[FloatArray, FloatArray]:
    """The k most similar users of each user: shrunk cosine of the rows c / (c + shrinkage), ties to the lower index."""
    users = x.shape[0]
    shared = x @ x.T
    norms = np.sum(x * x, axis=1)
    near = np.zeros((users, k))
    alike = np.zeros((users, k))
    for u in range(users):
        scored: list[tuple[float, int]] = []
        for v in range(users):
            if v == u or shared[u, v] == 0:
                continue
            c = shared[u, v]
            s = (shared[u, v] / np.sqrt(norms[v] * norms[u])) * (c / (c + shrinkage))
            scored.append((float(s), v))
        scored.sort(key=lambda t: (-t[0], t[1]))
        for place, (s, v) in enumerate(scored[:k]):
            near[u, place] = v
            alike[u, place] = s
    return near, alike


def svdpp(
    rows: FloatArray,
    cols: FloatArray,
    values: FloatArray,
    u0: FloatArray,
    v0: FloatArray,
    y0: FloatArray,
    lr: float,
    reg: float,
    epochs: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Surprise's SVDpp.fit, entry by entry in the given order, with one rate and one penalty for everything."""
    pu, qi, yj = u0.copy(), v0.copy(), y0.copy()
    users, rank = pu.shape
    bu = np.zeros(users)
    bi = np.zeros(qi.shape[0])
    mean = float(np.mean(values))
    seen: list[list[int]] = [[] for _ in range(users)]
    for r, c in zip(rows.astype(int), cols.astype(int), strict=True):
        if c not in seen[r]:
            seen[r].append(int(c))
    for _ in range(epochs):
        for r, c, rating in zip(rows.astype(int), cols.astype(int), values, strict=True):
            implicit = seen[r]
            root = np.sqrt(len(implicit))
            u_impl = np.sum(yj[implicit], axis=0) / root
            dot = float(np.dot(qi[c], pu[r] + u_impl))
            err = float(rating) - (mean + bu[r] + bi[c] + dot)
            bu[r] += lr * (err - reg * bu[r])
            bi[c] += lr * (err - reg * bi[c])
            for f in range(rank):
                puf = pu[r, f]
                qif = qi[c, f]
                pu[r, f] += lr * (err * qif - reg * puf)
                qi[c, f] += lr * (err * (puf + u_impl[f]) - reg * qif)
                for j in implicit:
                    yj[j, f] += lr * (err * qif / root - reg * yj[j, f])
    return pu, qi, yj, bu, bi, mean


def light_gcn_layers(e0: FloatArray, x: FloatArray, layers: int) -> FloatArray:
    """The vectors of every node after each layer, smoothed by D^-1/2 A D^-1/2 of the bipartite graph."""
    users, items = x.shape
    a = np.zeros((users + items, users + items))
    a[:users, users:] = x
    a[users:, :users] = x.T
    degree = a.sum(axis=1)
    scale = np.where(degree > 0, 1.0 / np.sqrt(np.where(degree > 0, degree, 1.0)), 0.0)
    norm = scale[:, None] * a * scale[None, :]
    stack = [e0]
    for _ in range(layers):
        stack.append(norm @ stack[-1])
    return np.stack(stack)


def cases() -> list[Case]:
    g = rng(5150)
    out: list[Case] = []
    x = taken_matrix(g, 30, 12, 0.3)
    rows = rows_of(x)
    for lam in [1.0, 20.0, 300.0]:
        b = ease(x, lam)
        out.append(
            case(
                f"ease/{lam:g}",
                "ease",
                [rows],
                {"weights": b, "scores": x @ b},
                rtol=1e-9,
                atol=1e-10,
                lam=lam,
            )
        )
    for l1, l2 in [(0.5, 5.0), (2.0, 1.0), (0.1, 10.0)]:
        w = slim(x, l1, l2)
        out.append(
            case(
                f"slim/{l1:g}/{l2:g}",
                "slim",
                [rows],
                {"weights": w, "scores": x @ w},
                rtol=1e-6,
                atol=1e-7,
                l1=l1,
                l2=l2,
            )
        )
    for k, shrinkage in [(5, 0.0), (8, 3.0), (29, 10.0)]:
        near, alike = user_neighbours(x, k, shrinkage)
        scores = np.stack([alike[u] @ x[near[u].astype(int)] for u in range(x.shape[0])])
        out.append(
            case(
                f"user-knn/{k}/{shrinkage:g}",
                "userKnn",
                [rows],
                {"similarities": alike, "scores": scores},
                rtol=1e-10,
                atol=1e-11,
                k=k,
                shrinkage=shrinkage,
            )
        )
    users, items, rank = 10, 8, 3
    observed = np.zeros((users, items), dtype=bool)
    for user in range(users):
        observed[user, user % items] = True
    for item in range(items):
        observed[item % users, item] = True
    observed |= g.uniform(size=(users, items)) < 0.25
    at_user, at_item = np.nonzero(observed)
    ratings = g.integers(1, 6, size=len(at_user)).astype(np.float64)
    u0 = 0.1 * g.normal(size=(users, rank))
    v0 = 0.1 * g.normal(size=(items, rank))
    y0 = 0.1 * g.normal(size=(items, rank))
    for lr, reg, epochs in [(0.007, 0.02, 3), (0.02, 0.05, 10)]:
        pu, qi, yj, bu, bi, mean = svdpp(
            at_user.astype(np.float64), at_item.astype(np.float64), ratings, u0, v0, y0, lr, reg, epochs
        )
        out.append(
            case(
                f"svdpp/{lr:g}/{epochs}",
                "svdpp",
                [at_user.astype(np.float64), at_item.astype(np.float64), ratings, u0, v0, y0],
                {"userFactors": pu, "itemFactors": qi, "implicitFactors": yj, "userBias": bu, "itemBias": bi},
                rtol=1e-9,
                atol=1e-11,
                lr=lr,
                reg=reg,
                epochs=epochs,
                mean=mean,
            )
        )
    graph = taken_matrix(g, 12, 9, 0.3)
    e0 = 0.5 * g.normal(size=(21, 4))
    for layers in [0, 1, 3]:
        stack = light_gcn_layers(e0, graph, layers)
        final = stack.mean(axis=0)
        batch = 15
        u = g.integers(0, 12, size=batch)
        i = np.array([int(g.choice(np.nonzero(graph[a])[0])) for a in u])
        j = np.array([int(g.choice(np.nonzero(graph[a] == 0)[0])) for a in u])
        positive = np.sum(final[u] * final[12 + i], axis=1)
        negative = np.sum(final[u] * final[12 + j], axis=1)
        lam = 0.01
        reg = lam * (np.sum(e0[u] ** 2) + np.sum(e0[12 + i] ** 2) + np.sum(e0[12 + j] ** 2)) / (2 * batch)
        loss = float(np.mean(np.logaddexp(0.0, -(positive - negative)))) + reg
        out.append(
            case(
                f"light-gcn/{layers}",
                "lightGcn",
                [rows_of(graph), e0, u.astype(np.float64), i.astype(np.float64), j.astype(np.float64)],
                {"layers": stack, "positive": positive, "negative": negative, "loss": np.array(loss)},
                rtol=1e-10,
                atol=1e-12,
                layers=layers,
                lam=lam,
                users=12,
                items=9,
            )
        )
    return out
