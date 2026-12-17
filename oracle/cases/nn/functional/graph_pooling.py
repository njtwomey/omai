"""Attention pooling and DiffPool against torch, one graph at a time (float64; torch_geometric is not in the oracle
group). DiffPool's coarse features, adjacency, assignment and entropy are the dense_diff_pool formulas of the paper;
its link loss is each graph's Frobenius norm of A - S S^T divided by the number of nodes, averaged over the graphs."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__}

SIZES = [4, 3]
FEATURES = 3
CLUSTERS = 2


def cases() -> list[Case]:
    g = rng(6102)

    def normal(*shape: int) -> FloatArray:
        return np.asarray(g.normal(size=shape), dtype=np.float64)

    features = [normal(n, FEATURES) for n in SIZES]
    scores = [normal(n, CLUSTERS) for n in SIZES]
    adjacencies: list[FloatArray] = []
    for n in SIZES:
        upper = np.triu((g.random((n, n)) < 0.6).astype(np.float64), 1)
        adjacencies.append(upper + upper.T)
    gates = [normal(n) for n in SIZES]

    places = max(SIZES)
    x = np.zeros((len(SIZES), places, FEATURES))
    a = np.zeros((len(SIZES), places, places))
    s = np.zeros((len(SIZES), places, CLUSTERS))
    present = np.zeros((len(SIZES), places))
    for k, n in enumerate(SIZES):
        x[k, :n] = features[k]
        a[k, :n, :n] = adjacencies[k]
        s[k, :n] = scores[k]
        present[k, :n] = 1

    assignment = np.zeros_like(s)
    coarse_x: list[torch.Tensor] = []
    coarse_a: list[torch.Tensor] = []
    links: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    for k, n in enumerate(SIZES):
        share = torch.softmax(to_torch(scores[k]), 1)
        adjacency = to_torch(adjacencies[k])
        assignment[k, :n] = to_numpy(share)
        coarse_x.append(share.T @ to_torch(features[k]))
        coarse_a.append(share.T @ adjacency @ share)
        links.append(torch.linalg.matrix_norm(adjacency - share @ share.T) / n)
        entropies.append(-(share * share.log()).sum(1))
    out: list[Case] = [
        case(
            "diffPool/padded-batch",
            "diffPool",
            [x, a, s, present],
            {
                "x": to_numpy(torch.stack(coarse_x)),
                "adjacency": to_numpy(torch.stack(coarse_a)),
                "assignment": assignment,
                "linkLoss": float(torch.stack(links).mean()),
                "entropyLoss": float(torch.cat(entropies).mean()),
            },
        )
    ]

    pooled: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for k in range(len(SIZES)):
        alpha = torch.softmax(to_torch(gates[k]), 0)
        weights.append(alpha)
        pooled.append(alpha @ to_torch(features[k]))
    batch = np.repeat(np.arange(len(SIZES), dtype=np.int32), SIZES)
    out.append(
        case(
            "attentionPool/two-graphs",
            "attentionPool",
            [np.concatenate(features), np.concatenate(gates), batch],
            {"x": to_numpy(torch.stack(pooled)), "weights": to_numpy(torch.cat(weights))},
        )
    )
    return out
