"""The forward pass of the graph classifier against torch, one graph at a time with dense adjacency matrices (float64;
torch_geometric is not in the oracle group): message passing (GCN with its symmetric normalisation and edge weights, or
GIN with a two-layer network), a relu after every layer, a pooling over the graph's own nodes (sum, mean, max,
attention, top-k or DiffPool) and a two-layer head. The reference has no batching and no padding, so it checks that
running a batch as one disjoint union gives each graph what it would get alone."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__}

LAYERS = 2
HIDDEN = 4
FEATURES = 3
CLASSES = 3
CLUSTERS = 2
TOPK_RATIO = 0.5


def gcn(h: torch.Tensor, a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    loops = a + torch.eye(a.shape[0], dtype=a.dtype)
    inverse = loops.sum(1).pow(-0.5)
    return (inverse[:, None] * loops * inverse[None, :]) @ h @ w.T + b


def two_layers(h: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    w0, b0, w1, b1 = weights
    return torch.relu(h @ w0.T + b0) @ w1.T + b1


def pool(
    h: torch.Tensor, a: torch.Tensor, kind: str, weights: dict[str, list[torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """The graph's vector and the share of each node in it; for DiffPool also the assignment and the coarse graph."""
    n = h.shape[0]
    ones = torch.ones(n, dtype=h.dtype)
    if kind == "sum":
        return {"vector": h.sum(0), "weights": ones}
    if kind == "mean":
        return {"vector": h.mean(0), "weights": ones / n}
    if kind == "max":
        hit = (h == h.max(0).values).to(h.dtype)
        return {"vector": h.max(0).values, "weights": (hit / hit.sum(0).clamp(min=1)).mean(1)}
    if kind == "attention":
        w, b = weights["attention"]
        alpha = torch.softmax(h @ w[0] + b[0], 0)
        return {"vector": alpha @ h, "weights": alpha}
    if kind == "topk":
        (p,) = weights["topk"]
        score = torch.tanh(h @ p / p.norm())
        # A stable sort, so that equal scores are kept in node order, as the estimator keeps them.
        kept = torch.argsort(score, descending=True, stable=True)[: int(np.ceil(TOPK_RATIO * n))]
        shares = torch.zeros(n, dtype=h.dtype)
        shares[kept] = 1 / len(kept)
        return {"vector": (h[kept] * score[kept, None]).mean(0), "weights": shares}
    w_assign, b_assign, w_coarse, b_coarse = weights["diffpool"]
    s = torch.softmax(gcn(h, a, w_assign, b_assign), 1)
    clusters = s.T @ h
    coarse = s.T @ a @ s
    nodes = torch.relu(gcn(clusters, coarse, w_coarse, b_coarse))
    return {"vector": nodes.sum(0), "weights": ones, "assignment": s, "coarse": coarse}


def graph(n: int, g: np.random.Generator, weighted: bool) -> tuple[FloatArray, FloatArray]:
    upper = np.triu((g.random((n, n)) < 0.5).astype(np.float64), 1)
    if weighted:
        upper = upper * np.round(g.random((n, n)) + 0.5, 3)
    return upper + upper.T, np.asarray(g.normal(size=(n, FEATURES)), dtype=np.float64)


def cases() -> list[Case]:
    g = rng(6101)

    def normal(*shape: int) -> FloatArray:
        return np.asarray(g.normal(size=shape) * 0.6, dtype=np.float64)

    def pair(out: int, inp: int) -> list[FloatArray]:
        return [normal(out, inp), normal(out)]

    out: list[Case] = []
    sizes = [5, 3, 6]
    for layer in ["gcn", "gin"]:
        graphs = [graph(n, g, weighted=layer == "gcn") for n in sizes]
        convs: list[list[FloatArray]] = []
        for i in range(LAYERS):
            inp = FEATURES if i == 0 else HIDDEN
            convs.append(pair(HIDDEN, inp) + (pair(HIDDEN, HIDDEN) if layer == "gin" else []))
        head = pair(HIDDEN, HIDDEN) + pair(CLASSES, HIDDEN)
        pools: dict[str, list[FloatArray]] = {
            "attention": pair(1, HIDDEN),
            "topk": [normal(HIDDEN)],
            "diffpool": pair(CLUSTERS, HIDDEN) + pair(HIDDEN, HIDDEN),
        }
        places = max(sizes)
        stacked = np.zeros((len(sizes), places, places + 1 + FEATURES))
        for k, (a, x) in enumerate(graphs):
            n = a.shape[0]
            stacked[k, :n, :n] = a
            stacked[k, :n, places] = 1
            stacked[k, :n, places + 1 :] = x
        for kind in ["sum", "mean", "max", "attention", "topk", "diffpool"]:
            logits: list[torch.Tensor] = []
            nodes = np.zeros((len(sizes), places, HIDDEN))
            shares = np.zeros((len(sizes), places))
            assignment = np.zeros((len(sizes), places, CLUSTERS))
            coarse: list[torch.Tensor] = []
            for k, (a, x) in enumerate(graphs):
                h = to_torch(x)
                adjacency = to_torch(a)
                for weights in convs:
                    t = [to_torch(w) for w in weights]
                    if layer == "gcn":
                        h = torch.relu(gcn(h, adjacency, t[0], t[1]))
                    else:
                        loops = adjacency + torch.eye(a.shape[0], dtype=torch.float64)
                        h = torch.relu(two_layers(loops @ h, t))
                nodes[k, : a.shape[0]] = to_numpy(h)
                made = pool(h, adjacency, kind, {name: [to_torch(w) for w in ws] for name, ws in pools.items()})
                logits.append(two_layers(made["vector"], [to_torch(w) for w in head]))
                shares[k, : a.shape[0]] = to_numpy(made["weights"])
                if kind == "diffpool":
                    assignment[k, : a.shape[0]] = to_numpy(made["assignment"])
                    coarse.append(made["coarse"])
            output: dict[str, FloatArray] = {"logits": to_numpy(torch.stack(logits)), "nodes": nodes, "weights": shares}
            if kind == "diffpool":
                output["assignment"] = assignment
                output["coarse"] = to_numpy(torch.stack(coarse))
            out.append(
                case(
                    f"{layer}/{kind}",
                    "graphForward",
                    [stacked],
                    output,
                    layer=layer,
                    pooling=kind,
                    layers=LAYERS,
                    hidden=HIDDEN,
                    conv=convs,
                    head=head,
                    pool=pools.get(kind, []),
                )
            )
    return out
