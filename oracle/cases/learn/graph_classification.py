"""The forward pass of the graph classifier against torch, one graph at a time with dense adjacency matrices (float64;
torch_geometric is not in the oracle group): message passing (GCN with its symmetric normalisation and edge weights, or
GIN with a two-layer network), a relu after every layer, a pooling over the graph's own nodes and a two-layer head. The
reference has no batching and no padding, so it checks that running a batch as one disjoint union gives each graph what
it would get alone."""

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


def gcn(h: torch.Tensor, a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    loops = a + torch.eye(a.shape[0], dtype=a.dtype)
    inverse = loops.sum(1).pow(-0.5)
    return (inverse[:, None] * loops * inverse[None, :]) @ h @ w.T + b


def two_layers(h: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    w0, b0, w1, b1 = weights
    return torch.relu(h @ w0.T + b0) @ w1.T + b1


def pool(h: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "sum":
        return h.sum(0)
    if kind == "mean":
        return h.mean(0)
    return h.max(0).values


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
        places = max(sizes)
        stacked = np.zeros((len(sizes), places, places + 1 + FEATURES))
        for k, (a, x) in enumerate(graphs):
            n = a.shape[0]
            stacked[k, :n, :n] = a
            stacked[k, :n, places] = 1
            stacked[k, :n, places + 1 :] = x
        for kind in ["sum", "mean", "max"]:
            logits: list[torch.Tensor] = []
            nodes = np.zeros((len(sizes), places, HIDDEN))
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
                logits.append(two_layers(pool(h, kind), [to_torch(w) for w in head]))
            out.append(
                case(
                    f"{layer}/{kind}",
                    "graphForward",
                    [stacked],
                    {"logits": to_numpy(torch.stack(logits)), "nodes": nodes},
                    layer=layer,
                    pooling=kind,
                    layers=LAYERS,
                    hidden=HIDDEN,
                    conv=convs,
                    head=head,
                )
            )
    return out
