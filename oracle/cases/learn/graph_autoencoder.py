"""The losses of the graph autoencoders against torch (float64; torch_geometric is not in the oracle group): a
two-convolution GCN encoder on a graph with node features, the reconstruction over every pair (the mean of -log sigmoid
over the edges plus the mean of -log(1 - sigmoid) over the other pairs, PyTorch Geometric's recon_loss with every
non-edge) and the KL of the nodes' Gaussians from the standard normal, averaged over the nodes (its kl_loss)."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_torch

REFERENCE: dict[str, str] = {"torch": torch.__version__}

NODES = 7
FEATURES = 3
HIDDEN = 4
LATENT = 2


def gcn(h: torch.Tensor, a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    loops = a + torch.eye(a.shape[0], dtype=a.dtype)
    inverse = loops.sum(1).pow(-0.5)
    return (inverse[:, None] * loops * inverse[None, :]) @ h @ w.T + b


def cases() -> list[Case]:
    g = rng(6103)

    def normal(*shape: int) -> FloatArray:
        return np.asarray(g.normal(size=shape) * 0.7, dtype=np.float64)

    upper = np.triu((g.random((NODES, NODES)) < 0.4).astype(np.float64), 1)
    adjacency = upper + upper.T
    features = normal(NODES, FEATURES)
    x = np.concatenate([adjacency, features], axis=1)
    out: list[Case] = []
    for variational in [False, True]:
        sizes = [(HIDDEN, FEATURES), (LATENT, HIDDEN)] + ([(LATENT, HIDDEN)] if variational else [])
        weights = [[normal(rows, cols), normal(rows)] for rows, cols in sizes]
        t = [[to_torch(w) for w in pair] for pair in weights]
        a = to_torch(adjacency)
        h = torch.relu(gcn(to_torch(features), a, t[0][0], t[0][1]))
        mean = gcn(h, a, t[1][0], t[1][1])
        logits = mean @ mean.T
        above = torch.triu(torch.ones_like(a), 1)
        edge = (a != 0).double() * above
        none = (a == 0).double() * above
        reconstruction = (torch.nn.functional.softplus(-logits) * edge).sum() / edge.sum()
        reconstruction = reconstruction + (torch.nn.functional.softplus(logits) * none).sum() / none.sum()
        output: dict[str, object] = {}
        if variational:
            log_std = gcn(h, a, t[2][0], t[2][1])
            kl = -0.5 * (1 + 2 * log_std - mean**2 - torch.exp(2 * log_std)).sum(1).mean()
            output["kl"] = float(kl)
        else:
            output["reconstruction"] = float(reconstruction)
        out.append(
            case(
                "variational" if variational else "plain",
                "graphAutoencoderLoss",
                [x],
                output,
                variational=variational,
                weights=weights,
                hidden=HIDDEN,
                latent=LATENT,
            )
        )
    return out
