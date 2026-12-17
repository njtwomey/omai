"""A symmetric quantiser with a chosen clipping range against PyTorch's fake quantisation with the same scale and
codes."""

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import rng

REFERENCE: dict[str, str] = {"torch": torch.__version__, "numpy": np.__version__}


def cases() -> list[Case]:
    g = rng(808)
    x = np.asarray(g.standard_t(df=3, size=200), dtype=np.float64)
    out: list[Case] = []
    for bits, c, restricted in [(8, 2.5, True), (4, 1.5, True), (4, 1.5, False), (6, 3.0, False)]:
        qmax = 2 ** (bits - 1) - 1
        qmin = -qmax if restricted else -qmax - 1
        y = torch.fake_quantize_per_tensor_affine(
            torch.from_numpy(x).to(torch.float32), c / qmax, 0, qmin, qmax
        ).numpy()
        exact = np.clip(np.round(x / (c / qmax)), qmin, qmax) * (c / qmax)
        assert np.allclose(exact, y, atol=1e-5)
        output = {"values": np.asarray(exact, dtype=np.float64), "codes": np.array([qmin, qmax], dtype=np.float64)}
        out.append(
            case(
                f"b{bits}-c{c}-{'restricted' if restricted else 'full'}",
                "range",
                [x],
                output,
                rtol=1e-12,
                atol=1e-12,
                bits=bits,
                c=c,
                restricted=restricted,
            )
        )
    return out
