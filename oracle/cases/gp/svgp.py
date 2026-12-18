"""The stochastic variational Gaussian process against GPyTorch: the evidence lower bound of an `ApproximateGP` with a
`VariationalStrategy` (whitened) or an `UnwhitenedVariationalStrategy` at given variational parameters, with a Gaussian
and a Bernoulli (probit) likelihood, and the latent mean and variance at test inputs from the same strategy.

GPyTorch adds its jitter to the diagonal of the inducing kernel matrix and also to the diagonal of the data covariance
of the marginals, the engine adds it relative to the mean of the diagonal of the inducing kernel matrix only; the two
agree when the jitter is as small as 1e-10 and the kernel has unit variance, which is what the cases use. GPyTorch's
bound is the average over the batch of the expected log likelihood less the KL scaled to the batch, so it is multiplied
by the number of points. Its `BernoulliLikelihood.expected_log_prob` uses an approximation of the log of the normal
CDF that is off by up to 5e-4 per point, so the Bernoulli cases take the expectation of the exact log probability with
GPyTorch's own Gauss-Hermite quadrature (the generic path of its one-dimensional likelihoods)."""

from typing import cast

import gpytorch
import numpy as np
import torch
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import BernoulliLikelihood, GaussianLikelihood, Likelihood
from gpytorch.means import ZeroMean
from gpytorch.mlls import VariationalELBO
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, UnwhitenedVariationalStrategy, VariationalStrategy
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch

REFERENCE: dict[str, str] = {"gpytorch": gpytorch.__version__, "torch": torch.__version__}

JITTER = 1e-10
LENGTH = 0.9


class ExactBernoulli(BernoulliLikelihood):
    """The probit Bernoulli likelihood with the expected log probability taken from the exact log of the CDF."""

    def expected_log_prob(
        self, observations: torch.Tensor, function_dist: MultivariateNormal, *params: object, **kwargs: object
    ) -> torch.Tensor:
        def log_prob(function_samples: torch.Tensor) -> torch.Tensor:
            return self.forward(function_samples).log_prob(observations)

        return self.quadrature(log_prob, function_dist)


class Model(ApproximateGP):
    """A zero-mean unit-variance RBF process with a variational distribution over M inducing values."""

    def __init__(self, z: torch.Tensor, whiten: bool) -> None:
        distribution = CholeskyVariationalDistribution(z.shape[0])
        strategy = (
            VariationalStrategy(self, z, distribution, learn_inducing_locations=False, jitter_val=JITTER)
            if whiten
            else UnwhitenedVariationalStrategy(self, z, distribution, learn_inducing_locations=False, jitter_val=JITTER)
        )
        super().__init__(strategy)
        self.mean_module = ZeroMean()
        self.covar_module = ScaleKernel(RBFKernel())

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        mean = cast(torch.Tensor, self.mean_module(x))
        return MultivariateNormal(mean, self.covar_module(x))


def build(z: FloatArray, mean: FloatArray, factor: FloatArray, whiten: bool) -> Model:
    """A double-precision model whose variational mean and lower factor are the given ones."""
    model = Model(to_torch(z), whiten).double()
    # The hyperparameters are set after the conversion: set in float32 they would carry float32 rounding.
    model.covar_module.base_kernel.lengthscale = torch.tensor(LENGTH, dtype=torch.float64)
    model.covar_module.outputscale = torch.tensor(1.0, dtype=torch.float64)
    distribution = model.variational_strategy._variational_distribution
    with torch.no_grad():
        distribution.variational_mean.copy_(to_torch(mean))
        distribution.chol_variational_covar.copy_(to_torch(factor))
        # Without this the first call to the model replaces q by the prior.
        model.variational_strategy.variational_params_initialized.fill_(1)
    return model


def bound(
    likelihood: Likelihood,
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    mean: FloatArray,
    factor: FloatArray,
    whiten: bool,
) -> FloatArray:
    """The evidence lower bound of the model on all of x and y, from the VariationalELBO of GPyTorch."""
    model = build(z, mean, factor, whiten)
    n = x.shape[0]
    mll = VariationalELBO(likelihood, model, num_data=n)
    model.train()
    with torch.no_grad():
        value = cast(torch.Tensor, mll(model(to_torch(x)), to_torch(y)))
    return np.asarray(n * to_numpy(value), dtype=np.float64)


def latent(
    x: FloatArray, z: FloatArray, mean: FloatArray, factor: FloatArray, whiten: bool, xt: FloatArray
) -> dict[str, FloatArray]:
    """The mean and variance of the latent function at xt under q."""
    model = build(z, mean, factor, whiten)
    model.eval()
    with torch.no_grad():
        out = model(to_torch(xt))
        return {"mean": to_numpy(out.mean), "variance": to_numpy(out.variance)}


def cases() -> list[Case]:
    out: list[Case] = []
    g = rng(83)
    n, m = 24, 5
    x = np.sort(g.uniform(-3.0, 3.0, size=(n, 1)), axis=0)
    xt = np.linspace(-3.4, 3.4, 9).reshape(-1, 1)
    z = np.linspace(-2.6, 2.6, m).reshape(-1, 1)
    mean = 0.6 * g.normal(size=m)
    factor = np.tril(0.3 * g.normal(size=(m, m)), -1) + np.diag(g.uniform(0.5, 1.3, size=m))
    noise = 0.15
    gaussian_y = np.sin(1.3 * x[:, 0]) + np.sqrt(noise) * g.normal(size=n)
    binary_y = (np.sin(1.3 * x[:, 0]) + 0.4 * g.normal(size=n) > 0).astype(np.float64)
    gaussian = GaussianLikelihood().double()
    gaussian.initialize(noise=noise)
    # GPyTorch keeps the noise through a constraint with a float32 bound; the engine gets the value it holds.
    noise_used = float(gaussian.noise.item())
    bernoulli = ExactBernoulli().double()
    for whiten in (True, False):
        tag = "whitened" if whiten else "plain"
        for kind, likelihood, y, rtol in [
            ("gaussian", gaussian, gaussian_y, 1e-9),
            ("bernoulli", bernoulli, binary_y, 1e-8),
        ]:
            value = bound(likelihood, x, y, z, mean, factor, whiten)
            out.append(
                case(
                    f"{tag}/{kind}",
                    "svgpBound",
                    [x, y, z, mean, factor, xt],
                    {"bound": value, **latent(x, z, mean, factor, whiten, xt)},
                    rtol=rtol,
                    atol=1e-9,
                    whiten=whiten,
                    likelihood=kind,
                    lengthScale=LENGTH,
                    noise=noise_used,
                    jitter=JITTER,
                )
            )
    return out
