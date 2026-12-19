import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { rbfKernel } from '../kernels/index.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type SvgpHyper, svgp, svgpAlgorithm } from './svgp.ts'
import { type SvgpProblem, sqrtVariational, svgpElbo, svgpMarginals } from './svgp-bound.ts'
import { svgpLikelihoodConfig, svgpLikelihoods, svgpQuadrature } from './svgp-likelihood.ts'

// With a Gaussian likelihood the variational posterior has a closed-form optimum (Titsias 2009), and the bound there is
// the variational free energy of the sparse GP: the "vfe" cases of the sparse fixture (a dense numpy form) are what one
// natural-gradient step of rate one on all the data must reach, in the bound and in the latent mean and variance.
describe('svgp at its optimum against the dense variational free energy of the sparse GP', () => {
  for (const c of loadFixture('gp/sparse').cases.filter((x) => x.name.startsWith('vfe/'))) {
    it(c.name, () => {
      const out = c.output as Readonly<Record<string, unknown>>
      const [x, y, xt, z] = c.inputs.map((v) => decode(v) as Tensor) as [Tensor, Tensor, Tensor, Tensor]
      const p = c.params as { lengthScale: number; noise: number }
      const options: Partial<SvgpHyper> = {
        kernel: rbfKernel({ lengthScale: p.lengthScale }),
        likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise: p.noise }),
        inducing: toArray(z) as number[][],
        jitter: 1e-6,
        batch: 0,
        natural: true,
        naturalRate: 1,
        optimiseKernel: false,
        optimiseInducing: false,
        optimiseLikelihood: false,
        maxIterations: 3,
      }
      const fitted = svgp(options).fit({ x, y }, { explain: false })
      expectMatches(fitted.params.elbo, out['bound'], c.rtol, c.atol, `${c.name} bound`)
      const latent = fitted.latent(xt)
      expectMatches(latent.mean, out['mean'], c.rtol, c.atol, `${c.name} mean`)
      expectMatches(latent.variance, out['variance'], c.rtol, c.atol, `${c.name} variance`)
      // The stepped algorithm behind the estimator: its bound after the step that reaches the optimum.
      const state = runAlgorithm(svgpAlgorithm({ x, y }, options), { maxSteps: 3, key: key(0) }).state
      expectMatches(state.elbo, out['bound'], c.rtol, c.atol, `${c.name} bound (algorithm)`)
    })
  }
})

// The bound and the latent marginals at given variational parameters, whitened and plain, against GPyTorch's
// `VariationalELBO` and variational strategies (a Gaussian and a Bernoulli probit likelihood).
describe('the svgp bound and marginals at given parameters against GPyTorch', () => {
  for (const c of loadFixture('gp/svgp').cases) {
    it(c.name, () => {
      const out = c.output as Readonly<Record<string, unknown>>
      const [x, y, z, mean, factor, xt] = c.inputs.map((v) => decode(v) as Tensor) as [
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
      ]
      const p = c.params as { whiten: boolean; likelihood: string; lengthScale: number; noise: number; jitter: number }
      const kernel = rbfKernel({ lengthScale: p.lengthScale })
      const likelihood =
        p.likelihood === 'gaussian'
          ? svgpLikelihoods.make(svgpLikelihoodConfig({ kind: 'gaussian', noise: p.noise }))
          : svgpLikelihoods.make(svgpLikelihoodConfig({ kind: 'bernoulli', link: 'probit' }))
      const r = svgpElbo({
        kernel,
        likelihood,
        x,
        y,
        z,
        mean,
        factor,
        whiten: p.whiten,
        jitter: p.jitter,
        points: 20,
      })
      expectMatches(r.elbo, out['bound'], c.rtol, c.atol, `${c.name} bound`)
      const problem: SvgpProblem = {
        kernel,
        likelihood,
        likelihoodParams: likelihood.initial(),
        z,
        whiten: p.whiten,
        jitter: p.jitter,
        rule: svgpQuadrature(20),
      }
      const marginals = svgpMarginals(problem, sqrtVariational(mean, factor), xt)
      expectMatches(marginals.mean as Tensor, out['mean'], c.rtol, c.atol, `${c.name} mean`)
      expectMatches(marginals.variance as Tensor, out['variance'], c.rtol, c.atol, `${c.name} variance`)
    })
  }
})
