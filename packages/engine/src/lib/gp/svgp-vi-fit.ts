/**
 * The stochastic variational Gaussian process as a row of the variational suite (`probprog/variational/suite`): a fitter that
 * takes a target whose model carries the data of a Gaussian process regression (the inputs `x`, the observations `y`, and in
 * the model's generating parameters the length scale, the kernel variance, the noise sd and the number of inducing values),
 * fits `svgp` with those hyperparameters held fixed (whitened, natural-gradient steps on the Gaussian over the inducing values)
 * and returns the function values at the inputs as independent normal marginals, with the bound on all the points. The reference of such a target is the exact GP posterior, which the sparse process approaches as the inducing values
 * grow. The function lives here because the suite's folder may not import `gp`; the caller of the matrix hands it in.
 */

import { rbfKernel, scaleKernel } from '../kernels/index.ts'
import type { ViFitter } from '../probprog/variational/suite/vi-target-types.ts'
import { key as makeKey } from '../random/index.ts'
import { reshape, sqrt, type Tensor, tensor, type Value } from '../tensor/index.ts'
import { svgp } from './svgp.ts'
import { svgpLikelihoodConfig } from './svgp-likelihood.ts'

const numberOf = (generating: Readonly<Record<string, unknown>>, name: string): number | undefined => {
  const v = generating[name]
  return typeof v === 'number' ? v : undefined
}

/**
 * Fit the stochastic variational GP to the data of a target and say what it believes about the function values.
 *
 * @param target - A target whose model's data are `x`, `y` and whose generating parameters give `lengthScale`, `variance`, `noise` and `inducing`.
 * @param request - The steps of the fit, the seed and the setting's configuration.
 * @returns The fit: the independent normal marginals of the function values at the inputs (site `f`), the bound on all the points, the number of steps; or the reason the target does not carry the data.
 * @concept sparse-gaussian-processes
 * @index function Fit the variational GP to a suite target: marginals of the function values.
 * @example
 * ```ts
 * import { svgpViFitter } from 'omai-engine/gp'
 * import { viTarget } from 'omai-engine/probprog/variational'
 * const fit = svgpViFitter(viTarget('gaussian-process-fixed-kernel'), { steps: 60, seed: 0, config: {} })
 * 'marginals' in fit && Object.keys(fit.marginals) // => ['f']
 * ```
 */
export const svgpViFitter: ViFitter = (target, request) => {
  const { data, generating } = target.model.data
  const x = data['x'] as number[] | undefined
  const y = data['y'] as number[] | undefined
  const lengthScale = numberOf(generating, 'lengthScale')
  const variance = numberOf(generating, 'variance')
  const noise = numberOf(generating, 'noise')
  const inducing = numberOf(generating, 'inducing')
  if (
    x === undefined ||
    y === undefined ||
    lengthScale === undefined ||
    variance === undefined ||
    noise === undefined ||
    inducing === undefined
  )
    return { refused: `the target '${target.name}' does not carry the data of a Gaussian process regression` }
  const rows = reshape(tensor(x), [x.length, 1]) as Value
  const fitted = svgp
    .with({
      kernel: scaleKernel(rbfKernel({ lengthScale }), variance),
      likelihood: svgpLikelihoodConfig({ kind: 'gaussian', noise: noise ** 2 }),
      inducing,
      whiten: true,
      batch: 0,
      natural: true,
      naturalRate: 0.1,
      optimiseKernel: false,
      optimiseInducing: false,
      optimiseLikelihood: false,
      maxIter: request.steps,
    })
    .fit({ x: rows, y: tensor(y) }, { explain: false, key: makeKey(request.seed) })
  const latent = fitted.latent(rows)
  return {
    engine: 'svgp',
    marginals: { f: { mean: latent.mean, sd: sqrt(latent.variance) as Tensor } },
    status: 'completed',
    steps: request.steps,
    elbo: fitted.params.elbo,
  }
}
