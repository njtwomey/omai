/**
 * Bayes by Backprop as a row of the variational suite (`probprog/variational/suite`): a fitter that takes a target whose model
 * carries the data of a small regression network (the inputs `x`, the observations `y`, the test inputs `xs`, and in the
 * model's generating parameters the known noise and the number of tanh hidden units), fits `bayesByBackpropRegressor` with a
 * mean-field Gaussian on every weight and bias (prior N(0, 1), local reparameterisation) and returns the network's output at
 * the test inputs as independent normal marginals (site `fstar`), from the mean and the epistemic variance of the Monte Carlo
 * predictive. It is written against the shape of a target and not its type (`probprog` imports `learn`, so `learn` may not
 * import `probprog`), and the caller of the matrix hands it in as the fitter of the kind `bayes-by-backprop`.
 */

import { key as makeKey } from '../random/index.ts'
import { reshape, sqrt, type Tensor, tensor, type Value } from '../tensor/index.ts'
import { bayesByBackpropRegressor } from './bayes-by-backprop.ts'

/** What the fitter reads of a target of the suite: its name and the data of its model with the parameters that generated them. */
export interface RegressionNetworkTarget {
  readonly name: string
  readonly model: {
    readonly data: {
      readonly data: Readonly<Record<string, unknown>>
      readonly generating: Readonly<Record<string, unknown>>
    }
  }
}

/** What the fitter returns: the normal marginals of the fitted quantities, or why the target does not apply. */
export type RegressionNetworkFit =
  | {
      readonly engine: string
      readonly marginals: Readonly<Record<string, { readonly mean: Tensor; readonly sd: Tensor }>>
      readonly status: string
      readonly steps: number
    }
  | { readonly refused: string }

const numberOf = (record: Readonly<Record<string, unknown>>, name: string): number | undefined => {
  const v = record[name]
  return typeof v === 'number' ? v : undefined
}

/**
 * Fit Bayes by Backprop to the data of a target and say what it believes about the network's output at the test inputs.
 *
 * @param target - A target whose model's data are `x`, `y`, `xs` and whose generating parameters give `noise` and `hidden`.
 * @param request - The steps of the fit (full-batch steps) and the seed.
 * @returns The fit: the independent normal marginals of the output at the test inputs (site `fstar`) and the number of steps; or the reason the target does not carry the data.
 * @concept bayesian-neural-networks
 * @index function Fit Bayes by Backprop to a suite target: marginals of the network output.
 * @example
 * ```ts
 * import { bayesByBackpropViFitter } from 'omai-engine/learn'
 * import { viTarget } from 'omai-engine/probprog/variational'
 * const fit = bayesByBackpropViFitter(viTarget('bayesian-neural-network'), { steps: 20, seed: 0 })
 * 'marginals' in fit && Object.keys(fit.marginals) // => ['fstar']
 * ```
 */
export function bayesByBackpropViFitter(
  target: RegressionNetworkTarget,
  request: { readonly steps: number; readonly seed: number },
): RegressionNetworkFit {
  const { data, generating } = target.model.data
  const x = data['x'] as number[] | undefined
  const y = data['y'] as number[] | undefined
  const xs = data['xs'] as number[] | undefined
  const noise = numberOf(generating, 'noise')
  const hidden = numberOf(generating, 'hidden')
  if (x === undefined || y === undefined || xs === undefined || noise === undefined || hidden === undefined)
    return { refused: `the target '${target.name}' does not carry the data of a regression network` }
  const fitted = bayesByBackpropRegressor
    .with({
      hidden: [hidden],
      activation: 'tanh',
      noise,
      priorScale: 1,
      initialScale: 0.1,
      learningRate: 0.02,
      epochs: request.steps,
    })
    .fit({ x: reshape(tensor(x), [x.length, 1]) as Value, y: tensor(y) }, { key: makeKey(request.seed) })
  const predictive = fitted.predictive(reshape(tensor(xs), [xs.length, 1]) as Value, {
    samples: 400,
    key: makeKey(request.seed + 100),
  })
  const size = xs.length
  return {
    engine: 'bayes-by-backprop',
    marginals: {
      fstar: {
        mean: reshape(predictive.mean, [size]) as Tensor,
        sd: sqrt(reshape(predictive.epistemic, [size])) as Tensor,
      },
    },
    status: 'completed',
    steps: request.steps,
  }
}
