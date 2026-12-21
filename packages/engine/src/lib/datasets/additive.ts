/**
 * Additive data with known components: the four functions of Gu and Wahba's example (mgcv's `gamSim(1)`), of which the
 * last is zero, seen through a Gaussian, Poisson or Bernoulli response. The truth carries each component at every row,
 * so what a smooth term recovers can be compared with what made the data.
 */

import { OmaiError } from '../base/index.ts'
import type { DatasetGenerator, NoTruthFields, RegressionData, Truth } from '../data/index.ts'
import { xy } from '../data/index.ts'
import { poisson } from '../dists/index.ts'
import { foldIn, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  div,
  exp,
  less,
  mul,
  pow,
  sigmoid,
  sin,
  stack,
  sub,
  sum,
  type Tensor,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { column, stamp, uniformColumns, withNoise } from './_util.ts'

/**
 * The four components of the example at each row: `2 sin(pi x0)`, `exp(2 x1)`,
 * `0.2 x2^11 (10 (1 - x2))^6 + 10 (10 x2)^3 (1 - x2)^10` and nothing of `x3`.
 *
 * @param x - Features `[n, 4]` in the unit cube.
 * @returns The components `[n, 4]`, not centred; their sum is the additive predictor.
 * @example
 * ```ts
 * import { additiveComponents } from 'omai-engine/datasets'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(additiveComponents(tensor([[0.5, 0, 0, 0.3]]))) // => [[2, 1, 0, 0]]
 * ```
 */
export function additiveComponents(x: Value): Tensor {
  const [a, b, c] = [column(x, 0), column(x, 1), column(x, 2)]
  const bumps = add(
    mul(mul(pow(c, 11), 0.2), pow(mul(sub(1, c), 10), 6)),
    mul(mul(pow(mul(c, 10), 3), 10), pow(sub(1, c), 10)),
  )
  return stack([mul(sin(mul(a, Math.PI)), 2), exp(mul(b, 2)), bumps, zeros([x.shape[0] ?? 0])], 1) as Tensor
}

/** The mean on the response scale at the additive predictor. */
function meanOf(family: string, eta: Value): Value {
  // The scales are mgcv's kind of choice: counts of a few, and probabilities that span (0, 1).
  if (family === 'poisson') return exp(div(eta, 5))
  if (family === 'bernoulli') return sigmoid(div(sub(eta, 8), 2))
  return eta
}

/** The truth of {@link additiveData}. */
export type AdditiveDataTruth = Truth<
  {
    readonly components: Tensor
    readonly eta: Tensor
  },
  NoTruthFields
>

/**
 * Additive data on the unit cube with known components: `eta = f1(x0) + f2(x1) + f3(x2)` with `x3` irrelevant, and the
 * response Gaussian about `eta`, Poisson with mean `exp(eta / 5)` or Bernoulli with probability
 * `sigmoid((eta - 8) / 2)`. The truth's `latents` hold `components` `[n, 4]` and `eta` `[n]`.
 *
 * @concept datasets
 * @reference C. Gu and G. Wahba, Minimizing GCV/GML scores with multiple smoothing parameters via the Newton method
 *   (SIAM J. Sci. Stat. Comput. 12, 1991).
 * @index dataset Additive data with known smooth components and a chosen family.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { additiveData } from 'omai-engine/datasets'
 * const { data, truth } = generate(additiveData, { knobs: { n: 20, family: 'poisson' } })
 * ;[data.x.shape, truth.relevantFeatures] // => [[20, 4], [0, 1, 2]]
 * ```
 */
export const additiveData: DatasetGenerator<RegressionData, AdditiveDataTruth> = {
  name: 'additiveData',
  kind: 'regression',
  description: 'Gu and Wahba additive example: three smooth effects and one null one, Gaussian, Poisson or Bernoulli.',
  knobs: dict({
    n: int(2, 100_000, { default: 400, label: 'samples', description: 'The number of rows.' }),
    family: choice(['gaussian', 'poisson', 'bernoulli'], {
      default: 'gaussian',
      label: 'response',
      description: 'The distribution of the response about the additive predictor.',
    }),
    noise: real(0, 10, {
      default: 2,
      label: 'noise standard deviation',
      description: 'The standard deviation of the Gaussian response about the predictor (Gaussian only).',
    }),
  }),
  generate: (k, knobValues) => {
    const n = knobValues['n'] as number
    const family = knobValues['family'] as string
    const noise = knobValues['noise'] as number
    if (!['gaussian', 'poisson', 'bernoulli'].includes(family))
      throw new OmaiError('value', `additiveData: unknown family '${family}'`)
    const range = [0, 1] as const
    const x = uniformColumns(foldIn(k, 0), n, [range, range, range, range])
    const components = additiveComponents(x) as Tensor
    const eta = sum(components, 1) as Tensor
    const mean = meanOf(family, eta)
    const y =
      family === 'gaussian'
        ? withNoise(foldIn(k, 1), mean, noise)
        : family === 'poisson'
          ? (poisson(mean).sample(foldIn(k, 1)) as Tensor)
          : (where(less(uniform(foldIn(k, 1), [n]), mean) as Tensor, 1, 0) as Tensor)
    const truth = {
      regressionFunction: (v) => meanOf(family, sum(additiveComponents(v), 1)),
      ...(family === 'gaussian' ? { noiseScale: noise, bayesError: noise ** 2 } : {}),
      relevantFeatures: [0, 1, 2],
      latents: { components, eta },
    } satisfies Truth
    return { data: xy(x, y, stamp('additiveData', additiveData.description, knobValues)), truth }
  },
}
