/**
 * The logistic regression with thirty features of the high-dimensional targets, as a benchmark model with no truth of its own
 * (a posterior in thirty dimensions has no closed form and no grid): the data are generated from known weights at a fixed key,
 * and the reference is the stored moments of a long NUTS run (`LOGISTIC_FEATURES_RUN`, with the seed, chains and draws that made
 * them). `logisticFeaturesReferenceRun` repeats the run; nothing runs it by itself (it takes about a minute and a half).
 */

import { maxOf, minOf, OmaiError } from '../../../../base/index.ts'
import {
  normal as drawNormal,
  uniform as drawUniform,
  foldIn,
  type Key,
  key as makeKey,
} from '../../../../random/index.ts'
import {
  add,
  arange,
  div,
  less,
  matmul,
  mul,
  ones,
  sigmoid,
  sin,
  toArray,
  toFlat,
  where,
  zeros,
} from '../../../../tensor/index.ts'
import { mcmc } from '../../../engines/nuts.ts'
import { dists as d, defineModel, toProgram } from '../../../model/index.ts'
import { type BenchmarkData, type BenchmarkModel, defineBenchmark } from '../../../models/benchmark.ts'
import { mixtureOracle } from '../../../models/truth.ts'
import { coordinates } from './_shared.ts'

const FEATURES = 30
const ROWS = 150

/** The generating weights: a slowly varying sine, scaled down along the features, so a few are large and many small. */
const trueWeights = (): ReturnType<typeof mul> =>
  div(mul(sin(mul(arange(FEATURES), 0.7)), 1.2), add(1, mul(arange(FEATURES), 0.05)))

function generate(key: Key): BenchmarkData {
  const X = drawNormal(foldIn(key, 0), [ROWS, FEATURES])
  const w = trueWeights()
  const p = sigmoid(matmul(X, w))
  const u = drawUniform(foldIn(key, 1), [ROWS])
  const y = where(less(u, p), ones([ROWS]), zeros([ROWS]))
  return {
    data: { X: toArray(X), y: toFlat(y) as unknown as number[] },
    generating: { w: toFlat(w) as unknown as number[] },
  }
}

/** The settings and results of the stored run: how it was made, so a reader can repeat it. */
export const LOGISTIC_FEATURES_RUN: {
  readonly sampler: string
  readonly seed: number
  readonly chains: number
  readonly warmup: number
  readonly draws: number
  readonly divergences: number
  readonly maxRhat: number
  readonly minEss: number
  readonly moments: readonly { readonly mean: number; readonly sd: number }[]
} = {
  sampler: 'NUTS, target acceptance 0.9',
  seed: 11,
  chains: 4,
  warmup: 1000,
  draws: 1500,
  divergences: 0,
  maxRhat: 1.0019,
  minEss: 4718,
  moments: [
    { mean: -0.28571, sd: 0.32652 },
    { mean: 0.79067, sd: 0.31268 },
    { mean: 1.6062, sd: 0.37189 },
    { mean: 0.96732, sd: 0.32619 },
    { mean: 0.21134, sd: 0.33591 },
    { mean: -0.37654, sd: 0.29393 },
    { mean: -1.3106, sd: 0.31362 },
    { mean: -2.057, sd: 0.41735 },
    { mean: -1.0659, sd: 0.30818 },
    { mean: -0.19628, sd: 0.33039 },
    { mean: 0.68816, sd: 0.32503 },
    { mean: 0.64281, sd: 0.33008 },
    { mean: 0.59685, sd: 0.31941 },
    { mean: 0.35484, sd: 0.30605 },
    { mean: -0.15459, sd: 0.28054 },
    { mean: -0.96373, sd: 0.32229 },
    { mean: -1.2575, sd: 0.35745 },
    { mean: -0.7038, sd: 0.31051 },
    { mean: 0.29463, sd: 0.30434 },
    { mean: 0.56664, sd: 0.33055 },
    { mean: 0.78929, sd: 0.3756 },
    { mean: 0.76258, sd: 0.34292 },
    { mean: 0.48035, sd: 0.315 },
    { mean: 0.45307, sd: 0.34585 },
    { mean: -0.48533, sd: 0.31461 },
    { mean: -1.178, sd: 0.34292 },
    { mean: -0.69063, sd: 0.30006 },
    { mean: 0.070224, sd: 0.32564 },
    { mean: -0.16243, sd: 0.30869 },
    { mean: 0.45569, sd: 0.34283 },
  ],
}

/** The model: thirty weights with N(0, 1) priors and Bernoulli labels with logits `X w`. */
export const logisticManyFeatures: BenchmarkModel = defineBenchmark({
  name: 'logistic-thirty-features',
  title: 'Logistic regression with thirty features',
  description:
    'A hundred and fifty rows, thirty independent standard normal features and N(0, 1) priors on thirty weights: a smooth posterior in thirty dimensions whose reference is a stored long NUTS run.',
  tags: ['high-dimensional', 'glm', 'classification', 'non-conjugate', 'reference'],
  references: ['Gelman et al., Bayesian Data Analysis, 3rd ed., chapter 16 (generalised linear models)'],
  definition: defineModel('logistic-thirty-features', (m) => {
    const n = m.range('row')
    const f = m.range('feature', { size: FEATURES })
    const X = m.data('X', { dims: [n, f], role: 'covariate' })
    const y = m.data('y', { dims: [n], support: 'binary', role: 'response' })
    const w = m.latent('w', d.normal(0, 1), { dims: [f], doc: 'the weight of each feature' })
    m.observe('y', d.bernoulli({ logits: X.matmul(w) }), y)
  }),
  generate: (key: Key) => generate(key),
  truth: (data) => {
    if (JSON.stringify(data.data) !== JSON.stringify(generate(makeKey(0)).data))
      throw new OmaiError(
        'value',
        'the thirty-feature logistic regression has a stored reference for its canonical data only',
      )
    const r = LOGISTIC_FEATURES_RUN
    return {
      kind: 'reference',
      source: `a stored long run of NUTS (${r.chains} chains, ${r.warmup} warm-up and ${r.draws} draws each, seed ${r.seed}; ${r.divergences} divergences, largest R-hat ${r.maxRhat}, smallest ESS ${r.minEss}): the mean and sd of each weight`,
      marginals: Object.fromEntries(
        coordinates('w', FEATURES).map((q, j) => [
          q,
          mixtureOracle(q, [{ weight: 1, mean: r.moments[j]?.mean ?? 0, sd: r.moments[j]?.sd ?? 1 }]),
        ]),
      ),
    }
  },
  plans: () => [],
})

/**
 * Repeat the long NUTS run behind the stored moments.
 *
 * @returns The mean and sd of each weight, the divergences, the largest R-hat and the smallest effective sample size.
 */
export function logisticFeaturesReferenceRun(): Omit<
  typeof LOGISTIC_FEATURES_RUN,
  'sampler' | 'seed' | 'chains' | 'warmup' | 'draws'
> {
  const r = LOGISTIC_FEATURES_RUN
  const posterior = mcmc(toProgram(logisticManyFeatures.bound()), undefined, {
    key: makeKey(r.seed),
    numChains: r.chains,
    numWarmup: r.warmup,
    numDraws: r.draws,
    targetAcceptance: 0.9,
  })
  const rows = coordinates('w', FEATURES).map((q) => posterior.summary().find((s) => s.name === q))
  return {
    moments: rows.map((s) => ({ mean: s?.mean ?? Number.NaN, sd: s?.sd ?? Number.NaN })),
    divergences: Number(posterior.diagnostics['divergences'] ?? 0),
    maxRhat: maxOf(rows.map((s) => s?.rhat ?? Number.NaN)),
    minEss: minOf(rows.map((s) => s?.ess ?? Number.NaN)),
  }
}
