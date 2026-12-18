/**
 * The table of the observability test of mixture: one row per indexed algorithm and estimator, and one more where a knob
 * takes another path through the fit. The data are twenty-four points of two features in two groups; the failures are
 * points so large that their squares overflow. Not part of the public API: `lib/mixture/observables.test.ts` reads it,
 * with the exemptions beside it.
 */

import * as M from '../lib/mixture/index.ts'
import { key } from '../lib/random/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import { bayesianCase, estimatorCase, failureFixture, type ObservableCase, solverCase } from '../lib/trace/index.ts'

const i = arange(24)
const group = where(greater(i, 11), 1, 0)
// Two groups, five apart, each a small ring.
const x = stack([add(mul(group, 5), sin(mul(i, 1.3))), add(mul(group, 5), cos(mul(i, 0.7)))], 1)
const y = add(mul(sin(mul(i, 1.3)), 2), mul(group, 3))
const huge = mul(x, 1e200)

// The first component takes the first group and the second the other.
const start = {
  weights: [0.5, 0.5],
  means: [
    [0, 0],
    [5, 5],
  ],
  covariances: [
    [
      [1, 0],
      [0, 1],
    ],
    [
      [1, 0],
      [0, 1],
    ],
  ],
}
const responsibilities = Array.from({ length: 24 }, (_, n) => (n > 11 ? [0.2, 0.8] : [0.8, 0.2]))
const variational = (data = x) => M.variationalMixtureAlgorithm(data, responsibilities, M.variationalPriors(data, 2))

const noStop = { 'R3.stop': 'a sampler: it runs for its sweeps and tests nothing' }

/** The cases of mixture. */
export const cases: readonly ObservableCase[] = [
  solverCase('gaussianEmAlgorithm', () => M.gaussianEmAlgorithm(x, start), {
    steps: 50,
    failure: failureFixture(() => M.gaussianEmAlgorithm(huge, start)),
  }),
  bayesianCase('variationalMixtureAlgorithm', () => variational(), {
    steps: 100,
    failure: failureFixture(() => variational(huge)),
  }),
  solverCase('mixtureOfExpertsAlgorithm', () => M.mixtureOfExpertsAlgorithm(x, y, { nExperts: 2 }, key(0)), {
    steps: 100,
    failure: failureFixture(() => M.mixtureOfExpertsAlgorithm(x, mul(y, 1e200), { nExperts: 2 }, key(0))),
  }),
  bayesianCase('dpMixtureAlgorithm', () => M.dpMixtureAlgorithm(x), {
    steps: 20,
    // Rows far beyond the prior's scale: their squares overflow and no cluster's scale matrix can be factored.
    failure: failureFixture(() => M.dpMixtureAlgorithm(huge, { prior: M.dpMixturePrior(x) })),
    skip: noStop,
  }),
  estimatorCase(
    'dirichletProcessMixture',
    () => M.dirichletProcessMixture.with({ sweeps: 20 }),
    { x },
    { steps: 20, kind: 'bayesian', skip: noStop },
  ),
  estimatorCase('gaussianMixture', () => M.gaussianMixture.with({ nComponents: 2 }), { x }, { steps: 100 }),
  estimatorCase(
    'gaussianMixture:diag',
    () => M.gaussianMixture.with({ nComponents: 2, covarianceType: 'diag', init: 'random', nInit: 2 }),
    { x },
    { steps: 100 },
  ),
  estimatorCase(
    'bayesianGaussianMixture',
    () => M.bayesianGaussianMixture.with({ nComponents: 3 }),
    { x },
    {
      steps: 100,
      kind: 'bayesian',
    },
  ),
]

/** Indexed methods of mixture with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
