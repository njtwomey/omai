/**
 * The table of the observability test of stats: one row per indexed algorithm and estimator. The data are a few dozen
 * numbers; the failures are statistics that are not numbers and likelihoods whose score is not. Not part of the public
 * API: `lib/stats/observables.test.ts` reads it, with the exemptions beside it.
 */

import { normal } from '../lib/dists/index.ts'
import { key } from '../lib/random/index.ts'
import * as S from '../lib/stats/index.ts'
import * as M from '../lib/stats/smoothing/index.ts'
import * as T from '../lib/stats/tests/index.ts'
import {
  add,
  arange,
  div,
  mul,
  neg,
  sin,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type TensorLike,
  toFlat,
  type Value,
} from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, onlineCase, pathCase, solverCase } from '../lib/trace/index.ts'

const i = arange(40)
const a = toFlat(sin(i))
const b = toFlat(add(sin(mul(i, 1.7)), 0.5))
const points = Array.from({ length: 30 }, (_, k) => [k / 10, (k / 10) * 2 + 1 + (k % 7 === 0 ? 5 : 0)] as const)
const line = {
  fit: (rows: readonly (readonly [number, number])[]) => {
    const [p, q] = rows as [readonly [number, number], readonly [number, number]]
    const slope = (q[1] - p[1]) / (q[0] - p[0])
    return { slope, intercept: p[1] - slope * p[0] }
  },
  residual: (m: { slope: number; intercept: number }, row: readonly [number, number]) =>
    row[1] - m.slope * row[0] - m.intercept,
}
const ransac = (residualThreshold: number) => () =>
  S.ransacAlgorithm(points, line, { minSamples: 2, residualThreshold, maxTrials: 30 })
const gap = (...s: Float64Array[]): number => S.mean(s[0] as Float64Array) - S.mean(s[1] as Float64Array)
const lostGap = (): number => Number.NaN
const bowl = (eta: Value): Value => neg(sum(square(sub(eta, 3))))
// Finite at the start, with a score that is not.
const cusp = (eta: Value): Value => neg(sum(sqrt(square(eta))))
const covariates = stack([toFlat(div(arange(20), 20)), toFlat(sin(arange(20)))], 1)
const data = Array.from(toFlat(add(sin(arange(40)), 1)))
const noise = normal(0, 2)
const logModel = (theta: Value, x: TensorLike): Value => neg(mul(0.5, square(sub(x, theta))))

// Each of these draws, allocates or reads one of a set number of things per step: nothing is optimised.
const counted = { R3: 'it draws or reads a set number of things: nothing is optimised' }

/** The cases of stats. */
export const cases: readonly ObservableCase[] = [
  solverCase('ransacAlgorithm', ransac(0.2), {
    randomSteps: true,
    steps: 30,
    skip: { 'R3.stop': 'the trials needed for the stop probability are a count: there is no first-order test' },
    failure: failureFixture(ransac(-1)),
  }),
  solverCase('permutationTestAlgorithm', () => S.permutationTestAlgorithm([a, b], gap, { nResamples: 199 }), {
    randomSteps: true,
    steps: 2,
    skip: counted,
    failure: failureFixture(() => S.permutationTestAlgorithm([a, b], lostGap, { nResamples: 199 })),
  }),
  solverCase('bootstrapAlgorithm', () => S.bootstrapAlgorithm([a, b], gap, { nResamples: 199 }), {
    randomSteps: true,
    steps: 2,
    skip: counted,
    failure: failureFixture(() => S.bootstrapAlgorithm([a, b], lostGap, { nResamples: 199 })),
  }),
  solverCase('permutationNullAlgorithm', () => T.permutationNullAlgorithm('demo', 200, 10, (p) => p[0] ?? 0), {
    randomSteps: true,
    steps: 2,
    skip: counted,
    failure: failureFixture(() => T.permutationNullAlgorithm('demo', 200, 10, lostGap)),
  }),
  onlineCase('sprtAlgorithm', () => T.sprtAlgorithm(a, { logLikelihoodRatio: (x) => x }), {
    steps: 40,
    skip: counted,
    failure: failureFixture(() => T.sprtAlgorithm(a, { logLikelihoodRatio: () => Number.NaN })),
  }),
  onlineCase('minimizationAlgorithm', () => S.minimizationAlgorithm(covariates), {
    randomSteps: true,
    steps: 20,
    skip: counted,
  }),
  solverCase('kdeBandwidthAlgorithm', () => S.kdeBandwidthAlgorithm(covariates, { tol: 1e-2 }), {
    steps: 30,
    skip: { 'R7.failure': 'the rows are checked to have a covariance before it starts' },
  }),
  solverCase(
    'loessAlgorithm',
    () => M.loessAlgorithm(toFlat(arange(20)), toFlat(sin(arange(20))), { family: 'symmetric' }),
    {
      steps: 10,
      skip: {
        'R3.objective': 'each robustness pass rescales its own weights, so no one objective decreases',
        'R7.failure': 'the data are checked to be finite before it starts',
      },
    },
  ),
  solverCase('newtonMleAlgorithm', () => S.newtonMleAlgorithm(bowl, [0]), {
    steps: 20,
    failure: failureFixture(() => S.newtonMleAlgorithm(cusp, [0])),
  }),
  pathCase('noiseContrastiveEstimation', (tracer, policy) =>
    S.noiseContrastiveEstimation({ data, logModel, noise, key: key(0), theta0: [0], tracer, policy }),
  ),
  pathCase('rankingNce', (tracer, policy) =>
    S.rankingNce({ data, logModel, noise, key: key(0), theta0: [0], tracer, policy }),
  ),
]

/** Indexed methods of stats with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
