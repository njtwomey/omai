/**
 * The table of the observability test of gam: one row per indexed algorithm and estimator, the exported algorithms of the
 * penalised fit, and one row for each function that runs one of them in a single call. The data are thirty rows of one
 * covariate; the failures are responses so large that their squares overflow. Not part of the public API:
 * `lib/gam/observables.test.ts` reads it, with the exemptions beside it.
 */

import { families } from '../lib/dists/index.ts'
import * as G from '../lib/gam/index.ts'
import { key } from '../lib/random/index.ts'
import { numericTarget } from '../lib/sampling/index.ts'
import { defaults } from '../lib/space/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import {
  type Algorithm,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const i = arange(30)
const t = mul(i, 1 / 29)
const x = stack([t], 1)
// A smooth curve with a little noise.
const y = add(sin(mul(t, 6)), mul(cos(mul(i, 7.3)), 0.1))
const labels = where(greater(sin(add(mul(t, 6), mul(cos(mul(i, 7.3)), 0.9))), 0), 1, 0)
const unit = add(mul(y, 0.3), 0.5)
const regression = { x, y }
const binary = { x, y: labels }
const hugeRegression = { x, y: mul(y, 1e200) }

const hyper: G.GamHyper = { ...G.GAM_DEFAULTS, terms: [G.s(0, { k: 6 })] }
const outerHyper: G.GamHyper = { ...hyper, iteration: 'outer' }
const problem = () => G.gamProblem(x, y, hyper)
const hugeProblem = () => G.gamProblem(x, hugeRegression.y, hyper)
const beta = () => G.extendedModel(x, unit, families.betaRegression(), [[G.s(0, { k: 6 })]])
const location = () =>
  G.extendedModel(x, y, families.gamlssExtended('normal'), [[G.s(0, { k: 6 })], [G.s(0, { k: 4 })]])
const hugeLocation = () =>
  G.extendedModel(x, hugeRegression.y, families.gamlssExtended('normal'), [[G.s(0, { k: 6 })], [G.s(0, { k: 4 })]])
const normal = () => numericTarget((v) => -0.5 * (v[0] ?? 0) ** 2, 1, { grad: (v) => [-(v[0] ?? 0)] })

/** The algorithm of an estimator's method on a dataset, at the method's own defaults: what a failure fixture runs. */
const algorithmOf = <Data, St, C extends Record<string, unknown>, P extends string>(
  estimator: {
    method(data: Data): {
      readonly config: Parameters<typeof defaults>[0]
      make(config: C, k: ReturnType<typeof key>): Algorithm<St, P>
    }
  },
  data: Data,
): Algorithm<St, P> => {
  const method = estimator.method(data)
  return method.make(defaults(method.config) as C, key(0))
}

const terms = { terms: [G.s(0, { k: 6 })] }

/** The cases of gam. */
export const cases: readonly ObservableCase[] = [
  solverCase('gamAlgorithm', () => G.gamAlgorithm(problem(), hyper), {
    steps: 50,
    failure: failureFixture(() => G.gamAlgorithm(hugeProblem(), hyper)),
  }),
  solverCase('expectileGamAlgorithm', () => G.expectileGamAlgorithm(regression, { ...terms, tau: 0.8 }), {
    steps: 50,
    failure: failureFixture(() => G.expectileGamAlgorithm(hugeRegression, terms)),
  }),
  solverCase('gamOuterAlgorithm', () => G.gamOuterAlgorithm(problem(), outerHyper), {
    steps: 50,
    failure: failureFixture(() => G.gamOuterAlgorithm(hugeProblem(), outerHyper)),
  }),
  solverCase('gamOuterAlgorithm:gcv', () => G.gamOuterAlgorithm(problem(), { ...outerHyper, method: 'gcv' }), {
    steps: 50,
    skip: { 'R3.stop': 'one step runs the simplex to its own tolerances: the outer iteration measures nothing' },
  }),
  solverCase('backfittingAlgorithm', () => G.backfittingAlgorithm(problem(), hyper), {
    steps: 200,
    failure: failureFixture(() => G.backfittingAlgorithm(hugeProblem(), hyper)),
  }),
  solverCase('extendedAlgorithm', () => G.extendedAlgorithm(beta()), { steps: 50 }),
  solverCase('gamlssAlgorithm', () => G.gamlssAlgorithm(location(), { ...G.GAMLSS_DEFAULTS, mode: 'rs' }), {
    steps: 60,
    failure: failureFixture(() => G.gamlssAlgorithm(hugeLocation(), { ...G.GAMLSS_DEFAULTS, mode: 'rs' })),
  }),
  solverCase('gamlssAlgorithm:newton', () => G.gamlssAlgorithm(location(), { ...G.GAMLSS_DEFAULTS, mode: 'newton' }), {
    steps: 60,
  }),
  simulationCase('posteriorSampler', () => G.posteriorSampler(normal(), [0], { covariance: [1] }), {
    randomSteps: true,
    steps: 20,
    skip: { 'R1.never-emitted': 'one schema serves every kernel: the tree depth is a statistic of NUTS' },
  }),
  estimatorCase('expectileGam', () => G.expectileGam.with({ ...terms, tau: 0.8 }), regression, { steps: 50 }),
  estimatorCase('gam', () => G.gam.with(terms), regression, {
    steps: 50,
    failure: failureFixture(() => algorithmOf(G.gam.with(terms), hugeRegression)),
  }),
  estimatorCase('gam:outer', () => G.gam.with({ ...terms, iteration: 'outer' }), regression, { steps: 50 }),
  estimatorCase('gamClassifier', () => G.gamClassifier.with(terms), binary, { steps: 50 }),
  estimatorCase('additiveRegressor', () => G.additiveRegressor.with({ epochs: 3 }), regression, {
    base: 'observableTrainer',
    randomSteps: true,
    kind: 'trainer',
  }),
  estimatorCase('additiveClassifier', () => G.additiveClassifier.with({ epochs: 3 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    kind: 'trainer',
  }),
  estimatorCase('additiveDistribution', () => G.additiveDistribution.with({ epochs: 3 }), regression, {
    base: 'observableTrainer',
    randomSteps: true,
    kind: 'trainer',
  }),
  // the functions that run an algorithm in a single call
  pathCase('fitGam', (tracer, policy) => G.fitGam(problem(), hyper, { tracer, policy })),
  pathCase('fitGamOuter', (tracer, policy) => G.fitGamOuter(problem(), outerHyper, key(0), { tracer, policy })),
  pathCase('fitExtended', (tracer, policy) => G.fitExtended(beta(), G.EXTENDED_DEFAULTS, key(0), { tracer, policy })),
  pathCase('fitGamlss', (tracer, policy) => G.fitGamlss(location(), G.GAMLSS_DEFAULTS, key(0), { tracer, policy })),
]

/** Indexed methods of gam with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
