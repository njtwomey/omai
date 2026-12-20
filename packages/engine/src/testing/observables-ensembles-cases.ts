/**
 * The table of the observability test of ensembles: one row per indexed algorithm and estimator, and one more where a knob
 * takes another path through the fit. The data are twenty-four rows of two features; the failures are targets or features
 * so large that sums of their squares overflow. Not part of the public API: `lib/ensembles/observables.test.ts` reads it,
 * with the exemptions beside it.
 */

import * as E from '../lib/ensembles/index.ts'
import { key } from '../lib/random/index.ts'
import { defaults } from '../lib/space/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import {
  type Algorithm,
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  solverCase,
} from '../lib/trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../lib/trees/index.ts'

const i = arange(24)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const y = add(sin(mul(i, 1.3)), mul(cos(mul(i, 0.7)), 0.5))
const labels = where(greater(y, 0), 1, 0)
const regression = { x, y }
const binary = { x, y: labels }
// Labels a stump on the first feature separates exactly.
const separable = { x, y: where(greater(sin(mul(i, 1.3)), 0), 1, 0) }
const unlabelled = { x }
// Targets so large that their squares overflow.
const hugeRegression = { x, y: mul(y, 1e200) }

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
const times = add(mul(cos(mul(i, 0.9)), 3), 4)
const events = where(greater(sin(mul(i, 2.1)), -0.5), 1, 0)
const survival = { x, y: stack([times, events], 1) }
const domain = where(greater(i, 15), 1, 0)
const transfer = E.transferData(x, labels, domain)

// Members fitted on their own and then combined optimise nothing, and boosting by reweighting keeps no loss of its own.
const independent = {
  R3: 'members are fitted on their own and combined: nothing is optimised and nothing stops on a test',
}
const reweighting = {
  R3: 'records the weighted error of each member and the training score, not a loss; it stops on a count of rounds',
}
// Boosting a loss lowers it for a count of rounds (or until a held-out loss stops improving): no stop test of its own.
const count = { 'R3.stop': 'it runs a count of rounds: there is no first-order stop test' }

const member = {
  fit: (counts: Float64Array) => ({ m: counts.length }),
  outputs: () => new Float64Array(24),
}

// A member whose predictions are not finite.
const lostMember = {
  fit: member.fit,
  outputs: () => Float64Array.from({ length: 24 }, () => Number.NaN),
}

const bases = (): [string, ReturnType<typeof decisionTreeClassifier>][] => [
  ['stump', decisionTreeClassifier({ maxDepth: 1 })],
  ['deep', decisionTreeClassifier({ maxDepth: 3 })],
]
const regressors = (): [string, ReturnType<typeof decisionTreeRegressor>][] => [
  ['stump', decisionTreeRegressor({ maxDepth: 1 })],
  ['deep', decisionTreeRegressor({ maxDepth: 3 })],
]

/** The cases of ensembles. */
export const cases: readonly ObservableCase[] = [
  solverCase(
    'averagingAlgorithm',
    () => E.averagingAlgorithm('mean', { y: new Float64Array(24), k: 0 }, { nEstimators: 3, bootstrap: true }, member),
    {
      randomSteps: true,
      skip: independent,
      failure: failureFixture(() =>
        E.averagingAlgorithm(
          'mean',
          { y: new Float64Array(24), k: 0 },
          { nEstimators: 3, bootstrap: true },
          lostMember,
        ),
      ),
    },
  ),
  solverCase(
    'randomTreesEmbeddingAlgorithm',
    () => E.randomTreesEmbeddingAlgorithm(unlabelled, { nEstimators: 3, maxDepth: 2, minSamplesSplit: 2 }),
    { randomSteps: true, skip: { R3: 'random splits fit nothing: there is no objective and no stop test' } },
  ),
  // A pass over fitted trees: each is refilled from the new rows, and the error is read after each.
  solverCase(
    'refitForestAlgorithm',
    () =>
      E.refitForestAlgorithm(
        E.extraTreesRegressor({ nEstimators: 3, maxDepth: 2 }).fit(regression, { key: key(0) }),
        regression,
      ),
    {
      skip: { 'R3.stop': 'a pass over the trees: it ends when every one is refilled, there is no test to pass' },
      failure: failureFixture(() =>
        E.refitForestAlgorithm(
          E.extraTreesRegressor({ nEstimators: 3, maxDepth: 1 }).fit(regression, { key: key(0) }),
          hugeRegression,
        ),
      ),
    },
  ),
  solverCase(
    'refreshBoostingAlgorithm',
    () =>
      E.refreshBoostingAlgorithm(
        E.gradientBoostingRegressor({ nEstimators: 4, maxDepth: 2 }).fit(regression, { key: key(0) }),
        regression,
      ),
    {
      skip: { 'R3.stop': 'a pass over the stages: it ends when every one is refreshed, there is no test to pass' },
      failure: failureFixture(() =>
        E.refreshBoostingAlgorithm(
          E.gradientBoostingRegressor({ nEstimators: 4, maxDepth: 2 }).fit(regression, { key: key(0) }),
          hugeRegression,
        ),
      ),
    },
  ),
  // A posterior sampler optimises nothing and runs its sweeps to the count.
  // Two chains, so that R-hat and the effective sample size are written.
  solverCase('bartAlgorithm', () => E.bartAlgorithm(regression, { trees: 4, burn: 2, draws: 4, chains: 2 }), {
    randomSteps: true,
    skip: {
      'R3.objective': 'a sampler of a posterior: nothing is optimised',
      'R3.stop': 'it runs its burn-in and its draws: there is nothing to test for',
      'R7.failure': 'the target is scaled to the unit range and only the order of a feature matters: nothing diverges',
    },
  }),
  estimatorCase('bart', () => E.bart({ trees: 4, burn: 2, draws: 4 }), regression, {
    skip: {
      'R3.objective': 'a sampler of a posterior: nothing is optimised',
      'R3.stop': 'it runs its burn-in and its draws: there is nothing to test for',
    },
  }),
  estimatorCase('adaBoostClassifier', () => E.adaBoostClassifier({ nEstimators: 5 }), binary, { skip: reweighting }),
  // A perfect member ends boosting: its own stop test, so converged.
  estimatorCase('adaBoostClassifier:perfect-member', () => E.adaBoostClassifier({ nEstimators: 5 }), separable, {
    skip: reweighting,
  }),
  estimatorCase('adaBoostRegressor', () => E.adaBoostRegressor({ nEstimators: 5 }), regression, {
    randomSteps: true,
    skip: reweighting,
  }),
  estimatorCase('rusBoostClassifier', () => E.rusBoostClassifier({ nEstimators: 5 }), binary, { skip: reweighting }),
  estimatorCase('baggingClassifier', () => E.baggingClassifier({ nEstimators: 5 }), binary, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('baggingRegressor', () => E.baggingRegressor({ nEstimators: 5 }), regression, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('balancedBaggingClassifier', () => E.balancedBaggingClassifier({ nEstimators: 5 }), binary, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('easyEnsembleClassifier', () => E.easyEnsembleClassifier({ nEstimators: 3 }), binary, {
    skip: reweighting,
  }),
  estimatorCase('balancedRandomForestClassifier', () => E.balancedRandomForestClassifier({ nEstimators: 5 }), binary, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('randomForestClassifier', () => E.randomForestClassifier({ nEstimators: 5 }), binary, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('randomForestRegressor', () => E.randomForestRegressor({ nEstimators: 5 }), regression, {
    randomSteps: true,
    skip: independent,
    failure: failureFixture(() => algorithmOf(E.randomForestRegressor({ nEstimators: 5 }), hugeRegression)),
  }),
  estimatorCase('extraTreesClassifier', () => E.extraTreesClassifier({ nEstimators: 5 }), binary, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('extraTreesRegressor', () => E.extraTreesRegressor({ nEstimators: 5 }), regression, {
    randomSteps: true,
    skip: independent,
  }),
  estimatorCase('randomTreesEmbedding', () => E.randomTreesEmbedding({ nEstimators: 5 }), unlabelled, {
    randomSteps: true,
    skip: { R3: 'random splits fit nothing: there is no objective and no stop test' },
  }),
  estimatorCase('quantileForest', () => E.quantileForest({ nEstimators: 5 }), regression, {
    skip: independent,
  }),
  estimatorCase('explainableBoostingRegressor', () => E.explainableBoostingRegressor({ rounds: 5 }), regression, {
    skip: count,
    failure: failureFixture(() => algorithmOf(E.explainableBoostingRegressor({ rounds: 5 }), hugeRegression)),
  }),
  estimatorCase('explainableBoostingClassifier', () => E.explainableBoostingClassifier({ rounds: 5 }), binary, {
    skip: count,
  }),
  estimatorCase('gradientBoostingRegressor', () => E.gradientBoostingRegressor({ nEstimators: 5 }), regression, {
    skip: count,
    failure: failureFixture(() => algorithmOf(E.gradientBoostingRegressor({ nEstimators: 5 }), hugeRegression)),
  }),
  // Early stopping is the booster's own stop test: it ends converged, with the reason (the end-status rule).
  estimatorCase(
    'gradientBoostingRegressor:early-stopping',
    () =>
      E.gradientBoostingRegressor({ nEstimators: 60, nIterNoChange: 2, validationFraction: 0.25, learningRate: 0.5 }),
    regression,
    { skip: count },
  ),
  estimatorCase('gradientBoostingClassifier', () => E.gradientBoostingClassifier({ nEstimators: 5 }), binary, {
    skip: count,
  }),
  estimatorCase('gradientBoostingSurvival', () => E.gradientBoostingSurvival({ nEstimators: 5 }), survival, {
    skip: count,
  }),
  estimatorCase(
    'histGradientBoostingRegressor',
    () => E.histGradientBoostingRegressor({ nEstimators: 5 }),
    regression,
    {
      skip: count,
      failure: failureFixture(() => algorithmOf(E.histGradientBoostingRegressor({ nEstimators: 5 }), hugeRegression)),
    },
  ),
  estimatorCase('histGradientBoostingClassifier', () => E.histGradientBoostingClassifier({ nEstimators: 5 }), binary, {
    skip: count,
  }),
  estimatorCase('ngboost', () => E.ngboost({ nEstimators: 5 }), regression, {
    skip: count,
    failure: failureFixture(() => algorithmOf(E.ngboost({ nEstimators: 5 }), hugeRegression)),
  }),
  estimatorCase('votingClassifier', () => E.votingClassifier({ estimators: bases() }), binary, { skip: independent }),
  estimatorCase('votingRegressor', () => E.votingRegressor({ estimators: regressors() }), regression, {
    skip: independent,
    failure: failureFixture(() => algorithmOf(E.votingRegressor({ estimators: regressors() }), hugeRegression)),
  }),
  estimatorCase('stackingClassifier', () => E.stackingClassifier({ estimators: bases(), cv: 3 }), binary, {
    skip: independent,
  }),
  estimatorCase('stackingRegressor', () => E.stackingRegressor({ estimators: regressors(), cv: 3 }), regression, {
    skip: independent,
    failure: failureFixture(() =>
      algorithmOf(E.stackingRegressor({ estimators: regressors(), cv: 3 }), hugeRegression),
    ),
  }),
  // a function that runs cyclic boosting in a single call
  pathCase('explainableBoosting', (tracer, policy) => E.explainableBoosting(regression, { rounds: 5, tracer, policy })),
  estimatorCase('trAdaBoostClassifier', () => E.trAdaBoostClassifier({ rounds: 5 }), transfer, { skip: reweighting }),
]

/** Indexed methods of ensembles with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
