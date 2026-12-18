/**
 * The table of the observability test of causal: one row per indexed algorithm, the entropy-balancing solver run and the
 * one-call estimators that take a tracer. The data are sixty units with two covariates, and a panel of five donors over eight periods. Not part of the public API:
 * `lib/causal/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as C from '../lib/causal/index.ts'
import { add, arange, cos, greater, mul, sin, stack, toFlat, where } from '../lib/tensor/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

const i = arange(60)
const x = stack([sin(i), cos(mul(i, 2))], 1)
const treatment = where(greater(sin(mul(i, 5)), 0), 1, 0)
const outcome = add(sin(i), mul(treatment, add(cos(mul(i, 2)), 1)))
const data = { x, treatment, outcome }
// The data check refuses outcomes that are not numbers; these are finite and their squares are not.
const lost = { x, treatment, outcome: mul(outcome, 1e200) }

const t = arange(8)
const donors = stack(
  [1, 2, 3, 4, 5].map((k) => add(sin(mul(t, k)), k)),
  1,
)
const panel = { treated: toFlat(add(mul(t, 0.5), 2)), donors: toFlat(donors), donorCount: 5, start: 5 }
const moments = toFlat(x)

// Each of these fits or grows one of a set number of things per step: there is no objective and no stop test.
const counted = { R3: 'it does one of a set number of things per step: nothing is optimised' }

/** The cases of causal. */
export const cases: readonly ObservableCase[] = [
  solverCase('causalForestAlgorithm', () => C.causalForestAlgorithm(data, { trees: 4 }), {
    randomSteps: true,
    steps: 4,
    skip: counted,
  }),
  solverCase('doubleMachineLearningAlgorithm', () => C.doubleMachineLearningAlgorithm(data, { folds: 3 }), {
    steps: 3,
    skip: counted,
    failure: failureFixture(() => C.doubleMachineLearningAlgorithm(lost, { folds: 3 })),
  }),
  solverCase('placeboInSpaceAlgorithm', () => C.placeboInSpaceAlgorithm(panel), { steps: 5, skip: counted }),
  solverCase('entropyBalancingAlgorithm', () => C.entropyBalancingAlgorithm(moments, 2, [0.1, 0.1]), { steps: 40 }),
  solverCase('policyTreeAlgorithm', () => C.policyTreeAlgorithm(x, stack([outcome, mul(outcome, 0.5)], 1)), {
    steps: 3,
    skip: counted,
  }),
  estimatorCase('causalPolicyTree', () => C.causalPolicyTree(), data, { startOnly: true, skip: counted }),
  pathCase('policyTree', (tracer, policy) =>
    C.policyTree(x, stack([outcome, mul(outcome, 0.5)], 1), { tracer, policy }),
  ),
  pathCase('causalForest', (tracer, policy) => C.causalForest(data, { trees: 4, tracer, policy })),
  pathCase('doubleMachineLearning', (tracer, policy) => C.doubleMachineLearning(data, { folds: 3, tracer, policy })),
  pathCase('placeboInSpace', (tracer, policy) => C.placeboInSpace(panel, { tracer, policy })),
  pathCase('entropyBalancing', (tracer, policy) => C.entropyBalancing(data, { estimand: 'ate', tracer, policy })),
  pathCase('tmle', (tracer, policy) => C.tmle(data, { tracer, policy })),
]

/** Indexed methods of causal with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
