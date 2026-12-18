/**
 * The table of the observability test of rules: one row per indexed algorithm and estimator and the other stepped rule
 * searches. The data are twelve rows of two features and two classes. Not part of the public API:
 * `lib/rules/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as R from '../lib/rules/index.ts'
import { arange, greater, mod, mul, stack, where } from '../lib/tensor/index.ts'
import { estimatorCase, type ObservableCase, solverCase } from '../lib/trace/index.ts'

const i = arange(12)
const x = stack([mod(i, 4), mod(mul(i, 5), 7)], 1)
const y = where(greater(mod(i, 4), 1), 1, 0)
const data = { x, y }

// A rule search adds or tries one of a finite set of rules per step: there is no first-order measure to stop on.
const combinatorial = { 'R3.stop': 'a combinatorial search: there is no first-order test' }
// A covering learner adds one rule at a time by a local quality and minimises nothing over the rule set.
const covering = { R3: 'it adds one rule at a time by a local quality measure: nothing is optimised over the set' }

/** The cases of rules. */
export const cases: readonly ObservableCase[] = [
  solverCase('coveringAlgorithm', () => R.coveringAlgorithm(data), { steps: 60, skip: covering }),
  solverCase('coveringAlgorithm:prism', () => R.coveringAlgorithm(data, { mode: 'prism' }), {
    steps: 60,
    skip: covering,
  }),
  solverCase('ripperAlgorithm', () => R.ripperAlgorithm(data), { steps: 200, skip: combinatorial }),
  solverCase('oneRAlgorithm', () => R.oneRAlgorithm(data), { steps: 10, skip: combinatorial }),
  solverCase('decisionTableAlgorithm', () => R.decisionTableAlgorithm(data), { steps: 10, skip: combinatorial }),
  solverCase('corelsAlgorithm', () => R.corelsAlgorithm(data, { minSupport: 0.2 }), {
    steps: 300,
    skip: combinatorial,
  }),
  solverCase('bayesianRuleListAlgorithm', () => R.bayesianRuleListAlgorithm(data, { minSupport: 0.2 }), {
    randomSteps: true,
    steps: 50,
    skip: combinatorial,
  }),
  estimatorCase('cn2Classifier', () => R.cn2Classifier(), data, { steps: 60, skip: covering }),
  estimatorCase('prismClassifier', () => R.prismClassifier(), data, { steps: 60, skip: covering }),
  estimatorCase('ripperClassifier', () => R.ripperClassifier(), data, {
    steps: 200,
    skip: combinatorial,
  }),
  estimatorCase('oneRClassifier', () => R.oneRClassifier(), data, { steps: 10, skip: combinatorial }),
  estimatorCase('decisionTableClassifier', () => R.decisionTableClassifier(), data, {
    steps: 10,
    skip: combinatorial,
  }),
  estimatorCase('corelsClassifier', () => R.corelsClassifier({ minSupport: 0.2 }), data, {
    steps: 300,
    skip: combinatorial,
  }),
  estimatorCase('bayesianRuleListClassifier', () => R.bayesianRuleListClassifier({ steps: 50 }), data, {
    randomSteps: true,
    steps: 50,
    skip: combinatorial,
  }),
]

/** Indexed methods of rules with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
