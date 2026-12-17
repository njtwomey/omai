/**
 * The table of the observability test of fairness: one row per algorithm and one for each function that fits, searches or
 * plays rounds in a single call. The data are twelve rows of one or two features in two groups, the classifier of the
 * reductions a threshold at the mean of the first feature, and the failures features that are not numbers. Not part of the
 * public API: `lib/fairness/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as fairness from '../lib/fairness/index.ts'
import { defineEstimator, matrixView, NOTHING_TO_OBSERVE } from '../lib/learn/index.ts'
import { tensor } from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

const x = [[0], [1], [2], [3], [0.5], [1.5], [2.5], [3.5], [0.2], [1.2], [2.2], [3.2]]
const labels = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
const groups = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
const data = { x, labels, groups }
const lost = [[Number.NaN], [1], [2], [3], [0.5], [1.5], [2.5], [3.5], [0.2], [1.2], [2.2], [3.2]]
const two = x.map((row, i) => [row[0] as number, groups[i] as number])
const lostTwo = lost.map((row, i) => [row[0] as number, groups[i] as number])
const scores = [0.9, 0.7, 0.6, 0.3, 0.55, 0.45, 0.4, 0.1, 0.8, 0.2, 0.65, 0.35]

// A threshold classifier on the first feature, at the mean of the rows it is given.
const stump = defineEstimator(
  {
    name: 'stump',
    kind: 'classifier',
    channels: NOTHING_TO_OBSERVE,
    fit: (d) => {
      const m = matrixView(d.x, 'stump')
      let s = 0
      for (let i = 0; i < m.n; i++) s += m.data[i * m.d] ?? 0
      return { t: s / m.n }
    },
    methods: (p) => ({
      classes: [0, 1],
      predict: (z) => {
        const m = matrixView(z, 'stump')
        return tensor(Array.from({ length: m.n }, (_, i) => ((m.data[i * m.d] ?? 0) > p.t ? 1 : 0)))
      },
    }),
  },
  {},
)

const algorithms: ObservableCase[] = [
  solverCase(
    'exponentiatedGradientAlgorithm',
    () => fairness.exponentiatedGradientAlgorithm(stump, data, { iterations: 8 }),
    { skip: { 'R3.stop': 'it stops on the duality gap, which is not a quantity' } },
  ),
  solverCase('gridReductionAlgorithm', () => fairness.gridReductionAlgorithm(stump, data, { gridSize: 5 }), {
    skip: { 'R3.stop': 'it fits every point of a fixed grid: it has no stop test' },
  }),
  solverCase(
    'fairRepresentationAlgorithm',
    () => fairness.fairRepresentationAlgorithm(x, labels, groups, { prototypes: 2 }),
    {
      failure: failureFixture(() => fairness.fairRepresentationAlgorithm(lost, labels, groups, { prototypes: 2 })),
    },
  ),
  solverCase('adversarialDebiasingAlgorithm', () => fairness.adversarialDebiasingAlgorithm(two, labels, groups), {
    steps: 12,
    skip: {
      'R3.objective': 'two players: the predictor steps along a projected gradient, which descends no one function',
    },
    failure: failureFixture(() => fairness.adversarialDebiasingAlgorithm(lostTwo, labels, groups)),
  }),
  solverCase(
    'gerryFairAlgorithm',
    () =>
      fairness.gerryFairAlgorithm(
        two,
        two.map((row) => [row[1] as number]),
        labels,
        { iterations: 6 },
      ),
    {
      skip: { 'R3.stop': 'fictitious play for a fixed number of rounds: it has no stop test' },
      failure: failureFixture(() =>
        fairness.gerryFairAlgorithm(
          lostTwo,
          lostTwo.map((row) => [row[1] as number]),
          labels,
          { iterations: 6 },
        ),
      ),
    },
  ),
]

const calls: ObservableCase[] = [
  pathCase('exponentiatedGradientReduction', (tracer, policy) =>
    fairness.exponentiatedGradientReduction(stump, data, { iterations: 8, tracer, policy }),
  ),
  pathCase('gridReduction', (tracer, policy) => fairness.gridReduction(stump, data, { gridSize: 5, tracer, policy })),
  pathCase('learnFairRepresentation', (tracer, policy) =>
    fairness.learnFairRepresentation(x, labels, groups, { prototypes: 2, maxIterations: 20, tracer, policy }),
  ),
  pathCase('prejudiceRemover', (tracer, policy) =>
    fairness.prejudiceRemover(x, labels, groups, { maxIterations: 20, tracer, policy }),
  ),
  pathCase('adversarialDebiasing', (tracer, policy) =>
    fairness.adversarialDebiasing(two, labels, groups, { steps: 12, tracer, policy }),
  ),
  pathCase('fairConstrainedLogistic', (tracer, policy) =>
    fairness.fairConstrainedLogistic(x, labels, groups, { maxIterations: 20, tracer, policy }),
  ),
  pathCase('gerryFairClassifier', (tracer, policy) =>
    fairness.gerryFairClassifier(
      two,
      two.map((row) => [row[1] as number]),
      labels,
      { iterations: 6, tracer, policy },
    ),
  ),
  pathCase('metaFairClassifier', (tracer, policy) =>
    fairness.metaFairClassifier(scores, groups, { grid: 11, tracer, policy }),
  ),
  pathCase('rejectOptionClassification', (tracer, policy) =>
    fairness.rejectOptionClassification(scores, labels, groups, {
      thresholds: [0.1, 0.9, 5],
      margins: 4,
      tracer,
      policy,
    }),
  ),
  pathCase('optimiseThresholds', (tracer, policy) =>
    fairness.optimiseThresholds(scores, labels, groups, { gridSize: 20, tracer, policy }),
  ),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = [...algorithms, ...calls]

/** Exports with no case, and why: none of fairness's indexed algorithms is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
