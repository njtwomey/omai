/**
 * Multilabel classification over any binary base classifier: binary relevance (one classifier per label, independently),
 * classifier chains (each label's classifier also sees the earlier labels, so dependences between labels are learnt)
 * and the label powerset (every distinct combination of labels is one class of a multiclass problem). Targets are a
 * 0/1 matrix `[n, labels]`; `predict` gives a matrix of the same shape and `score` is the subset accuracy. Each is an
 * estimator on the iterative base that solves one problem per step.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { type Chain, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type Estimator, type Holding, holding, type LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, takeData } from '../estimator/validation.ts'
import { fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { matrix, type StagedState, stagedAlgorithm } from './_staged.ts'
import { POWERSET_PREDICT, type PowersetPredictChannels, PROBLEM_FIT, type ProblemFitChannels } from './channels.ts'
import {
  type ChainMethod,
  independentOutputs,
  type OutputsEstimator,
  type OutputsHyper,
  outputChain,
} from './multioutput.ts'

/**
 * Binary relevance (`sklearn.multiclass.OneVsRestClassifier` on a label matrix, `skmultilearn`'s BinaryRelevance): one
 * base classifier per label, fitted independently on that label's column. `predictProba` gives the marginal
 * probability of each label `[m, labels]`. A label that is constant in the training data is predicted as that
 * constant.
 *
 * @param estimator - The binary base classifier.
 * @returns The estimator.
 * @index estimator Multilabel: one classifier per label.
 * @example
 * ```ts
 * import { binaryRelevance, kNeighboursClassifier } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const f = binaryRelevance({ estimator: kNeighboursClassifier({ nNeighbors: 1 }) }).fit({ x, y: [[1, 0], [1, 0], [0, 1], [1, 1]] })
 * toArray(f.predict([[0.4], [10.6]])) // => [[1, 0], [1, 1]]
 * ```
 */
export function binaryRelevance<E extends Estimator>(options: { readonly estimator: E }): Holding<OutputsEstimator, E> {
  checkOptions('binary-relevance', options, { estimator: 'any' })
  const { estimator } = options
  return independentOutputs('binary-relevance', estimator, 'classification')
}

/**
 * Classifier chains (`sklearn.multioutput.ClassifierChain`, Read et al.): the labels are fitted in `order`, each
 * classifier seeing the features and the true earlier labels; at prediction time it sees the chain's own earlier
 * outputs (hard predictions by default, or probabilities or decision values with `chainMethod`). The order
 * matters, so it is a knob: a permutation, or `'random'` from the run's key.
 *
 * @param estimator - The binary base classifier.
 * @param options - `order` and `chainMethod`.
 * @returns The estimator.
 * @reference J. Read, B. Pfahringer, G. Holmes and E. Frank, Classifier chains for multi-label classification,
 * Machine Learning 85 (2011).
 * @index estimator Multilabel: a chain of classifiers over the labels.
 * @example
 * ```ts
 * import { classifierChain, kNeighboursClassifier } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const f = classifierChain({ estimator: kNeighboursClassifier({ nNeighbors: 1 }), order: [1, 0] }).fit({ x, y: [[1, 0], [1, 0], [0, 1], [1, 1]] })
 * toArray(f.predict([[0.4], [10.6]])) // => [[1, 0], [1, 1]]
 * ```
 */
export function classifierChain<E extends Estimator>({
  estimator,
  ...options
}: { readonly order?: OutputsHyper['order']; readonly chainMethod?: ChainMethod } & { readonly estimator: E }): Holding<
  OutputsEstimator,
  E
> {
  checkOptions(
    'classifier-chain',
    { ...options, estimator },
    { order: 'any', chainMethod: ['predict', 'predict_proba', 'decision_function'], estimator: 'any' },
  )
  return outputChain('classifier-chain', estimator, 'classification', options)
}

/** The hyperparameters of {@link labelPowerset}. */
export interface LabelPowersetHyper {
  readonly estimator: Estimator
  /** A combination with fewer training rows than this is pruned (default 1: none is). */
  readonly minCount: number
  /** How many kept subsets of a pruned row's labels are added back as rows of their own (default 0: none). */
  readonly reintroduce: number
}

/**
 * The plan of the label powerset: the combinations kept, in lexicographic order, and how many training rows were
 * pruned and how many were added back as subsets.
 */
export type LabelPowersetPlan = {
  readonly combinations: number[][]
  readonly prunedRows: number
  readonly reintroducedRows: number
}

/** The fitted parameters of the label powerset. */
export type LabelPowersetParams = {
  readonly nLabels: number
  readonly nFeatures: number
  readonly plan: LabelPowersetPlan
  readonly models: Json[]
}

/** The answers of a label powerset's query: the labels, and each label's probability when the base gives them. */
export interface LabelPowersetAnswers {
  readonly predicted: Tensor
  readonly proba?: Tensor
}

/**
 * A label powerset with typed observables: a query reports the combination the base chose and, when it gives
 * probabilities, that of every combination. Nothing is recorded unless switched on.
 */
export type LabelPowersetEstimator = ObservableEstimator<
  LabelPowersetHyper,
  StagedState<LabelPowersetPlan>,
  LabelPowersetParams,
  LabelPowersetVerbs,
  never,
  LabelPowersetAnswers,
  ProblemFitChannels,
  PowersetPredictChannels
>

/** What a fitted label powerset offers. */
export interface LabelPowersetVerbs {
  readonly nFeaturesIn: number
  /** The combination of labels most probable for each row, `[m, labels]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The marginal probability of each label, `[m, labels]`, from the probabilities of the combinations. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The probability of each combination of the plan, `[m, combinations]`. */
  readonly predictCombinations: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

function labelMatrix(data: LearnData): ReturnType<typeof matrixView> {
  if (data.y === undefined) throw new OmaiError('value', 'labelPowerset: needs a label matrix y [n, labels]')
  return matrixView(data.y, 'labelPowerset')
}

/**
 * The rows the base classifier is trained on, and the combination (an index into `combinations`) of each. A combination
 * with fewer than `minCount` rows is pruned; its rows are dropped, or with `reintroduce` above 0 each is replaced by
 * copies carrying a kept combination that is a subset of its labels: the largest such subsets first, then the most
 * frequent, up to `reintroduce` of them (strategy A of Read, Pfahringer and Holmes 2008).
 */
function prunedRows(
  rows: readonly (readonly number[])[],
  minCount: number,
  reintroduce: number,
): {
  readonly combinations: number[][]
  readonly rows: number[]
  readonly classes: number[]
  readonly pruned: number
  readonly added: number
} {
  const counts = new Map<string, { readonly combination: number[]; count: number }>()
  for (const row of rows) {
    const entry = counts.get(row.join(','))
    if (entry === undefined) counts.set(row.join(','), { combination: [...row], count: 1 })
    else entry.count++
  }
  const lexicographic = (a: readonly number[], b: readonly number[]): number => {
    for (let j = 0; j < a.length; j++) if (a[j] !== b[j]) return (a[j] ?? 0) - (b[j] ?? 0)
    return 0
  }
  const kept = [...counts.values()]
    .filter((e) => e.count >= minCount)
    .sort((a, b) => lexicographic(a.combination, b.combination))
  if (kept.length === 0)
    throw new OmaiError(
      'value',
      `labelPowerset: every combination of labels has fewer than minCount = ${minCount} rows`,
    )
  const combinations = kept.map((e) => e.combination)
  const index = new Map(combinations.map((c, i) => [c.join(','), i]))
  const size = (c: readonly number[]): number => c.reduce((a, b) => a + b, 0)
  const outRows: number[] = []
  const classes: number[] = []
  let pruned = 0
  let added = 0
  rows.forEach((row, r) => {
    const own = index.get(row.join(','))
    if (own !== undefined) {
      outRows.push(r)
      classes.push(own)
      return
    }
    pruned++
    const subsets = kept
      .map((e, i) => ({
        i,
        size: size(e.combination),
        count: e.count,
        ok: e.combination.every((v, j) => v <= (row[j] ?? 0)),
      }))
      .filter((s) => s.ok)
      .sort((a, b) => b.size - a.size || b.count - a.count || a.i - b.i)
      .slice(0, reintroduce)
    for (const s of subsets) {
      outRows.push(r)
      classes.push(s.i)
      added++
    }
  })
  return { combinations, rows: outRows, classes, pruned, added }
}

/**
 * The label powerset (Tsoumakas and Katakis): each distinct combination of labels in the training data is a class of
 * one multiclass problem for the base classifier, so label dependences are captured exactly, at the price of only ever
 * predicting combinations seen in training. `predictProba` marginalises the combinations' probabilities to labels.
 * With `minCount` the rare combinations are pruned (the pruned sets of Read, Pfahringer and Holmes), which keeps the
 * number of classes small when there are many label combinations, each seen once or twice; `reintroduce` then gives the
 * rows of a pruned combination back as rows of the kept combinations inside it, so their labels still count.
 *
 * @param estimator - The multiclass base classifier (with `predictProba` for the marginals).
 * @param options - `minCount` (default 1, nothing pruned) and `reintroduce` (default 0).
 * @returns The estimator.
 * @throws OmaiError with code `value` when `minCount` is above the count of every combination, or `reintroduce` is negative.
 * @reference G. Tsoumakas and I. Katakis, Multi-label classification: an overview, International Journal of Data
 * Warehousing and Mining 3 (2007).
 * @index estimator Multilabel: each label combination as one class.
 * @example
 * ```ts
 * import { labelPowerset, kNeighboursClassifier } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const f = labelPowerset({ estimator: kNeighboursClassifier({ nNeighbors: 1 }) }).fit({ x, y: [[1, 0], [1, 0], [0, 1], [1, 1]] })
 * toArray(f.predict([[0.4], [11.6]])) // => [[1, 0], [1, 1]]
 * const rare = labelPowerset({ estimator: kNeighboursClassifier({ nNeighbors: 1 }), minCount: 2 }).fit({ x, y: [[1, 0], [1, 0], [0, 1], [1, 1]] })
 * rare.params.plan.combinations // => [[1, 0]]
 * rare.params.plan.prunedRows // => 2
 * ```
 */
export function labelPowerset<E extends Estimator>({
  estimator,
  ...options
}: { readonly minCount?: number; readonly reintroduce?: number } & { readonly estimator: E }): Holding<
  LabelPowersetEstimator,
  E
> {
  checkOptions(
    'label-powerset',
    { ...options, estimator },
    { minCount: 'number', reintroduce: 'number', estimator: 'any' },
  )
  const hyper: LabelPowersetHyper = {
    estimator,
    minCount: options.minCount ?? 1,
    reintroduce: options.reintroduce ?? 0,
  }
  // The queries and the verbs of one set of parameters read the same revived base.
  const readings = new WeakMap<LabelPowersetParams, PowersetReading>()
  const readingOf = (p: LabelPowersetParams, h: LabelPowersetHyper): PowersetReading => {
    let reading = readings.get(p)
    if (reading === undefined) {
      reading = powersetReading(p, h)
      readings.set(p, reading)
    }
    return reading
  }
  return holding(
    observable<
      LabelPowersetHyper,
      StagedState<LabelPowersetPlan>,
      LabelPowersetParams,
      LabelPowersetVerbs,
      never,
      LabelPowersetAnswers,
      ProblemFitChannels,
      PowersetPredictChannels
    >(
      {
        channels: { fit: PROBLEM_FIT, predict: POWERSET_PREDICT },
        chain: (p, h) => readingOf(p, h).chain,
        name: 'label-powerset',
        kind: 'other',
        defaults: hyper,
        algorithm: (data, h) => {
          if (!Number.isInteger(h.minCount) || h.minCount < 1)
            throw new OmaiError('value', `labelPowerset: minCount must be a positive integer, got ${h.minCount}`)
          if (!Number.isInteger(h.reintroduce) || h.reintroduce < 0)
            throw new OmaiError(
              'value',
              `labelPowerset: reintroduce must be a non-negative integer, got ${h.reintroduce}`,
            )
          const y = labelMatrix(data)
          const rows = Array.from({ length: y.n }, (_, i) => Array.from(y.data.subarray(i * y.d, (i + 1) * y.d)))
          const plan = prunedRows(rows, h.minCount, h.reintroduce)
          // The rows the base trains on: all of them as they are, unless some were pruned or reintroduced.
          const whole = plan.pruned === 0
          return stagedAlgorithm<LabelPowersetPlan>(h.estimator, {
            name: 'label-powerset',
            plan: () => ({ combinations: plan.combinations, prunedRows: plan.pruned, reintroducedRows: plan.added }),
            total: () => 1,
            stage: () => ({
              ...(whole ? data : takeData(data, plan.rows)),
              y: matrix(plan.classes, [plan.classes.length]),
            }),
          })
        },
        maxSteps: () => 1,
        params: (s, data) => ({
          nLabels: labelMatrix(data).d,
          nFeatures: matrixView(data.x, 'labelPowerset').d,
          plan: s.plan,
          models: s.models,
        }),
        verbs: (p, h, chain) => {
          const { verbs, gives } = readingOf(p, h)
          return {
            ...verbs,
            predict: (x) => chain(x).answers.predicted(),
            ...(gives ? { predictProba: (x) => chain(x).answers.proba?.() as Tensor } : {}),
          }
        },
      },
      hyper,
    ),
    'estimator',
    estimator,
  )
}

/** The verbs of a fitted label powerset, and its queries as steps. */
interface PowersetReading {
  readonly verbs: LabelPowersetVerbs
  /** Whether the base gives probabilities. */
  readonly gives: boolean
  readonly chain: Chain<LabelPowersetAnswers, PowersetPredictChannels>
}

function powersetReading(p: LabelPowersetParams, h: LabelPowersetHyper): PowersetReading {
  const fitted = h.estimator.revive(p.models[0] as Json)
  const combos = p.plan.combinations
  const L = p.nLabels
  const classes = fitted.classes ?? combos.map((_, i) => i)
  const probabilities = (x: TensorLike): { readonly n: number; readonly p: Float64Array } => {
    const pr = (fitted.predictProba as (x: TensorLike) => Tensor | undefined)?.(x)
    if (pr === undefined) throw new OmaiError('value', 'labelPowerset: the base estimator has no predictProba')
    const flat = toFlat(pr)
    const k = pr.shape[1] ?? classes.length
    const out = new Float64Array((flat.length / k) * combos.length)
    for (let r = 0; r < flat.length / k; r++)
      classes.forEach((cls, c) => {
        out[r * combos.length + cls] = flat[r * k + c] ?? 0
      })
    return { n: flat.length / k, p: out }
  }
  const chosen = (x: TensorLike): number[] => toFlat((fitted.predict as (x: TensorLike) => Tensor)(x))
  const labelled = (labels: readonly number[]): Tensor => {
    const out = new Float64Array(labels.length * L)
    labels.forEach((cls, r) => {
      for (let j = 0; j < L; j++) out[r * L + j] = combos[cls]?.[j] ?? 0
    })
    return matrix(out, [labels.length, L])
  }
  const predict = (x: TensorLike): Tensor => labelled(chosen(x))
  /** The probability of each label: the combinations that hold it, summed. */
  const marginals = ({ n, p: pc }: ReturnType<typeof probabilities>): Tensor => {
    const out = new Float64Array(n * L)
    for (let r = 0; r < n; r++)
      combos.forEach((combo, c) => {
        for (let j = 0; j < L; j++)
          out[r * L + j] = (out[r * L + j] ?? 0) + (pc[r * combos.length + c] ?? 0) * (combo[j] ?? 0)
      })
    return matrix(out, [n, L])
  }
  const gives = fitted.predictProba !== undefined
  const chain: Chain<LabelPowersetAnswers, PowersetPredictChannels> = (x, step) => {
    const labels = step('combination', () => chosen(x))
    const combinations = step('probabilities', () => probabilities(x))
    return {
      answers: {
        predicted: step('predicted', () => labelled(labels())),
        ...(gives ? { proba: step('proba', () => marginals(combinations())) } : {}),
      },
      channels: {
        'query/combination': step(
          'query/combination',
          () => fromStorage(Int32Array.from(labels()), [labels().length], 'int32') as Tensor<'int32'>,
        ),
        'query/combinations': step('query/combinations', () =>
          gives ? (matrix(combinations().p, [combinations().n, combos.length]) as Tensor<'float64'>) : null,
        ),
      },
    }
  }
  const verbs: LabelPowersetVerbs = {
    nFeaturesIn: p.nFeatures,
    predict,
    predictProba: (x) => marginals(probabilities(x)),
    predictCombinations: (x) => {
      const { n, p: pc } = probabilities(x)
      return matrix(pc, [n, combos.length])
    },
    score: (data) => {
      const pred = toFlat(predict(data.x))
      const truth = labelMatrix(data)
      let hits = 0
      for (let i = 0; i < truth.n; i++) {
        let all = true
        for (let j = 0; j < L; j++) if (pred[i * L + j] !== truth.data[i * L + j]) all = false
        if (all) hits++
      }
      return hits / truth.n
    },
  }
  return { verbs, gives, chain }
}
