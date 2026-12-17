/**
 * Multiclass reductions over any base estimator: one-versus-rest, one-versus-one, error-correcting output codes and
 * (ensembles of) nested dichotomies. Each reduces the problem to binary ones that the base fits, and each is an
 * estimator on the iterative base that solves one binary problem per step, logging `solver/problems`, so a session
 * shows the per-class boundaries arriving and `fittedAt(t)` is the classifier built from the problems solved so far.
 * The base is an ordinary `Estimator` (a classifier with a decision function or probabilities); wrapping decides
 * how its scores combine.
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation, uniform } from '../random/index.ts'
import { choice, type DictSpace, dict, real } from '../space/index.ts'
import { fromStorage, stack, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import type { ChannelTable } from '../trace/index.ts'
import { accuracyOf, type ScoreClassifierVerbs } from './_classify.ts'
import { confidence, hasDecision, matrix, predicted, type StagedState, stagedAlgorithm } from './_staged.ts'
import { type Chain, type ObservableEstimator, observable } from './bases/observable.ts'
import {
  ONE_VS_ONE_PREDICT,
  type OneVsOnePredictChannels,
  OUTPUT_CODE_PREDICT,
  type OutputCodePredictChannels,
  PROBLEM_FIT,
  PROBLEM_PREDICT,
  type ProblemFitChannels,
  type ProblemPredictChannels,
} from './channels.ts'
import { pairwiseCoupling } from './coupling.ts'
import { type Estimator, type Fitted, type Holding, holding, type LearnData } from './estimator.ts'
import { encodeLabels, matrixView, rowsOf, takeData } from './validation.ts'

/** The hyperparameters every reduction has: the base estimator that fits the binary problems. */
export interface MulticlassHyper {
  readonly estimator: Estimator
}

/** The fitted parameters of a reduction: the classes, the plan of its problems and the base's parameters for each solved. */
export type MulticlassParams<Plan extends Json> = {
  readonly classes: number[]
  readonly plan: Plan
  readonly models: Json[]
}

/** The answers of a reduction's query: the label, and the class probabilities when the bases give them. */
export interface MulticlassAnswers {
  readonly predicted: Tensor
  readonly proba?: Tensor
}

/**
 * A reduction with typed observables: its fit reports the problems solved, a query what each binary model says.
 * Nothing is recorded unless switched on.
 */
export type MulticlassEstimator<H extends MulticlassHyper, Plan extends Json, Q> = ObservableEstimator<
  H,
  StagedState<Plan>,
  MulticlassParams<Plan>,
  MulticlassVerbs,
  never,
  MulticlassAnswers,
  ProblemFitChannels,
  Q
>

/** What a fitted reduction offers. */
export interface MulticlassVerbs extends Omit<ScoreClassifierVerbs, 'predictProba' | 'predictLogProba'> {
  /** The class probabilities, when the base gives them. */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** The problems solved (and so the base's fitted values, in the plan's order). */
  readonly nProblems: number
  /** `[m, k, k]`: of `oneVsOne` over a base with probabilities, the row class against the column class. */
  readonly pairwiseProbabilities?: (x: TensorLike) => Tensor
}

type Problem = { readonly rows?: readonly number[]; readonly labels: ArrayLike<number> }

function stageOf(data: LearnData, p: Problem): LearnData {
  const base = p.rows === undefined ? data : takeData(data, p.rows)
  return { ...base, y: matrix(p.labels, [p.labels.length]) }
}

/** Shared pieces of the reductions: the classes and codes of the data, and the fitted bases of some parameters. */
function setup(data: LearnData, who: string): { readonly classes: readonly number[]; readonly codes: Int32Array } {
  const { classes, codes } = encodeLabels(data.y ?? [], who, rowsOf(data.x))
  if (classes.length < 2) throw new OmaiError('value', `${who}: needs at least two classes`)
  return { classes, codes }
}

const revived = (estimator: Estimator, models: readonly Json[]): Fitted[] => models.map((m) => estimator.revive(m))

/** The queries of a fitted reduction, and what its verbs need beside them. */
interface Reading<Q> {
  readonly d: number
  /** Whether the bases give probabilities, so that the reduction does. */
  readonly proba: boolean
  readonly decision: (x: TensorLike) => Tensor
  readonly chain: Chain<MulticlassAnswers, Q>
  readonly pairwise?: (x: TensorLike) => Tensor
}

/** The confidences of the bases for some rows, one column per problem, `[queries, problems]`. */
function problemsOf(q: { readonly n: number; readonly c: readonly Float64Array[] }): {
  readonly values: Tensor<'float64'>
} {
  return {
    values: stack(
      q.c.map((col) => fromStorage(col, [q.n], 'float64')),
      1,
    ) as Tensor<'float64'>,
  }
}

function build<Plan extends Json, H extends MulticlassHyper, Q>(
  name: string,
  hyper: H,
  spec: {
    readonly plan: (classes: readonly number[], codes: Int32Array, key: Key, h: H) => Plan
    readonly total: (plan: Plan) => number
    readonly problem: (plan: Plan, index: number, codes: Int32Array) => Problem
    readonly read: (p: MulticlassParams<Plan>, h: H) => Reading<Q>
    readonly channels: ChannelTable<Q>
  },
  space: (h: H) => DictSpace = () => dict({}),
): MulticlassEstimator<H, Plan, Q> {
  // The queries and the verbs of one set of parameters read the same revived bases.
  const readings = new WeakMap<MulticlassParams<Plan>, Reading<Q>>()
  const readingOf = (p: MulticlassParams<Plan>, h: H): Reading<Q> => {
    let reading = readings.get(p)
    if (reading === undefined) {
      reading = spec.read(p, h)
      readings.set(p, reading)
    }
    return reading
  }
  return observable<
    H,
    StagedState<Plan>,
    MulticlassParams<Plan>,
    MulticlassVerbs,
    never,
    MulticlassAnswers,
    ProblemFitChannels,
    Q
  >(
    {
      channels: { fit: PROBLEM_FIT, predict: spec.channels },
      chain: (p, h) => readingOf(p, h).chain,
      name,
      kind: 'classifier',
      defaults: hyper,
      hyperSpace: space,
      algorithm: (data, h) => {
        const { classes, codes } = setup(data, name)
        return stagedAlgorithm<Plan>(h.estimator, {
          name,
          plan: (k) => spec.plan(classes, codes, k, h),
          total: spec.total,
          stage: (plan, index) => stageOf(data, spec.problem(plan, index, codes)),
        })
      },
      maxSteps: (_h, data) => {
        // The number of problems is known only from the plan, so this bound is generous: the algorithm ends itself.
        const k = setup(data, name).classes.length
        return Math.max(64, k * k * 4)
      },
      params: (s, data) => ({ classes: [...setup(data, name).classes], plan: s.plan, models: s.models }),
      verbs: (p, h, chain) => {
        const reading = readingOf(p, h)
        const verbs = finish(
          p,
          reading.d,
          (x) => chain(x).answers.predicted(),
          reading.decision,
          reading.proba ? (x) => chain(x).answers.proba?.() as Tensor : undefined,
        )
        return reading.pairwise === undefined ? verbs : { ...verbs, pairwiseProbabilities: reading.pairwise }
      },
    },
    hyper,
  )
}

function finish(
  p: MulticlassParams<Json>,
  d: number,
  predict: (x: TensorLike) => Tensor,
  decision: (x: TensorLike) => Tensor,
  proba?: (x: TensorLike) => Tensor,
): MulticlassVerbs {
  return {
    classes: p.classes,
    nFeaturesIn: d,
    predict,
    decisionFunction: decision,
    ...(proba === undefined ? {} : { predictProba: proba }),
    nProblems: p.models.length,
    score: accuracyOf(predict),
  }
}

/** One-versus-rest plan: the class index each problem separates from the others. */
export type OneVsRestPlan = { readonly positives: number[] }

/**
 * One-versus-rest (`sklearn.multiclass.OneVsRestClassifier`): one base classifier per class, fitted to separate it
 * from the rest, and the class whose classifier is most confident (its decision function, else its probability)
 * wins. With two classes one classifier suffices, as in scikit-learn. The probabilities are the base's, normalised
 * across classes. In a session, `fittedAt(t)` knows the classes of the first `t + 1` problems; the others score
 * minus infinity.
 *
 * @param estimator - The binary base classifier.
 * @returns The estimator.
 * @index estimator Turn a binary classifier into a multiclass one.
 * @example
 * ```ts
 * import { oneVsRest, linearDiscriminant } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [5], [6], [10], [11]]
 * const f = oneVsRest(linearDiscriminant()).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toFlat(f.predict([[0.5], [5.5], [10.5]])) // => [0, 1, 2]
 * ```
 */
export function oneVsRest<E extends Estimator>(
  estimator: E,
): Holding<MulticlassEstimator<MulticlassHyper, OneVsRestPlan, ProblemPredictChannels>, E> {
  return holding(
    build<OneVsRestPlan, MulticlassHyper, ProblemPredictChannels>(
      'one-vs-rest',
      { estimator },
      {
        plan: (classes) => ({ positives: classes.length === 2 ? [1] : classes.map((_, c) => c) }),
        total: (plan) => plan.positives.length,
        problem: (plan, i, codes) => ({
          labels: Float64Array.from(codes, (c) => (c === plan.positives[i] ? 1 : 0)),
        }),
        channels: PROBLEM_PREDICT,
        read: (p, h) => {
          const fits = revived(h.estimator, p.models)
          const k = p.classes.length
          const d = fits[0]?.nFeaturesIn ?? 0
          const positives = p.plan.positives
          const conf = (x: TensorLike): { readonly n: number; readonly c: Float64Array[] } => {
            const c = fits.map((f) => confidence(f, x))
            return { n: c[0]?.length ?? matrixView(x, 'oneVsRest').n, c }
          }
          const threshold = fits[0] !== undefined && hasDecision(fits[0]) ? 0 : 0.5
          const scores = ({ n, c }: ReturnType<typeof conf>): Float64Array => {
            const out = new Float64Array(n * k).fill(Number.NEGATIVE_INFINITY)
            c.forEach((col, i) => {
              for (let r = 0; r < n; r++) out[r * k + (positives[i] ?? 0)] = col[r] ?? 0
            })
            return out
          }
          const labels = (q: ReturnType<typeof conf>): Tensor => {
            const { n, c } = q
            if (k === 2) {
              return matrix(
                Array.from({ length: n }, (_, r) => p.classes[(c[0]?.[r] ?? 0) > threshold ? 1 : 0] ?? 0),
                [n],
              )
            }
            const s = scores(q)
            return matrix(
              Array.from({ length: n }, (_, r) => p.classes[argmaxOf(s.subarray(r * k, (r + 1) * k))] ?? 0),
              [n],
            )
          }
          const decision = (x: TensorLike): Tensor => {
            const q = conf(x)
            return k === 2 ? matrix(q.c[0] ?? [], [q.n]) : matrix(scores(q), [q.n, k])
          }
          const canProba = fits.length > 0 && fits.every((f) => f.predictProba !== undefined)
          const proba = (x: TensorLike): Tensor => {
            const cols = fits.map((f) => {
              const pr = (f.predictProba as (x: TensorLike) => Tensor)(x)
              const kk = pr.shape[1] ?? 2
              const flat = toFlat(pr)
              return Float64Array.from({ length: flat.length / kk }, (_, r) => flat[r * kk + 1] ?? 0)
            })
            const n = cols[0]?.length ?? 0
            const out = new Float64Array(n * k)
            if (k === 2) {
              for (let r = 0; r < n; r++) {
                out[r * 2] = 1 - (cols[0]?.[r] ?? 0)
                out[r * 2 + 1] = cols[0]?.[r] ?? 0
              }
            } else {
              cols.forEach((col, i) => {
                for (let r = 0; r < n; r++) out[r * k + (positives[i] ?? 0)] = col[r] ?? 0
              })
              for (let r = 0; r < n; r++) {
                const sum = out.subarray(r * k, (r + 1) * k).reduce((a, b) => a + b, 0)
                if (sum !== 0) for (let c = 0; c < k; c++) out[r * k + c] = (out[r * k + c] ?? 0) / sum
              }
            }
            return matrix(out, [n, k])
          }
          const chain: Chain<MulticlassAnswers, ProblemPredictChannels> = (x, step) => {
            const q = step('problems', () => conf(x))
            return {
              answers: {
                predicted: step('predicted', () => labels(q())),
                ...(canProba ? { proba: step('proba', () => proba(x)) } : {}),
              },
              channels: { 'query/problems': step('query/problems', () => problemsOf(q())) },
            }
          }
          return { d, proba: canProba, decision, chain }
        },
      },
    ),
    'estimator',
    estimator,
  )
}

/** One-versus-one plan: the pair of class indices each problem separates (the second is the positive). */
export type OneVsOnePlan = { readonly pairs: [number, number][] }

/** The hyperparameters of {@link oneVsOne}. */
export interface OneVsOneHyper extends MulticlassHyper {
  /**
   * How the pairs decide: the most votes, a decision DAG that drops one class per pair asked, or the argmax of the
   * coupled pairwise probabilities (libsvm's rule; needs a base with `predictProba`, and gives one).
   */
  readonly combine: 'votes' | 'dag' | 'coupling'
  /** The candidate order of the decision DAG, as class labels (default ascending). */
  readonly order?: readonly number[]
  /** Under `'votes'`, a tie goes to the class with more summed confidence (scikit-learn) or to the first class. */
  readonly ties: 'confidence' | 'none'
}

/** Probabilities are kept this far from 0 and 1 before coupling, as libsvm does. */
const CERTAIN = 1e-7

/**
 * One-versus-one (`sklearn.multiclass.OneVsOneClassifier`): one base classifier for every pair of classes, fitted on
 * the rows of those two. By default a prediction is the class with most pairwise votes, ties broken by the sum of the
 * pairwise confidences (scikit-learn's `_ovr_decision_function`), and the decision function is that
 * votes-plus-confidence score. `combine: 'dag'` asks only `k - 1` pairs (Platt, Cristianini and Shawe-Taylor's decision
 * DAG: the first and last candidates are compared and the loser is dropped); `combine: 'coupling'` couples the pairs'
 * probabilities into class probabilities ({@link pairwiseCoupling}). A base with probabilities also gives
 * `pairwiseProbabilities`, `[m, k, k]`.
 *
 * @param estimator - The binary base classifier.
 * @param hyper - `combine`, `order` and `ties`.
 * @returns The estimator.
 * @reference J. C. Platt, N. Cristianini and J. Shawe-Taylor, Large margin DAGs for multiclass classification (2000).
 * @index estimator Multiclass by one classifier per pair.
 * @example
 * ```ts
 * import { oneVsOne, linearDiscriminant } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [5], [6], [10], [11]]
 * const f = oneVsOne(linearDiscriminant()).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toFlat(f.predict([[0.5], [5.5], [10.5]])) // => [0, 1, 2]
 * const dag = oneVsOne(linearDiscriminant(), { combine: 'dag' }).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toFlat(dag.predict([[0.5], [5.5], [10.5]])) // => [0, 1, 2]
 * ```
 */
export function oneVsOne<E extends Estimator>(
  estimator: E,
  hyper: Partial<Omit<OneVsOneHyper, 'estimator'>> = {},
): Holding<MulticlassEstimator<OneVsOneHyper, OneVsOnePlan, OneVsOnePredictChannels>, E> {
  return holding(
    build<OneVsOnePlan, OneVsOneHyper, OneVsOnePredictChannels>(
      'one-vs-one',
      { estimator, combine: 'votes', ties: 'confidence', ...hyper },
      {
        plan: (classes) => ({
          pairs: classes.flatMap((_, i) => classes.slice(i + 1).map((_, o): [number, number] => [i, i + 1 + o])),
        }),
        total: (plan) => plan.pairs.length,
        problem: (plan, index, codes) => {
          const [a, b] = plan.pairs[index] ?? [0, 1]
          const rows = Array.from(codes.keys()).filter((i) => codes[i] === a || codes[i] === b)
          return { rows, labels: rows.map((i) => (codes[i] === b ? 1 : 0)) }
        },
        channels: ONE_VS_ONE_PREDICT,
        read: (p, h) => {
          const fits = revived(h.estimator, p.models)
          const k = p.classes.length
          const d = fits[0]?.nFeaturesIn ?? 0
          const threshold = fits[0] !== undefined && hasDecision(fits[0]) ? 0 : 0.5
          const soft = fits.length > 0 && fits.every((f) => f.predictProba !== undefined)
          if (h.combine === 'coupling' && fits.length > 0 && !soft)
            throw new OmaiError('value', "oneVsOne: combine: 'coupling' needs a base estimator with predictProba")
          const order = h.order === undefined ? p.classes.map((_, c) => c) : h.order.map((v) => p.classes.indexOf(v))
          if (order.length !== k || new Set(order).size !== k || order.includes(-1))
            throw new OmaiError('value', 'oneVsOne: order must list every class once')
          /** The pairwise probabilities of each query: `[n, k, k]`, the row class against the column class. */
          const pairwise = (x: TensorLike): { readonly n: number; readonly r: Float64Array } => {
            const n = matrixView(x, 'oneVsOne').n
            // A pair not yet solved, in a session, is even.
            const r = new Float64Array(n * k * k).fill(0.5)
            for (let q = 0; q < n; q++) for (let a = 0; a < k; a++) r[q * k * k + a * k + a] = 0
            fits.forEach((f, m) => {
              const [a, b] = p.plan.pairs[m] ?? [0, 1]
              const pr = (f.predictProba as (x: TensorLike) => Tensor)(x)
              const columns = pr.shape[1] ?? 2
              const flat = toFlat(pr)
              for (let q = 0; q < n; q++) {
                const second = Math.min(Math.max(flat[q * columns + columns - 1] ?? 0.5, CERTAIN), 1 - CERTAIN)
                r[q * k * k + b * k + a] = second
                r[q * k * k + a * k + b] = 1 - second
              }
            })
            return { n, r }
          }
          const decide = (x: TensorLike) => {
            const conf = fits.map((f) => confidence(f, x))
            const hard = fits.map((f) => predicted(f, x))
            const n = conf[0]?.length ?? 0
            const votes = new Float64Array(n * k)
            const sums = new Float64Array(n * k)
            const winners = new Int32Array(n * fits.length)
            fits.forEach((_, m) => {
              const [a, b] = p.plan.pairs[m] ?? [0, 1]
              for (let r = 0; r < n; r++) {
                const c = conf[m]?.[r] ?? 0
                sums[r * k + a] = (sums[r * k + a] ?? 0) - c
                sums[r * k + b] = (sums[r * k + b] ?? 0) + c
                // The base's label where it gives one (0 or 1); a base whose `predict` is a mean response (a
                // probability) votes by its confidence against the threshold.
                const label = hard[m]?.[r] ?? 0
                const target = label === 0 ? a : label === 1 ? b : c > threshold ? b : a
                winners[r * fits.length + m] = target
                votes[r * k + target] = (votes[r * k + target] ?? 0) + 1
              }
            })
            const y =
              h.ties === 'none'
                ? votes.slice()
                : votes.map((v, i) => v + (sums[i] ?? 0) / (3 * (Math.abs(sums[i] ?? 0) + 1)))
            const pairs = soft ? pairwise(x).r : null
            return { n, c: conf, votes, y, winners, pairs }
          }
          type Decided = ReturnType<typeof decide>
          const coupled = ({ n, pairs }: Decided): Float64Array => {
            const out = new Float64Array(n * k)
            for (let q = 0; q < n; q++) {
              const r = Array.from({ length: k }, (_, a) =>
                Array.from({ length: k }, (_, b) => pairs?.[q * k * k + a * k + b] ?? 0),
              )
              out.set(pairwiseCoupling(r), q * k)
            }
            return out
          }
          /** The decision DAG of each query: the class left, and the problems asked. */
          const walk = ({ n, winners }: Decided): { readonly left: Int32Array; readonly path: Int32Array } => {
            const left = new Int32Array(n)
            const path = new Int32Array(n * (k - 1))
            const index = new Map(p.plan.pairs.map(([a, b], m) => [a * k + b, m]))
            for (let q = 0; q < n; q++) {
              let candidates = order
              for (let step = 0; candidates.length > 1; step++) {
                const first = candidates[0] as number
                const last = candidates.at(-1) as number
                const m = index.get(Math.min(first, last) * k + Math.max(first, last)) ?? -1
                path[q * (k - 1) + step] = m
                // A problem not yet solved, in a session, keeps the first candidate.
                const winner = m < 0 || m >= fits.length ? first : (winners[q * fits.length + m] as number)
                candidates = winner === first ? candidates.slice(0, -1) : candidates.slice(1)
              }
              left[q] = candidates[0] as number
            }
            return { left, path }
          }
          const argmaxLabels = (scores: Float64Array, n: number): Tensor =>
            matrix(
              Array.from({ length: n }, (_, r) => p.classes[argmaxOf(scores.subarray(r * k, (r + 1) * k))] ?? 0),
              [n],
            )
          const labels = (q: Decided): Tensor => {
            const { n, y } = q
            if (h.combine === 'dag')
              return matrix(
                Array.from(walk(q).left, (c) => p.classes[c] ?? 0),
                [n],
              )
            if (h.combine === 'coupling') return argmaxLabels(coupled(q), n)
            if (k === 2 && h.ties === 'confidence')
              return matrix(
                Array.from({ length: n }, (_, r) => p.classes[(y[r * 2 + 1] ?? 0) > threshold ? 1 : 0] ?? 0),
                [n],
              )
            return argmaxLabels(y, n)
          }
          const decision = (x: TensorLike): Tensor => {
            const q = decide(x)
            const scores = h.combine === 'coupling' ? coupled(q) : q.y
            return k === 2
              ? matrix(
                  Array.from({ length: q.n }, (_, r) => scores[r * 2 + 1] ?? 0),
                  [q.n],
                )
              : matrix(scores, [q.n, k])
          }
          const cube = (values: Float64Array, n: number): Tensor<'float64'> =>
            matrix(values, [n, k, k]) as Tensor<'float64'>
          const chain: Chain<MulticlassAnswers, OneVsOnePredictChannels> = (x, step) => {
            const q = step('problems', () => decide(x))
            return {
              answers: {
                predicted: step('predicted', () => labels(q())),
                ...(h.combine === 'coupling' ? { proba: step('proba', () => matrix(coupled(q()), [q().n, k])) } : {}),
              },
              channels: {
                'query/problems': step('query/problems', () => problemsOf(q())),
                'query/votes': step('query/votes', () => ({
                  values: matrix(q().votes, [q().n, k]) as Tensor<'float64'>,
                })),
                'query/score': step('query/score', () => ({ values: matrix(q().y, [q().n, k]) as Tensor<'float64'> })),
                'query/path': step('query/path', () =>
                  h.combine === 'dag'
                    ? (fromStorage(walk(q()).path, [q().n, k - 1], 'int32') as Tensor<'int32'>)
                    : null,
                ),
                'query/pairwise': step('query/pairwise', () => {
                  const pairs = q().pairs
                  return pairs === null ? null : cube(pairs, q().n)
                }),
              },
            }
          }
          return {
            d,
            proba: h.combine === 'coupling',
            decision,
            chain,
            ...(soft
              ? {
                  pairwise: (x: TensorLike): Tensor => {
                    const { n, r } = pairwise(x)
                    return cube(r, n)
                  },
                }
              : {}),
          }
        },
      },
      (h) =>
        dict({
          combine: choice(['votes', 'dag', 'coupling'] as const, { default: h.combine }),
          ties: choice(['confidence', 'none'] as const, { default: h.ties }),
        }),
    ),
    'estimator',
    estimator,
  )
}

/** How {@link outputCode} reads a code word from what the binary models say. */
export type Decoding = 'euclidean' | 'hamming' | 'loss'

/** The margin losses of loss-based decoding, as functions of `z`, the code entry times the margin. */
const decodingLosses = {
  hinge: (z: number): number => Math.max(0, 1 - z),
  exponential: (z: number): number => Math.exp(-z),
  logistic: (z: number): number => (z > 0 ? Math.log1p(Math.exp(-2 * z)) : -2 * z + Math.log1p(Math.exp(2 * z))),
  squared: (z: number): number => (1 - z) ** 2,
}

/** The loss of loss-based decoding. */
export type DecodingLoss = keyof typeof decodingLosses

/** The hyperparameters of {@link outputCode}. */
export interface OutputCodeHyper extends MulticlassHyper {
  /** The number of binary problems as a multiple of the number of classes (scikit-learn's `code_size`). */
  readonly codeSize: number
  /**
   * A code book `[k][n_codes]` (default random from the key): 0 and 1, or ternary, -1, 0 and 1, where 0 leaves the
   * class out of that problem (so one-versus-one and tree codes are output codes too).
   */
  readonly codeBook?: readonly (readonly number[])[]
  /**
   * The class whose code word is nearest in Euclidean distance (scikit-learn), in Hamming distance of the signs (a 0
   * entry counts one half), or with the least total margin loss (Allwein, Schapire and Singer 2000).
   */
  readonly decoding: Decoding
  /** The margin loss of `decoding: 'loss'`. */
  readonly loss: DecodingLoss
}

/** Output-code plan: the code of each class, one column per problem (0 and 1, or -1, 0 and 1 when ternary). */
export type OutputCodePlan = { readonly codeBook: number[][] }

const isTernary = (book: readonly (readonly number[])[]): boolean => book.some((row) => row.some((v) => v < 0))

function randomCodeBook(k: number, size: number, key: Key): number[][] {
  const u = toFlat(uniform(key, [k, size]))
  const book = Array.from({ length: k }, (_, c) =>
    Array.from({ length: size }, (_, j) => ((u[c * size + j] ?? 0) > 0.5 ? 1 : 0)),
  )
  // A column of one value separates nothing: flip the entry of one class so every problem is binary.
  for (let j = 0; j < size; j++) {
    const ones = book.reduce((s, row) => s + (row[j] ?? 0), 0)
    if (ones === 0 && book[0] !== undefined) book[0][j] = 1
    if (ones === k && book[0] !== undefined) book[0][j] = 0
  }
  return book
}

/**
 * Error-correcting output codes (`sklearn.multiclass.OutputCodeClassifier`, Dietterich and Bakiri): every class gets
 * a binary code word, one base classifier learns each bit, and a prediction is the class whose code word is nearest
 * (Euclidean) to the bits' scores, so a few wrong bits are corrected. The code book is random from the run's key
 * with `codeSize * k` bits, or given. Scores are decision functions where the base has one (codes ±1), else
 * probabilities (codes 0/1). The decision function is minus the distance to each code word. `decoding` chooses
 * Hamming or loss-based decoding instead, which read a margin: the decision value, or the log-odds of a base that only
 * gives probabilities. A ternary code book needs one of those two.
 *
 * @param estimator - The binary base classifier.
 * @param hyper - `codeSize` (default 1.5), an optional `codeBook`, `decoding` (default euclidean) and `loss`.
 * @returns The estimator.
 * @reference T. G. Dietterich and G. Bakiri, Solving multiclass learning problems via error-correcting output codes,
 * JAIR 2 (1995).
 * @index estimator Multiclass by error-correcting output codes.
 * @example
 * ```ts
 * import { outputCode, linearDiscriminant } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [5], [6], [10], [11]]
 * const book = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
 * const f = outputCode(linearDiscriminant(), { codeBook: book }).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toFlat(f.predict([[0.5], [10.5]])) // => [0, 2]
 * ```
 */
export function outputCode<E extends Estimator>(
  estimator: E,
  hyper: Partial<Omit<OutputCodeHyper, 'estimator'>> = {},
): Holding<MulticlassEstimator<OutputCodeHyper, OutputCodePlan, OutputCodePredictChannels>, E> {
  return holding(
    build<OutputCodePlan, OutputCodeHyper, OutputCodePredictChannels>(
      'output-code',
      { estimator, codeSize: 1.5, decoding: 'euclidean', loss: 'hinge', ...hyper },
      {
        plan: (classes, _codes, key, h) => {
          const codeBook =
            h.codeBook === undefined
              ? randomCodeBook(classes.length, Math.max(1, Math.floor(classes.length * h.codeSize)), key)
              : h.codeBook.map((row) => [...row])
          if (h.codeBook !== undefined && codeBook.length !== classes.length)
            throw new OmaiError(
              'value',
              `outputCode: the code book needs a row for each of the ${classes.length} classes`,
            )
          if (isTernary(codeBook) && h.decoding === 'euclidean')
            throw new OmaiError('value', "outputCode: a ternary code book needs decoding: 'hamming' or 'loss'")
          return { codeBook }
        },
        total: (plan) => plan.codeBook[0]?.length ?? 0,
        problem: (plan, index, codes) => {
          if (!isTernary(plan.codeBook))
            return { labels: Float64Array.from(codes, (c) => plan.codeBook[c]?.[index] ?? 0) }
          const rows = Array.from(codes.keys()).filter((i) => (plan.codeBook[codes[i] as number]?.[index] ?? 0) !== 0)
          return { rows, labels: rows.map((i) => (plan.codeBook[codes[i] as number]?.[index] === 1 ? 1 : 0)) }
        },
        channels: OUTPUT_CODE_PREDICT,
        read: (p, h) => {
          const fits = revived(h.estimator, p.models)
          const k = p.classes.length
          const d = fits[0]?.nFeaturesIn ?? 0
          const signed = fits[0] !== undefined && hasDecision(fits[0])
          const ternary = isTernary(p.plan.codeBook)
          /** The code word of a class as signs: 1, -1 and, when ternary, 0. */
          const sign = (c: number, j: number): number => {
            const entry = p.plan.codeBook[c]?.[j] ?? 0
            return ternary ? entry : 2 * entry - 1
          }
          /** What a binary model says, on the scale of a margin: positive for the second class. */
          const margin = (v: number): number => {
            if (signed) return v
            const q = Math.min(Math.max(v, CERTAIN), 1 - CERTAIN)
            return Math.log(q / (1 - q))
          }
          const term = (value: number, c: number, j: number): number => {
            if (h.decoding === 'euclidean') return (value - (signed ? sign(c, j) : (p.plan.codeBook[c]?.[j] ?? 0))) ** 2
            const z = sign(c, j) * margin(value)
            return h.decoding === 'hamming' ? (1 - Math.sign(z)) / 2 : decodingLosses[h.loss](z)
          }
          const distances = (
            x: TensorLike,
          ): { readonly n: number; readonly c: Float64Array[]; readonly dist: Float64Array } => {
            const conf = fits.map((f) => confidence(f, x))
            const n = conf[0]?.length ?? 0
            const dist = new Float64Array(n * k)
            for (let r = 0; r < n; r++)
              for (let c = 0; c < k; c++) {
                let s = 0
                fits.forEach((_, j) => {
                  s += term(conf[j]?.[r] ?? 0, c, j)
                })
                dist[r * k + c] = h.decoding === 'euclidean' ? Math.sqrt(s) : s
              }
            return { n, c: conf, dist }
          }
          const labels = ({ n, dist }: ReturnType<typeof distances>): Tensor => {
            return matrix(
              Array.from(
                { length: n },
                (_, r) => p.classes[argmaxOf(dist.subarray(r * k, (r + 1) * k).map((v) => -v))] ?? 0,
              ),
              [n],
            )
          }
          const decision = (x: TensorLike): Tensor => {
            const { n, dist } = distances(x)
            return matrix(
              dist.map((v) => -v),
              [n, k],
            )
          }
          const chain: Chain<MulticlassAnswers, OutputCodePredictChannels> = (x, step) => {
            const q = step('problems', () => distances(x))
            return {
              answers: { predicted: step('predicted', () => labels(q())) },
              channels: {
                'query/problems': step('query/problems', () => problemsOf(q())),
                'query/distances': step('query/distances', () => ({
                  values: matrix(q().dist, [q().n, k]) as Tensor<'float64'>,
                })),
              },
            }
          }
          return { d, proba: false, decision, chain }
        },
      },
      (h) =>
        dict({
          codeSize: real(0.5, Math.max(4, h.codeSize), { default: h.codeSize }),
          decoding: choice(['euclidean', 'hamming', 'loss'] as const, { default: h.decoding }),
          loss: choice(['hinge', 'exponential', 'logistic', 'squared'] as const, { default: h.loss }),
        }),
    ),
    'estimator',
    estimator,
  )
}

/** Nested-dichotomy plan: for each tree, its internal nodes as the classes sent left and right. */
export type NestedDichotomiesPlan = { readonly trees: { readonly left: number[]; readonly right: number[] }[][] }

/** The hyperparameters of {@link nestedDichotomies}. */
export interface NestedDichotomiesHyper extends MulticlassHyper {
  /** The number of random class hierarchies averaged (an ensemble of nested dichotomies). */
  readonly trees: number
  /** One given hierarchy (internal nodes, parents before children) in place of random ones. */
  readonly hierarchy?: readonly { readonly left: readonly number[]; readonly right: readonly number[] }[]
}

function randomTree(classes: readonly number[], key: Key): { left: number[]; right: number[] }[] {
  const nodes: { left: number[]; right: number[] }[] = []
  const grow = (set: readonly number[], k: Key, depth: number): void => {
    if (set.length < 2) return
    const order = toFlat(permutation(k, set.length))
    const shuffled = Array.from(order, (i) => set[i] ?? 0)
    const cut =
      1 + Math.min(set.length - 2, Math.floor((toFlat(uniform(foldIn(k, 77), [1]))[0] ?? 0) * (set.length - 1)))
    const left = shuffled.slice(0, cut).sort((a, b) => a - b)
    const right = shuffled.slice(cut).sort((a, b) => a - b)
    nodes.push({ left, right })
    grow(left, foldDepth(k, depth, 0), depth + 1)
    grow(right, foldDepth(k, depth, 1), depth + 1)
  }
  grow(classes, key, 0)
  return nodes
}

const foldDepth = (k: Key, depth: number, side: number): Key => foldIn(k, depth * 2 + side + 1)

/**
 * Nested dichotomies (Frank and Kramer): the classes are split at random into two groups, a base classifier learns to
 * tell the groups apart, and each group is split again until single classes remain; the probability of a class is the
 * product of the branch probabilities on its path. `trees` random hierarchies are averaged (an ensemble of nested
 * dichotomies). The base must give probabilities. A node not yet solved, in a session, splits its rows evenly.
 *
 * @param estimator - The binary base classifier, with `predictProba`.
 * @param hyper - `trees`.
 * @returns The estimator.
 * @reference E. Frank and S. Kramer, Ensembles of nested dichotomies for multi-class problems, ICML (2004).
 * @index estimator Multiclass by a tree of binary splits.
 * @example
 * ```ts
 * import { nestedDichotomies, naiveBayes } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [5], [6], [10], [11]]
 * const f = nestedDichotomies(naiveBayes()).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toFlat(f.predict([[0.5], [5.5], [10.5]])) // => [0, 1, 2]
 * ```
 */
export function nestedDichotomies<E extends Estimator>(
  estimator: E,
  hyper: Partial<Omit<NestedDichotomiesHyper, 'estimator'>> = {},
): Holding<MulticlassEstimator<NestedDichotomiesHyper, NestedDichotomiesPlan, ProblemPredictChannels>, E> {
  return holding(
    build<NestedDichotomiesPlan, NestedDichotomiesHyper, ProblemPredictChannels>(
      'nested-dichotomies',
      { estimator, trees: 1, ...hyper },
      {
        plan: (classes, _codes, key, h) => ({
          trees:
            h.hierarchy !== undefined
              ? [h.hierarchy.map((n) => ({ left: [...n.left], right: [...n.right] }))]
              : Array.from({ length: Math.max(1, h.trees) }, (_, t) =>
                  randomTree(
                    classes.map((_, c) => c),
                    foldIn(key, 1000 + t),
                  ),
                ),
        }),
        total: (plan) => plan.trees.reduce((s, t) => s + t.length, 0),
        problem: (plan, index, codes) => {
          let rest = index
          let node = plan.trees[0]?.[0]
          for (const tree of plan.trees) {
            if (rest < tree.length) {
              node = tree[rest]
              break
            }
            rest -= tree.length
          }
          const left = new Set(node?.left ?? [])
          const right = new Set(node?.right ?? [])
          const rows = Array.from(codes.keys()).filter((i) => left.has(codes[i] ?? -1) || right.has(codes[i] ?? -1))
          return { rows, labels: rows.map((i) => (right.has(codes[i] ?? -1) ? 1 : 0)) }
        },
        channels: PROBLEM_PREDICT,
        read: (p, h) => {
          const fits = revived(h.estimator, p.models)
          const k = p.classes.length
          const d = fits[0]?.nFeaturesIn ?? 0
          if (fits.some((f) => f.predictProba === undefined)) {
            throw new OmaiError('value', 'nestedDichotomies: the base estimator must give probabilities (predictProba)')
          }
          const logProba = (
            x: TensorLike,
          ): { readonly n: number; readonly c: Float64Array[]; readonly p: Float64Array } => {
            const m = matrixView(x, 'nestedDichotomies')
            const out = new Float64Array(m.n * k)
            const nodes: Float64Array[] = []
            let index = 0
            for (const tree of p.plan.trees) {
              const right = tree.map((_, i) => {
                const f = fits[index + i]
                if (f === undefined) return new Float64Array(m.n).fill(0.5)
                const pr = (f.predictProba as (x: TensorLike) => Tensor)(x)
                const kk = pr.shape[1] ?? 2
                const flat = toFlat(pr)
                return Float64Array.from({ length: m.n }, (_, r) => flat[r * kk + (kk - 1)] ?? 0.5)
              })
              index += tree.length
              nodes.push(...right)
              for (let r = 0; r < m.n; r++)
                for (let c = 0; c < k; c++) {
                  let prob = 1
                  tree.forEach((node, i) => {
                    const q = right[i]?.[r] ?? 0.5
                    if (node.right.includes(c)) prob *= q
                    else if (node.left.includes(c)) prob *= 1 - q
                  })
                  out[r * k + c] = (out[r * k + c] ?? 0) + prob / p.plan.trees.length
                }
            }
            return { n: m.n, c: nodes, p: out }
          }
          const labels = ({ n, p: pr }: ReturnType<typeof logProba>): Tensor => {
            return matrix(
              Array.from({ length: n }, (_, r) => p.classes[argmaxOf(pr.subarray(r * k, (r + 1) * k))] ?? 0),
              [n],
            )
          }
          const decision = (x: TensorLike): Tensor => {
            const { n, p: pr } = logProba(x)
            return k === 2
              ? matrix(
                  Array.from({ length: n }, (_, r) => Math.log((pr[r * 2 + 1] ?? 0) / (pr[r * 2] ?? 1))),
                  [n],
                )
              : matrix(pr.map(Math.log), [n, k])
          }
          const chain: Chain<MulticlassAnswers, ProblemPredictChannels> = (x, step) => {
            const q = step('problems', () => logProba(x))
            return {
              answers: {
                predicted: step('predicted', () => labels(q())),
                proba: step('proba', () => matrix(q().p, [q().n, k])),
              },
              channels: { 'query/problems': step('query/problems', () => problemsOf(q())) },
            }
          }
          return { d, proba: true, decision, chain }
        },
      },
    ),
    'estimator',
    estimator,
  )
}
