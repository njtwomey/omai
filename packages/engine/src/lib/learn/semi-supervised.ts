/**
 * Semi-supervised classification and regression: a few labelled rows and many unlabelled ones (label `-1`, or NaN, in
 * `y`). The wrappers (self-training, co-training, tri-training) put pseudo-labels on the unlabelled rows round by round
 * over any base estimator; label propagation and spreading diffuse the labels over a similarity graph
 * (`sklearn.semi_supervised`); Laplacian-regularised least squares adds a graph smoothness penalty to kernel ridge
 * regression; the transductive SVM (S3VM) switches the labels of unlabelled rows in pairs while the weight of their
 * margin violations grows, over any weighted binary base; entropy minimisation makes a softmax-linear model sure of the
 * unlabelled rows while it fits the labelled ones. Each is an estimator on the iterative base, one round (or one
 * diffusion or solver step) per step, so a session shows the labels spread and `fittedAt(t)` is the model at round `t`.
 */

import { argmaxOf, type Json, maxOf, minOf, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
  type PredictChain,
} from '../estimator/bases/observable.ts'
import {
  type Estimator,
  type Fitted,
  type Holding,
  holding,
  type LearnData,
  requireTargets,
  requireVerb,
} from '../estimator/estimator.ts'
import { BROKEN_BASE, brokenFit, innerFitOptions } from '../estimator/members.ts'
import { checkOptions } from '../estimator/options.ts'
import { accuracyOf, r2Of } from '../estimator/scored.ts'
import { fromView, type MatrixView, matrixView, takeColumns, takeData, takeRows } from '../estimator/validation.ts'
import { type KernelChoice, kernelMatrix, kernelSpace, type ResolvedKernel, resolveKernel } from '../kernels/index.ts'
import { dgemm, solve } from '../numerics/linalg/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import { type SolverReached, smoothSolvers } from '../optim/index.ts'
import { foldIn, type Key, permutation, randint, key as seedKey } from '../random/index.ts'
import { dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  all,
  arange,
  asTensor,
  cast,
  concat,
  diag,
  div,
  equal,
  exp,
  eye,
  fromStorage,
  greater,
  greaterEqual,
  isnan,
  item,
  logicalOr,
  logSoftmax,
  matmul,
  max,
  maximum,
  mul,
  neg,
  oneHot,
  pow,
  reshape,
  sqrt,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take as takeTensor,
  tensor,
  toFlat,
  transpose,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSchema,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
} from '../trace/index.ts'
import { augmented, softmaxLinearChain } from './_linear-softmax.ts'
import { DEFAULT_SMOOTH_SOLVER, smoothFit } from './_shared.ts'
import { confidence, predicted } from './_staged.ts'
import {
  CO_TRAINING_FIT,
  CO_TRAINING_PREDICT,
  type CoTrainingChannels,
  type CoTrainingFitChannels,
  type CoTrainingPredictChannels,
  coTrainingChannels,
  ENTROPY_MINIMISATION_FIT,
  type EntropyMinimisationFitChannels,
  GRAPH_LABEL_FIT,
  GRAPH_LABEL_PREDICT,
  type GraphLabelChannels,
  type GraphLabelFitChannels,
  type GraphLabelPredictChannels,
  graphLabelChannels,
  LAPLACIAN_RLS_FIT,
  LAPLACIAN_RLS_PREDICT,
  type LaplacianRlsChannels,
  type LaplacianRlsFitChannels,
  type LaplacianRlsPredictChannels,
  laplacianRlsChannels,
  PROPORTION_PREDICT,
  type ProportionPredictChannels,
  S3VM_FIT,
  S3VM_PREDICT,
  type S3vmFitChannels,
  type S3vmPredictChannels,
  SELF_TRAINING_FIT,
  SELF_TRAINING_PREDICT,
  type SelfTrainingChannels,
  type SelfTrainingFitChannels,
  type SelfTrainingPredictChannels,
  selfTrainingChannels,
  TRI_TRAINING_FIT,
  TRI_TRAINING_PREDICT,
  type TriTrainingChannels,
  type TriTrainingFitChannels,
  type TriTrainingPredictChannels,
  triTrainingChannels,
} from './channels.ts'

/** The label that marks an unlabelled row of a classification target. */
export const UNLABELLED = -1

/**
 * Whether a target entry marks an unlabelled row: the marker (`-1` by default, scikit-learn's convention) or NaN,
 * which always marks one.
 *
 * @param y - A target entry.
 * @param marker - The value that marks an unlabelled row (NaN: only NaN does).
 * @returns `true` for an unlabelled row.
 * @example
 * ```ts
 * import { isUnlabelled } from 'omai-engine/learn'
 * isUnlabelled(-1) // => true
 * isUnlabelled(Number.NaN) // => true
 * isUnlabelled(0) // => false
 * isUnlabelled(-1, Number.NaN) // => false
 * ```
 */
export function isUnlabelled(y: number, marker: number = UNLABELLED): boolean {
  return y === marker || Number.isNaN(y)
}

/**
 * Where a target marks an unlabelled row, entry by entry as {@link isUnlabelled} says: the marker (`-1` by default) or
 * NaN. Every semi-supervised estimator reads its `unlabelled` option through this.
 *
 * @param y - The targets `[n]`.
 * @param marker - The value that marks an unlabelled row (NaN: only NaN does).
 * @returns `[n]`, true for an unlabelled row.
 * @example
 * ```ts
 * import { unlabelledMask } from 'omai-engine/learn'
 * import { cast, toFlat } from 'omai-engine/tensor'
 * toFlat(cast(unlabelledMask([0, -1, Number.NaN, 2]), 'int32')) // => [0, 1, 1, 0]
 * toFlat(cast(unlabelledMask([0, -1, Number.NaN, 2], Number.NaN), 'int32')) // => [0, 0, 1, 0]
 * ```
 */
export function unlabelledMask(y: TensorLike, marker: number = UNLABELLED): Tensor<'bool'> {
  const t = asTensor(y, 'float64') as Tensor
  return logicalOr(equal(t, marker), isnan(t)) as Tensor<'bool'>
}

// ---------------------------------------------------------------------------------------------------------------------
// Shared pieces (not exported from the domain beyond this file)

/** The training data of a semi-supervised fit: the features, the targets with the unlabelled marker, and the classes. */
type Partial_ = { readonly m: MatrixView; readonly y: Float64Array; readonly classes: number[] }

/**
 * The targets with every unlabelled row as NaN: the rows the marker marks (and NaN rows). With the default marker -1 and
 * a single other class, -1 is more likely a class of a fully labelled problem than a mark, so that throws.
 */
function partialTargets(data: LearnData, who: string, marker: number): Float64Array {
  const y = Float64Array.from(toFlat(asTensor(requireTargets(data, who))), (v) =>
    isUnlabelled(v, marker) ? Number.NaN : v,
  )
  if (marker === UNLABELLED) {
    const given = toFlat(asTensor(requireTargets(data, who)))
    const others = new Set(Array.from(given).filter((v) => !isUnlabelled(v)))
    if (others.size === 1 && Array.from(given).some((v) => v === UNLABELLED))
      throw new OmaiError(
        'value',
        `${who}: the targets hold -1 and one other class (${[...others][0]}). -1 marks an unlabelled row, which leaves ` +
          'one class; if -1 is a class, mark the unlabelled rows NaN and give unlabelled: NaN',
      )
  }
  return y
}

function readPartial(data: LearnData, who: string, needClasses: boolean, marker: number): Partial_ {
  const m = matrixView(data.x, who)
  const y = partialTargets(data, who, marker)
  if (y.length !== m.n) throw new OmaiError('shape', `${who}: ${m.n} rows but ${y.length} targets`)
  const seen = new Set<number>()
  for (const v of y) if (!Number.isNaN(v)) seen.add(v)
  if (seen.size === 0) throw new OmaiError('value', `${who}: needs at least one labelled row`)
  const classes = needClasses ? Array.from(seen).sort((a, b) => a - b) : []
  return { m, y, classes }
}

// The labels as the caller marks them: NaN (how the fit holds an unlabelled row) back to the marker.
const markedLabels = (labels: readonly number[], marker: number): number[] =>
  labels.map((v) => (Number.isNaN(v) ? marker : v))

// After `readPartial` an unlabelled row's target is NaN, whatever marked it.
const labelledRows = (labels: ArrayLike<number>): number[] =>
  Array.from({ length: labels.length }, (_, i) => i).filter((i) => !Number.isNaN(labels[i] ?? Number.NaN))

const unlabelledRows = (labels: ArrayLike<number>): number[] =>
  Array.from({ length: labels.length }, (_, i) => i).filter((i) => Number.isNaN(labels[i] ?? Number.NaN))

/** The rows of the data, with the targets replaced by labels (indexed by the global row). */
function relabelled(data: LearnData, rows: readonly number[], labels: ArrayLike<number>): LearnData {
  const part = takeData(data, rows)
  return {
    ...part,
    y: fromStorage(
      Float64Array.from(rows, (r) => labels[r] ?? 0),
      [rows.length],
      'float64',
    ),
  }
}

const tensorOfRows = (m: MatrixView, rows: readonly number[]): Tensor => fromView(takeRows(m, rows))

/** Class probabilities of a fitted base on some rows, as a flat `[n, k]` array; the base must offer them. */
function probaOf(f: Fitted, x: TensorLike, who: string): { readonly p: Float64Array; readonly k: number } {
  const t = requireVerb(f, 'predictProba', who)(x)
  return { p: Float64Array.from(toFlat(t)), k: t.shape[1] ?? 1 }
}

/** The index within the row of `k` entries starting at `from` that holds its first maximum. */
const argmaxRow = (p: ArrayLike<number>, from: number, k: number): number =>
  argmaxOf(
    p instanceof Float64Array
      ? p.subarray(from, from + k)
      : (Array.prototype.slice.call(p, from, from + k) as number[]),
  )

const rowsTensor = (values: ArrayLike<number>, shape: readonly number[]): Tensor =>
  fromStorage(Float64Array.from(values), [...shape], 'float64')

/** What a fitted semi-supervised wrapper offers: the base's verbs, and the labels it put on the training rows. */
export interface PseudoLabelVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly decisionFunction?: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  /** The label of every training row at the end: given, or pseudo (the transduction of scikit-learn). */
  readonly transduction: readonly number[]
  /** The round at which each training row got its label: 0 for the given ones, -1 for those still unlabelled. */
  readonly labelledIter: readonly number[]
}

/** Why a wrapper stopped. */
export type PseudoLabelStop = 'running' | 'all-labelled' | 'no-change' | 'max-iter'

// A round that adds no label is the stop test (converged); labelling every row and spending the rounds are counts
// (completed), each with its reason.
const doneOf = (stop: PseudoLabelStop): 'converged' | 'completed' | undefined =>
  stop === 'running' ? undefined : stop === 'no-change' ? 'converged' : 'completed'

const reasonOf = (stop: PseudoLabelStop, rounds: number): string | undefined =>
  stop === 'no-change'
    ? 'a round added no pseudo-label'
    : stop === 'all-labelled'
      ? 'every row is labelled'
      : stop === 'max-iter'
        ? `maximum number of rounds (${rounds}) reached`
        : undefined

/** The answers of a semi-supervised classifier's query. */
export interface PseudoLabelAnswers {
  /** The class of each query `[queries]`. */
  readonly predicted: Tensor
  /** The probability of every class `[queries, classes]`, where the model has probabilities. */
  readonly proba?: Tensor
}

/** A chain over the queries of a semi-supervised classifier. */
type PseudoChain<Q> = Chain<PseudoLabelAnswers, Q>

/** What a chain of this file answers, as the verbs read it. */
type Read<A, Q> = (x: TensorLike) => PredictChain<A, Q>

function delegated(
  f: Fitted,
  chain: Read<PseudoLabelAnswers, unknown>,
  d: number,
  transduction: readonly number[],
  iter: readonly number[],
): PseudoLabelVerbs {
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    ...(f.predictProba === undefined ? {} : { predictProba: (x) => chain(x).answers.proba?.() as Tensor }),
    ...(f.decisionFunction === undefined ? {} : { decisionFunction: f.decisionFunction }),
    score: accuracyOf(predict),
    classes: f.classes ?? [],
    nFeaturesIn: d,
    transduction,
    labelledIter: iter,
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Self-training

/** The hyperparameters of {@link selfTraining}. */
export interface SelfTrainingHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The base classifier: it must give class probabilities. */
  readonly estimator: Estimator
  /**
   * `threshold` adds the rows whose top probability exceeds `threshold`; `k_best` the `kBest` most confident;
   * `k_best_per_class` the `kBest` most confident of each predicted class.
   */
  readonly criterion: 'threshold' | 'k_best' | 'k_best_per_class'
  /** The probability a pseudo-label must exceed (scikit-learn's 0.75). */
  readonly threshold: number
  /** The rows added per round under `k_best` (per class under `k_best_per_class`). */
  readonly kBest: number
  /** The most rounds (scikit-learn's `max_iter`, 10). */
  readonly maxIterations: number
  /**
   * Score every training row each round, so that `confidence` holds the top probability of all of them (default false:
   * only the rows still unlabelled are scored, the ones a round chooses from).
   */
  readonly fullConfidence?: boolean
}

/** The state of {@link selfTrainingAlgorithm}: the label of every row, the round each got it, and the model fitted on them. */
export type SelfTrainingState = {
  readonly labels: number[]
  readonly iter: number[]
  readonly round: number
  readonly added: number
  /** The mean top probability of the rows added this round. */
  readonly meanConfidence: number
  /**
   * The top class probability of each training row under the model the round started from: of the rows unlabelled at
   * the start of the round, NaN for the rows labelled before it (every row with `fullConfidence`); empty at round 0.
   */
  readonly confidence: number[]
  /** The rows given a pseudo-label this round. */
  readonly proposed: number[]
  /** How many of them went to each class (in the order of the base's classes). */
  readonly proposedPerClass: number[]
  /** The parameters of the base fitted on the rows labelled so far. */
  readonly model: Json
  readonly stop: PseudoLabelStop
}

/** The fitted parameters of {@link selfTraining}. */
export type SelfTrainingParams = SelfTrainingState & { readonly classes: number[]; readonly d: number }

/**
 * Self-training as an algorithm (`sklearn.semi_supervised.SelfTrainingClassifier`, Yarowsky 1995): fit the base on the
 * labelled rows, predict the unlabelled ones, give the confident ones their predicted label for good and refit; one round
 * per step, the first fit at step 0. It stops when no row is added, none is left, or `maxIterations` rounds are done. The rows
 * are chosen by a probability threshold, as the `kBest` most confident, or as the `kBest` most confident of each
 * predicted class; the state keeps the top probability of the rows the round scored (the unlabelled ones, or every row
 * with `fullConfidence`), the rows proposed in the round and their count per class. Logs `labelled` (rows with a label), `added` and `meanConfidence` of the round.
 *
 * @param data - Features, and targets with `-1` for the unlabelled rows.
 * @param hyper - The base and the selection rule.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, selfTrainingAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [0.4], [5], [5.2], [5.4]]
 * const alg = selfTrainingAlgorithm({ x, y: [0, -1, -1, 1, -1, -1] }, { estimator: gaussianNaiveBayes(), criterion: 'threshold', threshold: 0.75, kBest: 10, maxIterations: 10 })
 * runAlgorithm(alg, { maxSteps: 10 }).state.labels // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function selfTrainingAlgorithm(
  data: LearnData,
  hyper: SelfTrainingHyper,
): Algorithm<SelfTrainingState, keyof SelfTrainingChannels> {
  const who = 'selfTraining'
  const { m, y } = readPartial(data, who, false, hyper.unlabelled ?? UNLABELLED)
  const fitOn = (labels: readonly number[], key: Key, parent?: RunOptions['parent']): Json =>
    hyper.estimator.fit(relabelled(data, labelledRows(labels), labels), innerFitOptions({}, key, parent)).params
  const stopOf = (labels: readonly number[], round: number, added: number): PseudoLabelStop =>
    unlabelledRows(labels).length === 0
      ? 'all-labelled'
      : round > 0 && added === 0
        ? 'no-change'
        : round >= hyper.maxIterations
          ? 'max-iter'
          : 'running'
  return {
    name: 'self-training',
    config: {
      base: hyper.estimator.name,
      criterion: hyper.criterion,
      threshold: hyper.threshold,
      maxIterations: hyper.maxIterations,
      ...(hyper.fullConfidence === true ? { fullConfidence: true } : {}),
    },
    schema: channelSchema(selfTrainingChannels),
    init: (key, _watching, run) => {
      const labels = Array.from(y)
      return {
        labels,
        iter: labels.map((v) => (Number.isNaN(v) ? -1 : 0)),
        round: 0,
        added: 0,
        meanConfidence: 0,
        confidence: [],
        proposed: [],
        proposedPerClass: [],
        model: fitOn(labels, foldIn(key, 0), run),
        stop: stopOf(labels, 0, 0),
      }
    },
    step: (s, ctx) => {
      const round = s.round + 1
      const rest = unlabelledRows(s.labels)
      const fitted = hyper.estimator.revive(s.model)
      // The rows the round chooses from are scored, and every row when the full confidence is asked for. best and top are
      // indexed by row: the predicted class (-1) and its probability (NaN) of a row not scored.
      const all = hyper.fullConfidence === true
      const { p, k } = probaOf(fitted, all ? fromView(m) : tensorOfRows(m, rest), who)
      const classes = fitted.classes ?? []
      // The row of the scores that holds each data row: itself, or its place among the unlabelled rows (in increasing
      // order), or -1 for a row not scored.
      let place = 0
      const at = s.labels.map((_, r) => (all ? r : rest[place] === r ? place++ : -1))
      const best = at.map((i) => (i < 0 ? -1 : argmaxRow(p, i * k, k)))
      const top = best.map((c, r) => {
        const i = at[r] as number
        return i < 0 ? Number.NaN : (p[i * k + c] ?? 0)
      })
      const byConfidence = (rows: readonly number[]): number[] =>
        [...rows].sort((a, b) => (top[b] ?? 0) - (top[a] ?? 0) || a - b)
      let chosen: number[]
      if (hyper.criterion === 'threshold') chosen = rest.filter((r) => (top[r] ?? 0) > hyper.threshold)
      else if (hyper.criterion === 'k_best') chosen = byConfidence(rest).slice(0, Math.min(hyper.kBest, rest.length))
      else
        chosen = classes.flatMap((_, c) =>
          byConfidence(rest.filter((r) => best[r] === c)).slice(0, Math.max(0, hyper.kBest)),
        )
      const labels = [...s.labels]
      const iter = [...s.iter]
      const perClass = classes.map(() => 0)
      let confSum = 0
      for (const row of chosen) {
        const c = best[row] ?? 0
        labels[row] = classes[c] ?? Number.NaN
        iter[row] = round
        perClass[c] = (perClass[c] ?? 0) + 1
        confSum += top[row] ?? 0
      }
      const model = chosen.length === 0 ? s.model : fitOn(labels, foldIn(ctx.key, round), ctx.run)
      return {
        labels,
        iter,
        round,
        added: chosen.length,
        meanConfidence: chosen.length === 0 ? 0 : confSum / chosen.length,
        confidence: top,
        proposed: [...chosen].sort((a, b) => a - b),
        proposedPerClass: perClass,
        model,
        stop: stopOf(labels, round, chosen.length),
      }
    },
    done: (s) => (brokenFit(hyper.estimator, s.model, data.x) ? 'diverged' : doneOf(s.stop)),
    reason: (s, _t, status) => (status === 'diverged' ? BROKEN_BASE : reasonOf(s.stop, hyper.maxIterations)),
    observe: (s): ObservationOf<SelfTrainingChannels> => ({
      metrics: {
        labelled: labelledRows(s.labels).length,
        added: s.added,
        meanConfidence: s.meanConfidence,
      },
    }),
  }
}

const SELF_DEFAULTS = {
  unlabelled: UNLABELLED,
  criterion: 'threshold',
  threshold: 0.75,
  kBest: 10,
  maxIterations: 10,
} as const satisfies Omit<SelfTrainingHyper, 'estimator'>

/** `selfTraining` with typed observables: nothing is recorded unless switched on. */
export type SelfTrainingEstimator = ObservableEstimator<
  SelfTrainingHyper,
  SelfTrainingState,
  SelfTrainingParams,
  PseudoLabelVerbs,
  never,
  PseudoLabelAnswers,
  SelfTrainingFitChannels,
  SelfTrainingPredictChannels
>

/**
 * Self-training over any probabilistic classifier (`sklearn.semi_supervised.SelfTrainingClassifier`). The fitted value
 * predicts with the base refitted on the given and pseudo-labelled rows, and keeps `transduction` (the label of every
 * training row) and `labelledIter` (the round each got it).
 *
 * @param base - The base classifier (it must offer `predictProba`).
 * @param hyper - `criterion`, `threshold`, `kBest`, `maxIterations`.
 * @returns The estimator.
 * @index estimator Semi-supervised self-training around a probabilistic classifier.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, selfTraining } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.2], [0.4], [5], [5.2], [5.4]]
 * const f = selfTraining({ estimator: gaussianNaiveBayes() }).fit({ x, y: [0, -1, -1, 1, -1, -1] })
 * f.transduction // => [0, 0, 0, 1, 1, 1]
 * toFlat(f.predict([[0.1], [5.1]])) // => [0, 1]
 * ```
 */
export function selfTraining<E extends Estimator>({
  estimator: base,
  ...hyper
}: Partial<Omit<SelfTrainingHyper, 'estimator'>> & { readonly estimator: E }): Holding<
  SelfTrainingEstimator,
  E,
  'estimator'
> {
  checkOptions(
    'self-training',
    { ...hyper, estimator: base },
    {
      unlabelled: 'number',
      threshold: 'number',
      criterion: ['threshold', 'k_best', 'k_best_per_class'],
      maxIterations: 'number',
      kBest: 'number',
      fullConfidence: 'boolean',
      estimator: 'any',
    },
  )
  const h: SelfTrainingHyper = { estimator: base, ...SELF_DEFAULTS, ...hyper }
  return holding(
    observable<
      SelfTrainingHyper,
      SelfTrainingState,
      SelfTrainingParams,
      PseudoLabelVerbs,
      never,
      PseudoLabelAnswers,
      SelfTrainingFitChannels,
      SelfTrainingPredictChannels
    >(
      {
        channels: { fit: SELF_TRAINING_FIT, predict: SELF_TRAINING_PREDICT },
        chain: (p, c) => selfTrainingChain(c.estimator.revive(p.model)),
        name: 'self-training',
        kind: 'classifier',
        defaults: h,
        hyperSpace: (c) =>
          dict({
            threshold: real(0.5, 1, { default: c.threshold, label: 'confidence threshold' }),
            maxIterations: int(1, 50, { default: c.maxIterations, label: 'rounds' }),
          }),
        algorithm: (data, c) => selfTrainingAlgorithm(data, c),
        maxSteps: (c) => c.maxIterations + 2,
        params: (s, data, c) => ({
          ...s,
          labels: markedLabels(s.labels, c.unlabelled ?? UNLABELLED),
          classes: readPartial(data, 'selfTraining', true, c.unlabelled ?? UNLABELLED).classes,
          d: matrixView(data.x, 'selfTraining').d,
        }),
        verbs: (p, c, chain) => delegated(c.estimator.revive(p.model), chain, p.d, p.labels, p.iter),
      },
      h,
    ),
    'estimator',
    base,
  )
}

/** A query of a self-trained classifier: the final model's answers, and how sure it is of each row. */
function selfTrainingChain(f: Fitted): PseudoChain<SelfTrainingPredictChannels> {
  const predict = requireVerb(f, 'predict', 'selfTraining')
  const predictProba = requireVerb(f, 'predictProba', 'selfTraining')
  return (x, step) => {
    const proba = step('proba', () => predictProba(x))
    return {
      answers: { predicted: step('predicted', () => predict(x)), proba },
      channels: {
        'query/confidence': step('query/confidence', () => ({ values: max(proba(), 1) as Tensor<'float64'> })),
      },
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Co-training

/** The hyperparameters of {@link coTraining}. */
export interface CoTrainingHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The base classifier of both views (it must give class probabilities). */
  readonly estimator: Estimator
  /** The columns of the first view (default the first half of the features). */
  readonly viewA: readonly number[] | null
  /** The columns of the second view (default the rest). */
  readonly viewB: readonly number[] | null
  /** The rows each classifier labels per round (Blum and Mitchell's p and n together). */
  readonly growth: number
  /** The size of the pool of unlabelled rows the classifiers choose from. */
  readonly pool: number
  /** The least probability a classifier needs to label a row. */
  readonly threshold: number
  readonly maxRounds: number
}

/** The state of {@link coTrainingAlgorithm}. */
export type CoTrainingState = {
  readonly labels: number[]
  readonly iter: number[]
  readonly round: number
  readonly added: number
  /** The fraction of the pool on which the two views disagree. */
  readonly disagreement: number
  readonly modelA: Json
  readonly modelB: Json
  /** The order the unlabelled rows enter the pool in (fixed by the key). */
  readonly order: number[]
  readonly stop: PseudoLabelStop
}

/** The fitted parameters of {@link coTraining}. */
export type CoTrainingParams = CoTrainingState & {
  readonly classes: number[]
  readonly d: number
  readonly viewA: number[]
  readonly viewB: number[]
}

/** The two views of `d` features: the given columns, or the first half and the rest. */
function viewsOf(d: number, a: readonly number[] | null, b: readonly number[] | null): [number[], number[]] {
  if (a !== null && b !== null) return [[...a], [...b]]
  const mid = Math.max(1, Math.ceil(d / 2))
  const cols = Array.from({ length: d }, (_, j) => j)
  return [cols.slice(0, mid), cols.slice(mid).length === 0 ? cols.slice(0, mid) : cols.slice(mid)]
}

/**
 * Co-training as an algorithm (Blum and Mitchell 1998): two classifiers, one per view of the features, share one
 * labelled set; each round each labels the `growth` rows of a pool of unlabelled ones it is most sure of (when above the
 * threshold), a row chosen by both goes to the more confident, and both are refitted. Logs `labelled`, `added` and
 * `disagreement` (the fraction of the pool the views label differently).
 *
 * @param data - Features, and targets with `-1` for the unlabelled rows.
 * @param hyper - The base, the views and the schedule.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { coTrainingAlgorithm, gaussianNaiveBayes } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 0], [0.2, 0.1], [0.1, 0.3], [5, 5], [5.2, 5.1], [5.1, 5.3]]
 * const alg = coTrainingAlgorithm({ x, y: [0, -1, -1, 1, -1, -1] }, { estimator: gaussianNaiveBayes(), viewA: null, viewB: null, growth: 2, pool: 10, threshold: 0.5, maxRounds: 5 })
 * runAlgorithm(alg, { maxSteps: 10 }).state.labels // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function coTrainingAlgorithm(
  data: LearnData,
  hyper: CoTrainingHyper,
): Algorithm<CoTrainingState, keyof CoTrainingChannels> {
  const who = 'coTraining'
  const { m, y } = readPartial(data, who, false, hyper.unlabelled ?? UNLABELLED)
  const [va, vb] = viewsOf(m.d, hyper.viewA, hyper.viewB)
  const views: [MatrixView, MatrixView] = [takeColumns(m, va), takeColumns(m, vb)]
  const fitView = (v: 0 | 1, labels: readonly number[], key: Key, parent?: RunOptions['parent']): Json => {
    const rows = labelledRows(labels)
    const sub = takeData({ x: fromView(views[v]), y: data.y ?? [] } as LearnData, rows)
    const yy = fromStorage(
      Float64Array.from(rows, (r) => labels[r] ?? 0),
      [rows.length],
      'float64',
    )
    return hyper.estimator.fit({ ...sub, y: yy }, innerFitOptions({}, key, parent)).params
  }
  const stopOf = (labels: readonly number[], round: number, added: number): PseudoLabelStop =>
    unlabelledRows(labels).length === 0
      ? 'all-labelled'
      : round > 0 && added === 0
        ? 'no-change'
        : round >= hyper.maxRounds
          ? 'max-iter'
          : 'running'
  return {
    name: 'co-training',
    config: { base: hyper.estimator.name, growth: hyper.growth, pool: hyper.pool, maxRounds: hyper.maxRounds },
    schema: channelSchema(coTrainingChannels),
    init: (key, _watching, run) => {
      const labels = Array.from(y)
      const order = Array.from(permutation(foldIn(key, 1), m.n).data).filter((i) => Number.isNaN(labels[i] ?? 0))
      return {
        labels,
        iter: labels.map((v) => (Number.isNaN(v) ? -1 : 0)),
        round: 0,
        added: 0,
        disagreement: 0,
        modelA: fitView(0, labels, foldIn(key, 2), run),
        modelB: fitView(1, labels, foldIn(key, 3), run),
        order,
        stop: stopOf(labels, 0, 0),
      }
    },
    step: (s, ctx) => {
      const round = s.round + 1
      const pool = s.order.filter((i) => Number.isNaN(s.labels[i] ?? 0)).slice(0, hyper.pool)
      const fa = hyper.estimator.revive(s.modelA)
      const fb = hyper.estimator.revive(s.modelB)
      const pa = probaOf(fa, fromView(takeRows(views[0], pool)), who)
      const pb = probaOf(fb, fromView(takeRows(views[1], pool)), who)
      const classes = fa.classes ?? []
      const pick = (pr: { p: Float64Array; k: number }, r: number): { label: number; conf: number } => {
        const c = argmaxRow(pr.p, r * pr.k, pr.k)
        return { label: classes[c] ?? Number.NaN, conf: pr.p[r * pr.k + c] ?? 0 }
      }
      const answers = pool.map((_, r) => [pick(pa, r), pick(pb, r)] as const)
      const disagree = answers.filter(([a, b]) => a.label !== b.label).length
      const chosen = new Map<number, { label: number; conf: number }>()
      for (const v of [0, 1] as const) {
        const ranked = pool
          .map((_, r) => r)
          .filter((r) => (answers[r]?.[v].conf ?? 0) >= hyper.threshold)
          .sort((a, b) => (answers[b]?.[v].conf ?? 0) - (answers[a]?.[v].conf ?? 0) || a - b)
          .slice(0, hyper.growth)
        for (const r of ranked) {
          const a = answers[r]?.[v]
          const have = chosen.get(r)
          if (a !== undefined && (have === undefined || a.conf > have.conf)) chosen.set(r, a)
        }
      }
      const labels = [...s.labels]
      const iter = [...s.iter]
      for (const [r, a] of chosen) {
        const row = pool[r] ?? 0
        labels[row] = a.label
        iter[row] = round
      }
      const key = foldIn(ctx.key, round)
      return {
        labels,
        iter,
        round,
        added: chosen.size,
        disagreement: pool.length === 0 ? 0 : disagree / pool.length,
        modelA: chosen.size === 0 ? s.modelA : fitView(0, labels, foldIn(key, 0), ctx.run),
        modelB: chosen.size === 0 ? s.modelB : fitView(1, labels, foldIn(key, 1), ctx.run),
        order: s.order,
        stop: stopOf(labels, round, chosen.size),
      }
    },
    done: (s) =>
      brokenFit(hyper.estimator, s.modelA, fromView(views[0])) ||
      brokenFit(hyper.estimator, s.modelB, fromView(views[1]))
        ? 'diverged'
        : doneOf(s.stop),
    reason: (s, _t, status) => (status === 'diverged' ? BROKEN_BASE : reasonOf(s.stop, hyper.maxRounds)),
    observe: (s): ObservationOf<CoTrainingChannels> => ({
      metrics: { labelled: labelledRows(s.labels).length, added: s.added, disagreement: s.disagreement },
    }),
  }
}

/**
 * A query of a co-trained pair: each view's probabilities, and their normalised product (Blum and Mitchell's
 * combination), which the answers are read from.
 */
function coChain(p: CoTrainingParams, h: CoTrainingHyper): PseudoChain<CoTrainingPredictChannels> {
  const fa = h.estimator.revive(p.modelA)
  const fb = h.estimator.revive(p.modelB)
  const classes = p.classes
  const viewsAt = (x: TensorLike) => {
    const m = matrixView(x, 'coTraining', { nFeatures: p.d })
    const a = probaOf(fa, fromView(takeColumns(m, p.viewA)), 'coTraining')
    const b = probaOf(fb, fromView(takeColumns(m, p.viewB)), 'coTraining')
    return { a, b, n: m.n }
  }
  const jointOf = ({ a, b, n }: ReturnType<typeof viewsAt>) => {
    const out = new Float64Array(a.p.length)
    for (let r = 0; r < n; r++) {
      let z = 0
      for (let c = 0; c < a.k; c++) {
        const v = (a.p[r * a.k + c] ?? 0) * (b.p[r * a.k + c] ?? 0)
        out[r * a.k + c] = v
        z += v
      }
      for (let c = 0; c < a.k; c++) out[r * a.k + c] = z > 0 ? (out[r * a.k + c] ?? 0) / z : 1 / a.k
    }
    return { out, n, k: a.k }
  }
  return (x, step) => {
    const views = step('views', () => viewsAt(x))
    const joint = step('joint', () => jointOf(views()))
    return {
      answers: {
        predicted: step('predicted', () => {
          const { out, n, k } = joint()
          return rowsTensor(
            Array.from(
              { length: n },
              (_, r) => fa.classes?.[argmaxRow(out, r * k, k)] ?? classes[argmaxRow(out, r * k, k)] ?? 0,
            ),
            [n],
          )
        }),
        proba: step('proba', () => {
          const { out, n, k } = joint()
          return rowsTensor(out, [n, k])
        }),
      },
      channels: {
        'query/views': step('query/views', () => {
          const { a, b, n } = views()
          return {
            a: rowsTensor(a.p, [n, a.k]) as Tensor<'float64'>,
            b: rowsTensor(b.p, [n, b.k]) as Tensor<'float64'>,
          }
        }),
      },
    }
  }
}

function coVerbs(
  p: CoTrainingParams,
  h: CoTrainingHyper,
  chain: Read<PseudoLabelAnswers, CoTrainingPredictChannels>,
): PseudoLabelVerbs {
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    predictProba: (x) => chain(x).answers.proba?.() as Tensor,
    score: accuracyOf(predict),
    classes: h.estimator.revive(p.modelA).classes ?? p.classes,
    nFeaturesIn: p.d,
    transduction: p.labels,
    labelledIter: p.iter,
  }
}

const CO_DEFAULTS = {
  unlabelled: UNLABELLED,
  viewA: null,
  viewB: null,
  growth: 5,
  pool: 75,
  threshold: 0.5,
  maxRounds: 30,
} as const satisfies Omit<CoTrainingHyper, 'estimator'>

/** `coTraining` with typed observables: nothing is recorded unless switched on. */
export type CoTrainingEstimator = ObservableEstimator<
  CoTrainingHyper,
  CoTrainingState,
  CoTrainingParams,
  PseudoLabelVerbs,
  never,
  PseudoLabelAnswers,
  CoTrainingFitChannels,
  CoTrainingPredictChannels
>

/**
 * Co-training over any probabilistic classifier (Blum and Mitchell 1998): the features split into two views, a
 * classifier on each, each teaching the other. The fitted value combines the views by the product of their
 * probabilities; `transduction` holds the labels the rows got.
 *
 * @param base - The base classifier (it must offer `predictProba`).
 * @param hyper - The views (`viewA`, `viewB` as column indices), `growth`, `pool`, `threshold`, `maxRounds`.
 * @returns The estimator.
 * @index estimator Semi-supervised co-training over two feature views.
 * @example
 * ```ts
 * import { coTraining, gaussianNaiveBayes } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [0.2, 0.1], [0.1, 0.3], [0.3, 0.2], [5, 5], [5.2, 5.1], [5.1, 5.3], [5.3, 5.2]]
 * const f = coTraining({ estimator: gaussianNaiveBayes(), growth: 2 }).fit({ x, y: [0, 0, -1, -1, 1, 1, -1, -1] })
 * toFlat(f.predict([[0.1, 0.1], [5.1, 5.2]])) // => [0, 1]
 * ```
 */
export function coTraining<E extends Estimator>({
  estimator: base,
  ...hyper
}: Partial<Omit<CoTrainingHyper, 'estimator'>> & { readonly estimator: E }): Holding<
  CoTrainingEstimator,
  E,
  'estimator'
> {
  checkOptions(
    'co-training',
    { ...hyper, estimator: base },
    {
      unlabelled: 'number',
      threshold: 'number',
      maxRounds: 'number',
      viewA: 'any',
      viewB: 'any',
      growth: 'number',
      pool: 'number',
      estimator: 'any',
    },
  )
  const h: CoTrainingHyper = { estimator: base, ...CO_DEFAULTS, ...hyper }
  return holding(
    observable<
      CoTrainingHyper,
      CoTrainingState,
      CoTrainingParams,
      PseudoLabelVerbs,
      never,
      PseudoLabelAnswers,
      CoTrainingFitChannels,
      CoTrainingPredictChannels
    >(
      {
        channels: { fit: CO_TRAINING_FIT, predict: CO_TRAINING_PREDICT },
        chain: coChain,
        name: 'co-training',
        kind: 'classifier',
        defaults: h,
        hyperSpace: (c) =>
          dict({
            growth: int(1, 50, { default: c.growth, label: 'rows labelled per round' }),
            threshold: real(0, 1, { default: c.threshold, label: 'confidence threshold' }),
          }),
        algorithm: (data, c) => coTrainingAlgorithm(data, c),
        maxSteps: (c) => c.maxRounds + 2,
        params: (s, data, c) => {
          const mm = matrixView(data.x, 'coTraining')
          const [va, vb] = viewsOf(mm.d, c.viewA, c.viewB)
          return {
            ...s,
            labels: markedLabels(s.labels, c.unlabelled ?? UNLABELLED),
            classes: readPartial(data, 'coTraining', true, c.unlabelled ?? UNLABELLED).classes,
            d: mm.d,
            viewA: va,
            viewB: vb,
          }
        },
        verbs: coVerbs,
      },
      h,
    ),
    'estimator',
    base,
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Tri-training

/** The hyperparameters of {@link triTraining}. */
export interface TriTrainingHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The base classifier of all three members. */
  readonly estimator: Estimator
  readonly maxRounds: number
}

/** The state of {@link triTrainingAlgorithm}: three models and what Zhou and Li track for each. */
export type TriTrainingState = {
  readonly round: number
  readonly models: Json[]
  /** The error estimate e' of each member at its last update. */
  readonly errors: number[]
  /** The number of pseudo-labelled rows l' of each member at its last update. */
  readonly sizes: number[]
  /** The error of each pair's agreement on the labelled rows, as estimated this round (for member i, the other two). */
  readonly agreement: number[]
  /** How many members were refitted this round. */
  readonly updated: number
  readonly stop: PseudoLabelStop
}

/** The fitted parameters of {@link triTraining}. */
export type TriTrainingParams = TriTrainingState & {
  readonly classes: number[]
  readonly d: number
  readonly transduction: number[]
}

/**
 * Tri-training as an algorithm (Zhou and Li 2005): three classifiers fitted on bootstrap samples of the labelled rows;
 * each round, each is retrained on the labelled rows plus the unlabelled rows on which the other two agree, but only
 * when the estimated error of that agreement fell (the paper's conditions, with the subsampling that keeps the noise
 * rate in check). It stops when no member changes. Logs `updated`, `errorA`, `errorB` and `errorC` (the agreement error
 * of the other two members on the labelled rows).
 *
 * @param data - Features, and targets with `-1` for the unlabelled rows.
 * @param hyper - The base and the round budget.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, triTrainingAlgorithm } from 'omai-engine/learn'
 * triTrainingAlgorithm({ x: [[0], [1], [2]], y: [0, 1, -1] }, { estimator: gaussianNaiveBayes(), maxRounds: 3 }).name // => 'tri-training'
 * ```
 */
export function triTrainingAlgorithm(
  data: LearnData,
  hyper: TriTrainingHyper,
): Algorithm<TriTrainingState, keyof TriTrainingChannels> {
  const who = 'triTraining'
  const { m, y } = readPartial(data, who, false, hyper.unlabelled ?? UNLABELLED)
  const lab = labelledRows(y)
  const unl = unlabelledRows(y)
  const xl = tensorOfRows(m, lab)
  const xu = tensorOfRows(m, unl)
  const labelOf = (r: number): number => y[lab[r] ?? 0] ?? 0
  const fitOn = (
    rowsL: readonly number[],
    pseudo: readonly { u: number; label: number }[],
    key: Key,
    parent?: RunOptions['parent'],
  ): Json => {
    const rows = [...rowsL.map((r) => lab[r] ?? 0), ...pseudo.map((p) => unl[p.u] ?? 0)]
    const labels = [...rowsL.map(labelOf), ...pseudo.map((p) => p.label)]
    const sub = takeData(data, rows)
    return hyper.estimator.fit({ ...sub, y: rowsTensor(labels, [rows.length]) }, innerFitOptions({}, key, parent))
      .params
  }
  return {
    name: 'tri-training',
    config: { base: hyper.estimator.name, maxRounds: hyper.maxRounds },
    schema: channelSchema(triTrainingChannels),
    init: (key, _watching, run) => {
      const allRows = lab.map((_, r) => r)
      const classesL = new Set(allRows.map(labelOf)).size
      const models = [0, 1, 2].map((i) => {
        // A bootstrap sample of the labelled rows; one that misses a class falls back to all of them.
        const boot = Array.from(randint(foldIn(key, 10 + i), [lab.length], 0, lab.length).data)
        const rowsL = new Set(boot.map(labelOf)).size < classesL ? allRows : boot
        return fitOn(rowsL, [], foldIn(key, 20 + i), run)
      })
      return {
        round: 0,
        models,
        errors: [0.5, 0.5, 0.5],
        sizes: [0, 0, 0],
        agreement: [0.5, 0.5, 0.5],
        updated: 0,
        stop: unl.length === 0 ? 'all-labelled' : 'running',
      }
    },
    step: (s, ctx) => {
      const round = s.round + 1
      const fits = s.models.map((p) => hyper.estimator.revive(p))
      const onL = fits.map((f) => predicted(f, xl))
      const onU = fits.map((f) => predicted(f, xu))
      const models = [...s.models]
      const errors = [...s.errors]
      const sizes = [...s.sizes]
      const currentErrors = [0.5, 0.5, 0.5]
      let updated = 0
      for (let i = 0; i < 3; i++) {
        const j = (i + 1) % 3
        const k = (i + 2) % 3
        let agree = 0
        let wrong = 0
        for (let r = 0; r < lab.length; r++) {
          if (onL[j]?.[r] === onL[k]?.[r]) {
            agree++
            if (onL[j]?.[r] !== labelOf(r)) wrong++
          }
        }
        const e = agree === 0 ? 0.5 : wrong / agree
        currentErrors[i] = e
        const ePrev = s.errors[i] ?? 0.5
        if (!(e < ePrev)) continue
        let pseudo = unl
          .map((_, u) => u)
          .filter((u) => onU[j]?.[u] === onU[k]?.[u])
          .map((u) => ({ u, label: onU[j]?.[u] ?? 0 }))
        let lPrev = s.sizes[i] ?? 0
        if (lPrev === 0) lPrev = Math.floor(e / (ePrev - e) + 1)
        let update = false
        if (lPrev < pseudo.length) {
          if (e * pseudo.length < ePrev * lPrev) update = true
          else if (lPrev > e / (ePrev - e)) {
            const keep = Math.ceil((ePrev * lPrev) / e - 1)
            const order = Array.from(permutation(foldIn(ctx.key, 100 * round + i), pseudo.length).data).slice(0, keep)
            pseudo = order.map((r) => pseudo[r] ?? { u: 0, label: 0 })
            update = true
          }
        }
        if (update) {
          models[i] = fitOn(
            lab.map((_, r) => r),
            pseudo,
            foldIn(ctx.key, 1000 * round + i),
            ctx.run,
          )
          errors[i] = e
          sizes[i] = pseudo.length
          updated++
        } else sizes[i] = lPrev
      }
      return {
        round,
        models,
        errors,
        sizes,
        updated,
        agreement: currentErrors,
        stop: updated === 0 ? 'no-change' : round >= hyper.maxRounds ? 'max-iter' : 'running',
      }
    },
    done: (s) => (s.models.some((model) => brokenFit(hyper.estimator, model, data.x)) ? 'diverged' : doneOf(s.stop)),
    reason: (s, _t, status) => (status === 'diverged' ? BROKEN_BASE : reasonOf(s.stop, hyper.maxRounds)),
    observe: (s): ObservationOf<TriTrainingChannels> => ({
      metrics: {
        updated: s.updated,
        errorA: s.agreement[0] ?? 0.5,
        errorB: s.agreement[1] ?? 0.5,
        errorC: s.agreement[2] ?? 0.5,
      },
    }),
  }
}

/** The three members: their votes, their mean probability where the base has one, and the majority vote. */
function triVoting(p: { readonly models: readonly Json[]; readonly classes: readonly number[] }, h: TriTrainingHyper) {
  const fits = p.models.map((q) => h.estimator.revive(q))
  const classes = p.classes
  const canProba = fits.every((f) => f.predictProba !== undefined)
  const votesAt = (x: TensorLike) => fits.map((f) => predicted(f, x))
  const meanAt = (x: TensorLike): { readonly p: Float64Array; readonly k: number } => {
    const parts = fits.map((f) => probaOf(f, x, 'triTraining'))
    const k = parts[0]?.k ?? 1
    const out = new Float64Array(parts[0]?.p.length ?? 0)
    for (const q of parts) for (let i = 0; i < out.length; i++) out[i] = (out[i] ?? 0) + (q.p[i] ?? 0) / parts.length
    return { p: out, k }
  }
  const majority = (votes: ReturnType<typeof votesAt>, mean: ReturnType<typeof meanAt> | undefined): Tensor => {
    const n = votes[0]?.length ?? 0
    return rowsTensor(
      Array.from({ length: n }, (_, r) => {
        const tally = new Map<number, number>()
        for (const v of votes) tally.set(v[r] ?? 0, (tally.get(v[r] ?? 0) ?? 0) + 1)
        const best = maxOf([...tally.values()])
        const tied = Array.from(tally)
          .filter(([, c]) => c === best)
          .map(([label]) => label)
        if (tied.length === 1 || mean === undefined) return minOf(tied)
        const k = mean.k
        return tied.reduce((a, b) => {
          const ia = classes.indexOf(a)
          const ib = classes.indexOf(b)
          return (mean.p[r * k + ia] ?? 0) >= (mean.p[r * k + ib] ?? 0) ? a : b
        })
      }),
      [n],
    )
  }
  return { fits, canProba, votesAt, meanAt, majority }
}

/** A query of a tri-trained classifier: the three votes, the mean probability and the majority. */
function triChain(p: TriTrainingParams, h: TriTrainingHyper): PseudoChain<TriTrainingPredictChannels> {
  const { canProba, votesAt, meanAt, majority } = triVoting(p, h)
  return (x, step) => {
    const votes = step('votes', () => votesAt(x))
    const mean = step('mean', () => (canProba ? meanAt(x) : undefined))
    const proba = step('proba', () => {
      const { p: out, k } = meanAt(x)
      return rowsTensor(out, [out.length / k, k])
    })
    return {
      answers: {
        predicted: step('predicted', () => majority(votes(), mean())),
        ...(canProba ? { proba } : {}),
      },
      channels: {
        'query/members': step('query/members', () => ({
          values: stack(
            votes().map((v) => rowsTensor(v, [v.length])),
            1,
          ) as Tensor<'float64'>,
        })),
        'query/score': step('query/score', () => {
          const m = mean()
          return m === undefined ? null : { values: rowsTensor(m.p, [m.p.length / m.k, m.k]) as Tensor<'float64'> }
        }),
      },
    }
  }
}

function triVerbs(
  p: TriTrainingParams,
  h: TriTrainingHyper,
  chain: Read<PseudoLabelAnswers, TriTrainingPredictChannels>,
): PseudoLabelVerbs {
  const { fits, canProba } = triVoting(p, h)
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    ...(canProba ? { predictProba: (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor } : {}),
    score: accuracyOf(predict),
    classes: fits[0]?.classes ?? p.classes,
    nFeaturesIn: p.d,
    transduction: p.transduction,
    labelledIter: p.transduction.map(() => 0),
  }
}

/** `triTraining` with typed observables: nothing is recorded unless switched on. */
export type TriTrainingEstimator = ObservableEstimator<
  TriTrainingHyper,
  TriTrainingState,
  TriTrainingParams,
  PseudoLabelVerbs,
  never,
  PseudoLabelAnswers,
  TriTrainingFitChannels,
  TriTrainingPredictChannels
>

/**
 * Tri-training over any classifier (Zhou and Li 2005): three members that label unlabelled rows for one another when
 * the other two agree. The fitted value is their majority vote (ties broken by the mean probability when the base has
 * one); `transduction` holds the given labels and, for the unlabelled rows, the vote.
 *
 * @param base - The base classifier.
 * @param hyper - `maxRounds`.
 * @returns The estimator.
 * @index estimator Semi-supervised tri-training.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, triTraining } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.1], [0.2], [0.3], [5], [5.1], [5.2], [5.3]]
 * const f = triTraining({ estimator: gaussianNaiveBayes() }).fit({ x, y: [0, 0, -1, -1, 1, 1, -1, -1] })
 * toFlat(f.predict([[0.15], [5.15]])) // => [0, 1]
 * ```
 */
export function triTraining<E extends Estimator>({
  estimator: base,
  ...hyper
}: Partial<Omit<TriTrainingHyper, 'estimator'>> & { readonly estimator: E }): Holding<
  TriTrainingEstimator,
  E,
  'estimator'
> {
  checkOptions(
    'tri-training',
    { ...hyper, estimator: base },
    { unlabelled: 'number', maxRounds: 'number', estimator: 'any' },
  )
  const h: TriTrainingHyper = { estimator: base, maxRounds: 30, unlabelled: UNLABELLED, ...hyper }
  return holding(
    observable<
      TriTrainingHyper,
      TriTrainingState,
      TriTrainingParams,
      PseudoLabelVerbs,
      never,
      PseudoLabelAnswers,
      TriTrainingFitChannels,
      TriTrainingPredictChannels
    >(
      {
        channels: { fit: TRI_TRAINING_FIT, predict: TRI_TRAINING_PREDICT },
        chain: triChain,
        name: 'tri-training',
        kind: 'classifier',
        defaults: h,
        algorithm: (data, c) => triTrainingAlgorithm(data, c),
        maxSteps: (c) => c.maxRounds + 2,
        params: (s, data, c) => {
          const { m, y, classes } = readPartial(data, 'triTraining', true, c.unlabelled ?? UNLABELLED)
          const voting = triVoting({ models: s.models, classes }, c)
          const all = fromView(m)
          const mean = voting.canProba ? voting.meanAt(all) : undefined
          const v = toFlat(voting.majority(voting.votesAt(all), mean))
          return {
            ...s,
            classes,
            d: m.d,
            transduction: Array.from(y, (label, i) => (Number.isNaN(label) ? (v[i] ?? label) : label)),
          }
        },
        verbs: triVerbs,
      },
      h,
    ),
    'estimator',
    base,
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Label propagation and label spreading

/** The hyperparameters of {@link labelPropagation} and {@link labelSpreading}. */
export interface GraphLabelHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /**
   * `rbf` weights every pair by exp(-gamma |x - y|^2); `knn` connects each row to its `nNeighbors` nearest (itself
   * included); `precomputed` takes the weights as `x` itself, the adjacency matrix `[n, n]` of a graph on the rows
   * (symmetric and non-negative), and a query's weights to the fitted nodes `[queries, n]`.
   */
  readonly kernel: 'rbf' | 'knn' | 'precomputed'
  readonly gamma: number
  readonly nNeighbors: number
  /** The share of the neighbours' labels kept by spreading, in (0, 1) (ignored by propagation). */
  readonly alpha: number
  readonly maxIterations: number
  /** Stop when the labels' total change falls below this. */
  readonly tol: number
}

/** The state of the diffusion: the label distributions `[n, k]` and how much they moved at the last step. */
export type GraphLabelState = {
  readonly f: Float64Array
  readonly change: number
  readonly iter: number
}

/** The fitted parameters of {@link labelPropagation} and {@link labelSpreading}. */
export type GraphLabelParams = {
  readonly classes: number[]
  /** The training rows, row-major. */
  readonly x: number[]
  readonly n: number
  readonly d: number
  /** The label distributions `[n, k]` row-major, each row normalised to sum to one. */
  readonly distributions: number[]
  readonly kernel: 'rbf' | 'knn' | 'precomputed'
  readonly gamma: number
  readonly nNeighbors: number
  readonly iter: number
}

/** What a fitted label propagation offers. */
export interface GraphLabelVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  /** The label of each training row: the class with most mass. */
  readonly transduction: readonly number[]
  /** The label distributions `[n, k]` of the training rows. */
  readonly labelDistributions: readonly (readonly number[])[]
}

/** The weights of the similarity graph `[n, n]`, row-major: the kernel, the 0/1 neighbour graph, or `x` itself. */
function similarity(m: MatrixView, h: GraphLabelHyper): Float64Array {
  if (h.kernel === 'precomputed') {
    const given = fromView(m)
    if (
      m.n !== m.d ||
      !item(all(equal(given, transpose(given))) as Tensor) ||
      !item(all(greaterEqual(given, 0)) as Tensor)
    )
      throw new OmaiError('value', 'label propagation: a precomputed graph is a symmetric, non-negative [n, n] matrix')
    return given.data
  }
  if (h.kernel === 'rbf') {
    const resolved: ResolvedKernel = { kernel: 'rbf', gamma: h.gamma, degree: 3, coef0: 1 }
    return kernelMatrix({ kernel: 'rbf' }, resolved, fromView(m))
  }
  const k = Math.min(h.nNeighbors, m.n)
  const nb = kNearest(fromView(m), undefined, k)
  const idx = nb.indices.data
  const w = new Float64Array(m.n * m.n)
  for (let i = 0; i < m.n; i++) for (let c = 0; c < k; c++) w[i * m.n + (idx[i * k + c] ?? 0)] = 1
  return w
}

/**
 * The matrix a diffusion step multiplies by. Propagation: the weights divided by the column sums (scikit-learn's
 * normalisation: row `i` by the sum of column `i` for the dense kernel, entry `(i, j)` by the sum of column `j` for the
 * neighbour graph). Spreading: `W_ij / sqrt(c_i c_j)` off the diagonal and zero on it, `c` the column sums without the
 * diagonal (the normalised Laplacian of scipy, negated).
 */
function transitionOf(
  w: Float64Array,
  n: number,
  h: GraphLabelHyper,
  variant: 'propagation' | 'spreading',
): Float64Array {
  const colSum = new Float64Array(n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) colSum[j] = (colSum[j] ?? 0) + (w[i * n + j] ?? 0)
  const out = new Float64Array(n * n)
  if (variant === 'propagation') {
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        // A node with no edge takes nothing from anyone: its row stays zero.
        const z = (h.kernel === 'knn' ? colSum[j] : colSum[i]) || 1
        out[i * n + j] = (w[i * n + j] ?? 0) / z
      }
    return out
  }
  const c = Float64Array.from(colSum, (v, j) => {
    const off = v - (w[j * n + j] ?? 0)
    return off === 0 ? 1 : off
  })
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) if (i !== j) out[i * n + j] = (w[i * n + j] ?? 0) / Math.sqrt((c[i] ?? 1) * (c[j] ?? 1))
  return out
}

function graphAlgorithm(
  variant: 'propagation' | 'spreading',
  data: LearnData,
  h: GraphLabelHyper,
): Algorithm<GraphLabelState> {
  const who = variant === 'propagation' ? 'labelPropagation' : 'labelSpreading'
  const { m, y, classes } = readPartial(data, who, true, h.unlabelled ?? UNLABELLED)
  if (variant === 'spreading' && !(h.alpha > 0 && h.alpha < 1)) {
    throw new OmaiError('value', `${who}: alpha must be in (0, 1), got ${h.alpha}`)
  }
  const k = classes.length
  const n = m.n
  const g = transitionOf(similarity(m, h), n, h, variant)
  const labelled = Uint8Array.from(y, (v) => (Number.isNaN(v) ? 0 : 1))
  const clamp = new Float64Array(n * k)
  for (let i = 0; i < n; i++) if (labelled[i] === 1) clamp[i * k + classes.indexOf(y[i] ?? 0)] = 1
  const initial = Float64Array.from(clamp)
  const total = (a: Float64Array, b: Float64Array): number => {
    let s = 0
    for (let i = 0; i < a.length; i++) s += Math.abs((a[i] ?? 0) - (b[i] ?? 0))
    return s
  }
  return {
    name: variant === 'propagation' ? 'label-propagation' : 'label-spreading',
    config: { kernel: h.kernel, gamma: h.gamma, nNeighbors: h.nNeighbors, alpha: h.alpha, rows: n, classes: k },
    schema: channelSchema(graphLabelChannels),
    init: () => ({ f: initial, change: total(initial, new Float64Array(n * k)), iter: 0 }),
    step: (s) => {
      const next = dgemm(g, s.f, n, n, k)
      for (let i = 0; i < n; i++) {
        if (variant === 'propagation') {
          let z = 0
          for (let c = 0; c < k; c++) z += next[i * k + c] ?? 0
          const div = z === 0 ? 1 : z
          for (let c = 0; c < k; c++)
            next[i * k + c] = labelled[i] === 1 ? (clamp[i * k + c] ?? 0) : (next[i * k + c] ?? 0) / div
        } else {
          for (let c = 0; c < k; c++)
            next[i * k + c] =
              h.alpha * (next[i * k + c] ?? 0) + (1 - h.alpha) * (clamp[i * k + c] ?? 0) * (labelled[i] === 1 ? 1 : 0)
        }
      }
      return { f: next, change: total(next, s.f), iter: s.iter + 1 }
    },
    done: (s) => (s.change < h.tol ? 'converged' : s.iter >= h.maxIterations ? 'completed' : undefined),
    observe: (s): ObservationOf<GraphLabelChannels> => ({
      metrics: {
        change: s.change,
        clampedMass: labelledRows(y).reduce((a, i) => a + classes.reduce((b, _, c) => b + (s.f[i * k + c] ?? 0), 0), 0),
      },
    }),
  }
}

/** Normalise the rows of an `[n, k]` array to sum to one (rows of zeros become uniform). */
function normaliseRows(f: ArrayLike<number>, k: number): Float64Array {
  const out = new Float64Array(f.length)
  for (let i = 0; i < f.length / k; i++) {
    let z = 0
    for (let c = 0; c < k; c++) z += f[i * k + c] ?? 0
    for (let c = 0; c < k; c++) out[i * k + c] = z > 0 ? (f[i * k + c] ?? 0) / z : 1 / k
  }
  return out
}

/**
 * A query of a graph labelling: the weight of each training row, their label distributions summed with those weights,
 * and the normalised sum, which is the probability.
 */
function graphChain(p: GraphLabelParams): Chain<ClassifierAnswers, GraphLabelPredictChannels> {
  const k = p.classes.length
  const train = rowsTensor(p.x, [p.n, p.d])
  const kk = Math.min(p.nNeighbors, p.n)
  return (x, step) => {
    const near = step('near', () => {
      const q = matrixView(x, 'labelPropagation', { nFeatures: p.d })
      // A precomputed graph's queries are their own weights to the fitted nodes.
      if (p.kernel === 'precomputed') return { m: q.n, weights: q.data, neighbours: undefined }
      if (p.kernel === 'rbf') {
        const resolved: ResolvedKernel = { kernel: 'rbf', gamma: p.gamma, degree: 3, coef0: 1 }
        return { m: q.n, weights: kernelMatrix({ kernel: 'rbf' }, resolved, fromView(q), train), neighbours: undefined }
      }
      return { m: q.n, weights: undefined, neighbours: kNearest(train, fromView(q), kk).indices.data }
    })
    const mass = step('mass', () => {
      const { m, weights, neighbours } = near()
      const out = new Float64Array(m * k)
      if (weights !== undefined) {
        for (let r = 0; r < m; r++)
          for (let i = 0; i < p.n; i++)
            for (let c = 0; c < k; c++)
              out[r * k + c] = (out[r * k + c] ?? 0) + (weights[r * p.n + i] ?? 0) * (p.distributions[i * k + c] ?? 0)
      } else {
        for (let r = 0; r < m; r++)
          for (let j = 0; j < kk; j++)
            for (let c = 0; c < k; c++)
              out[r * k + c] = (out[r * k + c] ?? 0) + (p.distributions[(neighbours?.[r * kk + j] ?? 0) * k + c] ?? 0)
      }
      return out
    })
    const proba = step('normalised', () => normaliseRows(mass(), k))
    return {
      answers: {
        predicted: step('predicted', () => {
          const pr = proba()
          return rowsTensor(
            Array.from({ length: pr.length / k }, (_, r) => p.classes[argmaxRow(pr, r * k, k)] ?? 0),
            [pr.length / k],
          )
        }),
        proba: step('proba', () => rowsTensor(proba(), [near().m, k])),
      },
      channels: {
        'query/weights': step('query/weights', () => {
          const { m, weights, neighbours } = near()
          if (weights !== undefined) return rowsTensor(weights, [m, p.n]) as Tensor<'float64'>
          // The neighbour graph weighs each of a query's neighbours by one.
          const chosen = fromStorage(Int32Array.from(neighbours ?? []), [m, kk], 'int32')
          return sum(oneHot(chosen, p.n), 1) as Tensor<'float64'>
        }),
        'query/score': step('query/score', () => rowsTensor(mass(), [near().m, k]) as Tensor<'float64'>),
      },
    }
  }
}

function graphVerbs(p: GraphLabelParams, chain: Read<ClassifierAnswers, GraphLabelPredictChannels>): GraphLabelVerbs {
  const k = p.classes.length
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    predictProba: (x) => chain(x).answers.proba(),
    score: accuracyOf(predict),
    classes: p.classes,
    nFeaturesIn: p.d,
    transduction: Array.from({ length: p.n }, (_, i) => p.classes[argmaxRow(p.distributions, i * k, k)] ?? 0),
    labelDistributions: Array.from({ length: p.n }, (_, i) => p.distributions.slice(i * k, (i + 1) * k)),
  }
}

function graphEstimator(
  variant: 'propagation' | 'spreading',
  defaults: GraphLabelHyper,
  hyper: Partial<GraphLabelHyper>,
): GraphLabelEstimator {
  const name = variant === 'propagation' ? 'label-propagation' : 'label-spreading'
  return observable<
    GraphLabelHyper,
    GraphLabelState,
    GraphLabelParams,
    GraphLabelVerbs,
    never,
    ClassifierAnswers,
    GraphLabelFitChannels,
    GraphLabelPredictChannels
  >(
    {
      channels: { fit: GRAPH_LABEL_FIT, predict: GRAPH_LABEL_PREDICT },
      chain: graphChain,
      name,
      kind: 'classifier',
      defaults: { ...defaults, ...hyper },
      hyperSpace: (c) =>
        dict({
          gamma: real(1e-2, 1e3, { log: true, default: c.gamma, label: 'rbf gamma' }),
          nNeighbors: int(1, 50, { default: c.nNeighbors, label: 'neighbours' }),
          ...(variant === 'spreading' ? { alpha: real(0.01, 0.99, { default: c.alpha, label: 'alpha' }) } : {}),
        }),
      algorithm: (data, c) => graphAlgorithm(variant, data, c),
      maxSteps: (c) => c.maxIterations + 1,
      params: (s, data, c) => {
        const { m, classes } = readPartial(data, name, true, c.unlabelled ?? UNLABELLED)
        return {
          classes,
          x: Array.from(m.data),
          n: m.n,
          d: m.d,
          distributions: Array.from(normaliseRows(s.f, classes.length)),
          kernel: c.kernel,
          gamma: c.gamma,
          nNeighbors: c.nNeighbors,
          iter: s.iter,
        }
      },
      verbs: (p, _c, chain) => graphVerbs(p, chain),
    },
    { ...defaults, ...hyper },
  )
}

/**
 * Label propagation as an algorithm (`sklearn.semi_supervised.LabelPropagation`, Zhu and Ghahramani 2002): the label
 * distributions of the rows are repeatedly replaced by the weighted average of their neighbours', renormalised, with
 * the labelled rows clamped to their label. One diffusion step per step; logs `change` and `clampedMass`.
 *
 * @param data - Features, and targets with `-1` for the unlabelled rows.
 * @param hyper - The graph (`kernel`, `gamma`, `nNeighbors`) and the stopping rule (`maxIterations`, `tol`).
 * @returns The algorithm.
 * @example
 * ```ts
 * import { labelPropagationAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = labelPropagationAlgorithm({ x: [[0], [1], [10], [11]], y: [0, -1, 1, -1] }, { kernel: 'rbf', gamma: 0.5, nNeighbors: 7, alpha: 0.2, maxIterations: 1000, tol: 1e-3 })
 * runAlgorithm(alg, { maxSteps: 1000 }).status // => 'converged'
 * ```
 */
export function labelPropagationAlgorithm(
  data: LearnData,
  hyper: GraphLabelHyper,
): Algorithm<GraphLabelState, keyof GraphLabelChannels> {
  return graphAlgorithm('propagation', data, hyper)
}

/**
 * Label spreading as an algorithm (`sklearn.semi_supervised.LabelSpreading`, Zhou et al. 2004): the label distributions
 * move to `alpha S F + (1 - alpha) Y` with `S` the symmetrically normalised similarity, so the given labels are held
 * softly rather than clamped. One step per iteration; logs `change` and `clampedMass`.
 *
 * @param data - Features, and targets with `-1` for the unlabelled rows.
 * @param hyper - As {@link labelPropagationAlgorithm}, with `alpha` in (0, 1).
 * @returns The algorithm.
 * @example
 * ```ts
 * import { labelSpreadingAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = labelSpreadingAlgorithm({ x: [[0], [1], [10], [11]], y: [0, -1, 1, -1] }, { kernel: 'rbf', gamma: 0.5, nNeighbors: 7, alpha: 0.2, maxIterations: 30, tol: 1e-3 })
 * runAlgorithm(alg, { maxSteps: 30 }).status // => 'converged'
 * ```
 */
export function labelSpreadingAlgorithm(
  data: LearnData,
  hyper: GraphLabelHyper,
): Algorithm<GraphLabelState, keyof GraphLabelChannels> {
  return graphAlgorithm('spreading', data, hyper)
}

/** `labelPropagation` and `labelSpreading` with typed observables: nothing is recorded unless switched on. */
export type GraphLabelEstimator = ObservableEstimator<
  GraphLabelHyper,
  GraphLabelState,
  GraphLabelParams,
  GraphLabelVerbs,
  never,
  ClassifierAnswers,
  GraphLabelFitChannels,
  GraphLabelPredictChannels
>

/**
 * Label propagation (`sklearn.semi_supervised.LabelPropagation`): labels diffuse over an RBF or neighbour graph with the
 * given labels clamped. Predicting a new row averages the training rows' distributions with its graph weights. The
 * defaults are scikit-learn's (`rbf`, gamma 20, 7 neighbours, 1000 iterations, tolerance 1e-3).
 *
 * With `kernel: 'precomputed'` it classifies the nodes of a given graph: `x` is its adjacency matrix, and it converges
 * to the harmonic solution of {@link harmonicLabels}, one step of averaging over neighbours at a time. Compare
 * `gcnClassifier` on the same matrix.
 *
 * @param hyper - `kernel`, `gamma`, `nNeighbors`, `maxIterations`, `tol`.
 * @returns The estimator; the fitted value has `transduction` and `labelDistributions` of the training rows.
 * @index estimator Semi-supervised labelling by propagation over a neighbour graph.
 * @example
 * ```ts
 * import { labelPropagation } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const f = labelPropagation({ gamma: 0.5 }).fit({ x: [[0], [1], [2], [10], [11], [12]], y: [0, -1, -1, 1, -1, -1] })
 * f.transduction // => [0, 0, 0, 1, 1, 1]
 * toFlat(f.predict([[1.5], [10.5]])) // => [0, 1]
 *
 * // A path 0 - 1 - 2 - 3 with its ends labelled.
 * const path = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
 * labelPropagation({ kernel: 'precomputed' }).fit({ x: path, y: [0, -1, -1, 1] }).transduction // => [0, 0, 1, 1]
 * ```
 */
export function labelPropagation(hyper: Partial<GraphLabelHyper> = {}): GraphLabelEstimator {
  checkOptions('label-propagation', hyper, {
    unlabelled: 'number',
    kernel: ['rbf', 'knn', 'precomputed'],
    gamma: 'number',
    nNeighbors: 'number',
    alpha: 'number',
    maxIterations: 'number',
    tol: 'number',
  })
  return graphEstimator(
    'propagation',
    { kernel: 'rbf', gamma: 20, nNeighbors: 7, alpha: 0.2, maxIterations: 1000, tol: 1e-3 },
    hyper,
  )
}

/**
 * Label spreading (`sklearn.semi_supervised.LabelSpreading`): the soft-clamped, symmetrically normalised version of
 * {@link labelPropagation}, robust to a few wrong labels. The defaults are scikit-learn's (`alpha` 0.2, 30 iterations).
 *
 * @param hyper - `kernel`, `gamma`, `nNeighbors`, `alpha`, `maxIterations`, `tol`.
 * @returns The estimator.
 * @index estimator Semi-supervised label spreading on a graph.
 * @example
 * ```ts
 * import { labelSpreading } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const f = labelSpreading({ gamma: 0.5 }).fit({ x: [[0], [1], [2], [10], [11], [12]], y: [0, -1, -1, 1, -1, -1] })
 * toFlat(f.predict([[1.5], [10.5]])) // => [0, 1]
 * ```
 */
export function labelSpreading(hyper: Partial<GraphLabelHyper> = {}): GraphLabelEstimator {
  checkOptions('label-spreading', hyper, {
    unlabelled: 'number',
    kernel: ['rbf', 'knn', 'precomputed'],
    gamma: 'number',
    nNeighbors: 'number',
    alpha: 'number',
    maxIterations: 'number',
    tol: 'number',
  })
  return graphEstimator(
    'spreading',
    { kernel: 'rbf', gamma: 20, nNeighbors: 7, alpha: 0.2, maxIterations: 30, tol: 1e-3 },
    hyper,
  )
}

/** The result of an exact graph labelling. */
export interface GraphLabelling {
  /** The scores `[n, k]`: the harmonic class probabilities, or the row-normalised spreading scores. */
  readonly scores: Tensor
  /** The label of every row: the given one, the class with the highest score, or `-1` for a row no label reaches. */
  readonly labels: number[]
  /** The classes, in the column order of the scores. */
  readonly classes: number[]
}

/** A square affinity, the labels (`-1` or NaN unlabelled), the classes and the one-hot targets of the labelled rows. */
function readGraphLabels(
  w: TensorLike,
  labels: TensorLike,
  who: string,
): {
  readonly a: Tensor
  readonly n: number
  readonly y: number[]
  readonly classes: number[]
  readonly index: number[]
} {
  const a = cast(asTensor(w), 'float64') as Tensor
  const n = a.shape[0] ?? 0
  if (a.shape.length !== 2 || a.shape[1] !== n)
    throw new OmaiError('shape', `${who}: the affinity must be square [n, n]`)
  const y = toFlat(asTensor(labels))
  if (y.length !== n) throw new OmaiError('shape', `${who}: ${n} rows but ${y.length} labels`)
  const classes = [...new Set(y.filter((v) => !isUnlabelled(v)))].sort((p, q) => p - q)
  if (classes.length === 0) throw new OmaiError('value', `${who}: needs at least one labelled row`)
  return { a, n, y, classes, index: y.map((v) => (isUnlabelled(v) ? -1 : classes.indexOf(v))) }
}

/** The label of each row from its scores: the class with the highest score, `-1` for a row of zeros. */
function labelsFromScores(scores: Tensor, classes: readonly number[]): number[] {
  const k = classes.length
  const flat = toFlat(scores)
  return Array.from({ length: flat.length / k }, (_, i) => {
    const row = flat.slice(i * k, (i + 1) * k)
    return maxOf(row) > 0 ? (classes[argmaxOf(row)] ?? UNLABELLED) : UNLABELLED
  })
}

/**
 * The harmonic solution of label propagation (Zhu, Ghahramani and Lafferty 2003), exactly: on a graph with affinity
 * `W`, the class probabilities of the unlabelled rows are `F_U = (D_UU - W_UU)^-1 W_UL Y_L` (`D` the row sums), the
 * fixed point that iterative label propagation approaches, each value the weighted mean of its neighbours'. The given
 * rows keep their labels; an unlabelled row that no labelled row reaches through edges of positive weight keeps scores
 * of zero and the label `-1`. Build the affinity with `cluster.affinityMatrix`, `kernels.pairwiseKernels` or
 * `numerics/spatial.kNeighboursGraph`.
 *
 * @param w - The affinity `[n, n]` (non-negative, symmetric).
 * @param labels - The label of each row, `-1` (or NaN) for an unlabelled one.
 * @returns The scores `[n, k]`, the labels and the classes.
 * @throws OmaiError with code `shape` for an affinity that is not square or labels of another length, and `value` with no labelled row.
 * @index function The exact harmonic solution of graph label propagation.
 * @example
 * ```ts
 * import { harmonicLabels } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * // A path 0 - 1 - 2 - 3 with its ends labelled: the harmonic scores interpolate linearly.
 * const path = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
 * const exact = harmonicLabels(path, [0, -1, -1, 1])
 * exact.labels // => [0, 0, 1, 1]
 * toArray(exact.scores) // => [[1, 0], [0.6666666666666666, 0.3333333333333333], [0.33333333333333337, 0.6666666666666667], [0, 1]]
 * ```
 */
export function harmonicLabels(w: TensorLike, labels: TensorLike): GraphLabelling {
  const { a, n, y, classes, index } = readGraphLabels(w, labels, 'harmonicLabels')
  const k = classes.length
  const flat = a.data as ArrayLike<number>
  // The rows a labelled row reaches through edges of positive weight, in either direction.
  const reached = index.map((c) => c >= 0)
  const queue = index.flatMap((c, i) => (c >= 0 ? [i] : []))
  while (queue.length > 0) {
    const i = queue.pop() ?? 0
    for (let j = 0; j < n; j++) {
      if (!reached[j] && ((flat[i * n + j] ?? 0) > 0 || (flat[j * n + i] ?? 0) > 0)) {
        reached[j] = true
        queue.push(j)
      }
    }
  }
  const given = index.flatMap((c, i) => (c >= 0 ? [i] : []))
  const free = index.flatMap((c, i) => (c < 0 && reached[i] ? [i] : []))
  const cut = index.flatMap((c, i) => (c < 0 && !reached[i] ? [i] : []))
  const rows = (r: readonly number[]): Tensor => tensor(r as number[], { dtype: 'int32' })
  const targets = oneHot(
    tensor(
      given.map((i) => index[i] ?? 0),
      { dtype: 'int32' },
    ),
    k,
  )
  const parts: Value[] = [targets]
  if (free.length > 0) {
    const fromFree = takeTensor(a, rows(free), 0)
    const system = sub(diag(takeTensor(sum(a, 1), rows(free), 0)), takeTensor(fromFree, rows(free), 1))
    parts.push(solve(system, matmul(takeTensor(fromFree, rows(given), 1), targets)))
  }
  if (cut.length > 0) parts.push(zeros([cut.length, k]))
  const order = [...given, ...free, ...cut]
  const inverse = order.map(() => 0)
  for (const [p, i] of order.entries()) inverse[i] = p
  const scores = takeTensor(concat(parts, 0), rows(inverse), 0) as Tensor
  const out = labelsFromScores(scores, classes).map((v, i) => (index[i] === -1 ? v : (y[i] ?? v)))
  return { scores, labels: out, classes }
}

/**
 * The closed form of label spreading (Zhou, Bousquet, Lal, Weston and Schölkopf 2004): with `S = D^-1/2 W D^-1/2` (the
 * affinity without its diagonal) and `Y` the one-hot labels (zero rows for the unlabelled), the limit of
 * `F <- alpha S F + (1 - alpha) Y` is `F = (1 - alpha) (I - alpha S)^-1 Y`; the scores are its rows normalised to sum to
 * one (scikit-learn's `label_distributions_`). The given labels are held softly, so a wrong one can be outvoted.
 *
 * @param w - The affinity `[n, n]` (non-negative, symmetric; the diagonal is ignored).
 * @param labels - The label of each row, `-1` (or NaN) for an unlabelled one.
 * @param options - `alpha` in (0, 1), the share of the neighbours' labels (default 0.2).
 * @returns The scores `[n, k]`, the labels (`-1` for a row no label reaches) and the classes.
 * @throws OmaiError with code `value` for alpha outside (0, 1) or no labelled row.
 * @index function The closed form of label spreading on a given affinity.
 * @example
 * ```ts
 * import { spreadLabels } from 'omai-engine/learn'
 * const path = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
 * spreadLabels(path, [0, -1, -1, 1], { alpha: 0.5 }).labels // => [0, 0, 1, 1]
 * ```
 */
export function spreadLabels(
  w: TensorLike,
  labels: TensorLike,
  options: { readonly alpha?: number } = {},
): GraphLabelling {
  const { a, n, classes, index } = readGraphLabels(w, labels, 'spreadLabels')
  const alpha = options.alpha ?? 0.2
  if (!(alpha > 0 && alpha < 1)) throw new OmaiError('value', `spreadLabels: alpha must be in (0, 1), got ${alpha}`)
  const k = classes.length
  const offDiagonal = mul(a, sub(1, eye(n)))
  const scale = div(1, sqrt(maximum(sum(offDiagonal, 1), 1e-300)))
  const s = mul(mul(reshape(scale, [n, 1]), offDiagonal), reshape(scale, [1, n]))
  const known = index.map((c) => (c >= 0 ? 1 : 0))
  const y = mul(
    oneHot(
      tensor(
        index.map((c) => Math.max(c, 0)),
        { dtype: 'int32' },
      ),
      k,
    ),
    reshape(tensor(known), [n, 1]),
  )
  const f = mul(solve(sub(eye(n), mul(s, alpha)), y), 1 - alpha)
  const total = sum(f, 1, true)
  const scores = div(f, where(greater(total, 0), total, 1)) as Tensor
  return { scores, labels: labelsFromScores(scores, classes), classes }
}

// ---------------------------------------------------------------------------------------------------------------------
// Laplacian-regularised least squares

/** The hyperparameters of {@link laplacianRlsClassifier} and {@link laplacianRlsRegressor}. */
export interface LaplacianRlsHyper extends KernelChoice {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The ambient (RKHS) penalty gamma_A. */
  readonly gammaA: number
  /** The intrinsic (graph smoothness) penalty gamma_I: zero gives plain kernel ridge on the labelled rows. */
  readonly gammaI: number
  /** The neighbours of the graph. */
  readonly nNeighbors: number
  /** The scale of the graph's heat-kernel weights exp(-graphGamma |x - y|^2). */
  readonly graphGamma: number
  /** Use the symmetric normalised Laplacian instead of D - W. */
  readonly normalised: boolean
}

/** The state of the closed-form solve: nothing at step 0, the coefficients after it. */
export type LaplacianRlsState = { readonly alpha: number[]; readonly solved: boolean }

/** The fitted parameters of {@link laplacianRlsClassifier}. */
export type LaplacianRlsParams = {
  readonly classes: number[]
  readonly kernel: ResolvedKernel
  readonly x: number[]
  readonly n: number
  readonly d: number
  /** The expansion coefficients `[n, outputs]` row-major. */
  readonly alpha: number[]
  readonly outputs: number
}

/** What a fitted Laplacian RLS offers. */
export interface LaplacianRlsVerbs {
  readonly predict: (x: TensorLike) => Tensor
  /** The expansion's value: `[m]` for two classes or a regression, `[m, k]` otherwise. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly classes?: readonly number[]
  readonly nFeaturesIn: number
}

/** The Laplacian `[n, n]` of the symmetric kNN graph with heat-kernel weights. */
function graphLaplacian(m: MatrixView, h: LaplacianRlsHyper): Float64Array {
  const n = m.n
  const k = Math.min(h.nNeighbors + 1, n)
  const nb = kNearest(fromView(m), undefined, k, { excludeSelf: false })
  const idx = nb.indices.data
  const w = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let c = 0; c < k; c++) {
      const j = idx[i * k + c] ?? 0
      if (j === i) continue
      let d2 = 0
      for (let f = 0; f < m.d; f++) d2 += ((m.data[i * m.d + f] ?? 0) - (m.data[j * m.d + f] ?? 0)) ** 2
      const v = Math.exp(-h.graphGamma * d2)
      w[i * n + j] = v
      w[j * n + i] = v
    }
  const deg = Float64Array.from({ length: n }, (_, i) => {
    let s = 0
    for (let j = 0; j < n; j++) s += w[i * n + j] ?? 0
    return s
  })
  const l = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (h.normalised) {
        const z = Math.sqrt((deg[i] ?? 0) * (deg[j] ?? 0))
        l[i * n + j] = (i === j && (deg[i] ?? 0) > 0 ? 1 : 0) - (z > 0 ? (w[i * n + j] ?? 0) / z : 0)
      } else l[i * n + j] = (i === j ? (deg[i] ?? 0) : 0) - (w[i * n + j] ?? 0)
    }
  return l
}

/**
 * Laplacian RLS as an algorithm: step 0 is the zero function, step 1 the closed-form solve of
 * `(J K + gammaA l I + gammaI l / n^2 L K) alpha = Y`. Logs `labelledError` (mean squared error on the labelled rows)
 * and `smoothness` (the graph penalty `f^T L f` of the expansion over all rows).
 *
 * @param data - Features and targets (`-1` or NaN for unlabelled rows).
 * @param h - The kernel, the two penalties and the graph.
 * @param task - Classification (targets +-1, one-versus-rest) or regression.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { laplacianRlsAlgorithm } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const h = { kernel: 'rbf', gamma: 1, degree: 3, coef0: 1, gammaA: 0.1, gammaI: 1, nNeighbors: 1, graphGamma: 1, normalised: false } as const
 * runAlgorithm(laplacianRlsAlgorithm({ x: [[0], [1], [5]], y: [0, -1, 1] }, h), { maxSteps: 3 }).steps // => 1
 * ```
 */
export function laplacianRlsAlgorithm(
  data: LearnData,
  h: LaplacianRlsHyper,
  task: 'classification' | 'regression' = 'classification',
): Algorithm<LaplacianRlsState, keyof LaplacianRlsChannels> {
  const who = task === 'classification' ? 'laplacianRlsClassifier' : 'laplacianRlsRegressor'
  const m = matrixView(data.x, who)
  // A regression target of -1 is a value: only NaN marks an unlabelled row there.
  const y = partialTargets(data, who, task === 'classification' ? (h.unlabelled ?? UNLABELLED) : Number.NaN)
  const n = m.n
  const lab = labelledRows(y)
  const classes = task === 'classification' ? Array.from(new Set(lab.map((i) => y[i] ?? 0))).sort((a, b) => a - b) : []
  if (lab.length === 0) throw new OmaiError('value', `${who}: needs at least one labelled row`)
  const outputs = task === 'regression' ? 1 : classes.length === 2 ? 1 : classes.length
  const resolved = resolveKernel(h, fromView(m))
  const kmat = kernelMatrix(h, resolved, fromView(m))
  const l = graphLaplacian(m, h)
  // The system (J K + gammaA l I + gammaI l / n^2 L K) alpha = Y of Belkin, Niyogi and Sindhwani, with J selecting the labelled rows.
  const lk = dgemm(l, kmat, n, n, n)
  const a = new Float64Array(n * n)
  const nl = lab.length
  for (let i = 0; i < n; i++) {
    const isLab = !Number.isNaN(y[i] ?? Number.NaN)
    for (let j = 0; j < n; j++) {
      a[i * n + j] = (isLab ? (kmat[i * n + j] ?? 0) : 0) + ((h.gammaI * nl) / (n * n)) * (lk[i * n + j] ?? 0)
    }
    a[i * n + i] = (a[i * n + i] ?? 0) + h.gammaA * nl
  }
  const target = new Float64Array(n * outputs)
  for (const i of lab) {
    if (task === 'regression') target[i] = y[i] ?? 0
    else if (outputs === 1) target[i] = classes.indexOf(y[i] ?? 0) === 1 ? 1 : -1
    else for (let c = 0; c < outputs; c++) target[i * outputs + c] = classes.indexOf(y[i] ?? 0) === c ? 1 : -1
  }
  return {
    name: 'laplacian-rls',
    config: { gammaA: h.gammaA, gammaI: h.gammaI, nNeighbors: h.nNeighbors, rows: n, labelled: nl },
    schema: channelSchema(laplacianRlsChannels),
    init: () => ({ alpha: new Array<number>(n * outputs).fill(0), solved: false }),
    step: () => {
      const sol = Float64Array.from(
        toFlat(asTensor(solve(fromView({ n, d: n, data: a }), rowsTensor(target, [n, outputs])))),
      )
      return { alpha: Array.from(sol), solved: true }
    },
    // One linear solve: a closed form, so the run ends completed and says so.
    done: (s) => (s.solved ? 'completed' : undefined),
    reason: () => 'the linear system is solved (closed form)',
    observe: (s): ObservationOf<LaplacianRlsChannels> => {
      const f = dgemm(kmat, s.alpha, n, n, outputs)
      let err = 0
      for (const i of lab)
        for (let c = 0; c < outputs; c++) err += ((f[i * outputs + c] ?? 0) - (target[i * outputs + c] ?? 0)) ** 2
      const lf = dgemm(l, f, n, n, outputs)
      let pen = 0
      for (let i = 0; i < n * outputs; i++) pen += (f[i] ?? 0) * (lf[i] ?? 0)
      return { metrics: { labelledError: err / (nl * outputs), smoothness: pen } }
    },
  }
}

/** A query of the expansion: the kernel to every training row, its value, and the answer read from it. */
function laplacianRlsChain(
  task: 'classification' | 'regression',
  p: LaplacianRlsParams,
  h: LaplacianRlsHyper,
): Chain<PseudoLabelAnswers, LaplacianRlsPredictChannels> {
  const train = rowsTensor(p.x, [p.n, p.d])
  return (x, step) => {
    const kq = step('kernel', () => {
      const q = matrixView(x, 'laplacianRls', { nFeatures: p.d })
      return { k: kernelMatrix(h, p.kernel, fromView(q), train), n: q.n }
    })
    const values = step('values', () => {
      const { k, n } = kq()
      return { f: dgemm(k, p.alpha, n, p.n, p.outputs), n }
    })
    return {
      answers: {
        predicted: step('predicted', () => {
          const { f, n } = values()
          if (task === 'regression') return rowsTensor(f, [n])
          return rowsTensor(
            Array.from({ length: n }, (_, r) =>
              p.outputs === 1
                ? (p.classes[(f[r] ?? 0) > 0 ? 1 : 0] ?? 0)
                : (p.classes[argmaxRow(f, r * p.outputs, p.outputs)] ?? 0),
            ),
            [n],
          )
        }),
      },
      channels: {
        'query/kernel': step('query/kernel', () => rowsTensor(kq().k, [kq().n, p.n]) as Tensor<'float64'>),
        'query/score': step('query/score', () => rowsTensor(values().f, [values().n, p.outputs]) as Tensor<'float64'>),
      },
    }
  }
}

function laplacianRlsVerbs(
  task: 'classification' | 'regression',
  p: LaplacianRlsParams,
  chain: Read<PseudoLabelAnswers, LaplacianRlsPredictChannels>,
): LaplacianRlsVerbs {
  const decisionFunction = (x: TensorLike): Tensor => {
    const score = chain(x).channels['query/score']()
    return p.outputs === 1 ? (reshape(score, [score.shape[0] ?? 0]) as Tensor) : score
  }
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    predict,
    decisionFunction,
    score: task === 'classification' ? accuracyOf(predict) : r2Of(predict),
    ...(task === 'classification' ? { classes: p.classes } : {}),
    nFeaturesIn: p.d,
  }
}

const LAP_DEFAULTS: LaplacianRlsHyper = {
  unlabelled: UNLABELLED,
  kernel: 'rbf',
  gamma: 'scale',
  degree: 3,
  coef0: 1,
  gammaA: 1e-2,
  gammaI: 1,
  nNeighbors: 6,
  graphGamma: 1,
  normalised: false,
}

function laplacianRls(task: 'classification' | 'regression', hyper: Partial<LaplacianRlsHyper>): LaplacianRlsEstimator {
  const name = task === 'classification' ? 'laplacian-rls-classifier' : 'laplacian-rls-regressor'
  return observable<
    LaplacianRlsHyper,
    LaplacianRlsState,
    LaplacianRlsParams,
    LaplacianRlsVerbs,
    never,
    PseudoLabelAnswers,
    LaplacianRlsFitChannels,
    LaplacianRlsPredictChannels
  >(
    {
      channels: { fit: LAPLACIAN_RLS_FIT, predict: LAPLACIAN_RLS_PREDICT },
      chain: (p, c) => laplacianRlsChain(task, p, c),
      name,
      kind: task === 'classification' ? 'classifier' : 'regressor',
      defaults: { ...LAP_DEFAULTS, ...hyper },
      hyperSpace: (c) =>
        dict({
          ...kernelSpace(c),
          gammaA: real(1e-6, 10, { log: true, default: c.gammaA, label: 'ambient penalty' }),
          gammaI: real(0, 100, { default: c.gammaI, label: 'intrinsic (graph) penalty' }),
        }),
      algorithm: (data, c) => laplacianRlsAlgorithm(data, c, task),
      maxSteps: () => 2,
      params: (s, data, c) => {
        const m = matrixView(data.x, name)
        const y = partialTargets(data, name, task === 'classification' ? (c.unlabelled ?? UNLABELLED) : Number.NaN)
        const classes =
          task === 'classification'
            ? Array.from(new Set(labelledRows(y).map((i) => y[i] ?? 0))).sort((a, b) => a - b)
            : []
        return {
          classes,
          kernel: resolveKernel(c, fromView(m)),
          x: Array.from(m.data),
          n: m.n,
          d: m.d,
          alpha: s.alpha,
          outputs: task === 'regression' || classes.length === 2 ? 1 : classes.length,
        }
      },
      verbs: (p, _c, chain) => laplacianRlsVerbs(task, p, chain),
    },
    { ...LAP_DEFAULTS, ...hyper },
  )
}

/** The Laplacian RLS estimators with typed observables: nothing is recorded unless switched on. */
export type LaplacianRlsEstimator = ObservableEstimator<
  LaplacianRlsHyper,
  LaplacianRlsState,
  LaplacianRlsParams,
  LaplacianRlsVerbs,
  never,
  PseudoLabelAnswers,
  LaplacianRlsFitChannels,
  LaplacianRlsPredictChannels
>

/**
 * Laplacian-regularised least-squares classification (Belkin, Niyogi and Sindhwani 2006, LapRLS): the kernel expansion
 * `f(x) = sum_i alpha_i k(x_i, x)` minimising the squared error on the labelled rows (targets +-1, one-versus-rest for
 * more classes) plus `gammaA` times its RKHS norm plus `gammaI` times the graph smoothness `f^T L f` over all rows,
 * solved in closed form. With `gammaI = 0` it is kernel ridge on the labelled rows alone. Unlabelled rows are `-1`.
 *
 * @param hyper - A kernel (`kernel`, `gamma`, `degree`, `coef0`), `gammaA`, `gammaI`, the graph (`nNeighbors`, `graphGamma`, `normalised`).
 * @returns The estimator; `decisionFunction` gives the expansion's value.
 * @index estimator Manifold-regularised least-squares classification.
 * @example
 * ```ts
 * import { laplacianRlsClassifier } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.5], [1], [1.5], [6], [6.5], [7], [7.5]]
 * const f = laplacianRlsClassifier({ gamma: 0.5, nNeighbors: 2 }).fit({ x, y: [0, -1, -1, -1, 1, -1, -1, -1] })
 * toFlat(f.predict([[0.2], [7.2]])) // => [0, 1]
 * ```
 */
export function laplacianRlsClassifier(hyper: Partial<LaplacianRlsHyper> = {}): LaplacianRlsEstimator {
  checkOptions('laplacian-rls-classifier', hyper, {
    unlabelled: 'number',
    gammaA: 'number',
    gammaI: 'number',
    nNeighbors: 'number',
    graphGamma: 'number',
    normalised: 'boolean',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
  })
  return laplacianRls('classification', hyper)
}

/**
 * Laplacian-regularised least-squares regression: {@link laplacianRlsClassifier} with real targets, NaN marking the
 * unlabelled rows.
 *
 * @param hyper - As {@link laplacianRlsClassifier}.
 * @returns The estimator.
 * @index estimator Manifold-regularised least-squares regression.
 * @example
 * ```ts
 * import { laplacianRlsRegressor } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [4]]
 * const f = laplacianRlsRegressor({ gamma: 0.5, gammaA: 1e-6, gammaI: 0, nNeighbors: 2 }).fit({ x, y: [0, Number.NaN, 2, Number.NaN, 4] })
 * toFlat(f.predict([[2]]))[0].toFixed(1) // => '2.0'
 * ```
 */
export function laplacianRlsRegressor(hyper: Partial<LaplacianRlsHyper> = {}): LaplacianRlsEstimator {
  checkOptions('laplacian-rls-regressor', hyper, {
    unlabelled: 'number',
    gammaA: 'number',
    gammaI: 'number',
    nNeighbors: 'number',
    graphGamma: 'number',
    normalised: 'boolean',
    kernel: 'any',
    gamma: 'any',
    degree: 'number',
    coef0: 'number',
  })
  return laplacianRls('regression', hyper)
}

// ---------------------------------------------------------------------------------------------------------------------
// Transductive SVM

/** The hyperparameters of {@link s3vm}. */
export interface S3vmHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The base binary classifier: it must accept sample weights (the weight scales C per row) and give a decision function. */
  readonly estimator: Estimator
  /** The weight of the unlabelled rows' margin violations at the end, relative to the labelled rows' (Joachims' C*). */
  readonly unlabelledWeight: number
  /** The weight they start at, doubled whenever no pair of labels is left to switch. */
  readonly startWeight: number
  /** The fraction of the unlabelled rows labelled positive at the start (default: the labelled share). */
  readonly positiveFraction: number | null
  /** The most label switches and weight increases. */
  readonly maxIterations: number
}

/** The state of {@link s3vmAlgorithm}: labels as 0/1 codes of the two classes, the weight, the model fitted for them. */
export type S3vmState = {
  /** Codes (0 or 1) of every row: the given ones fixed, the unlabelled ones as currently assigned. */
  readonly codes: number[]
  readonly weight: number
  readonly model: Json
  readonly switches: number
  /** The margin slack `max(0, 1 - y f)` summed over the labelled rows. */
  readonly slackLabelled: number
  /** The same over the unlabelled rows under their current labels. */
  readonly slackUnlabelled: number
  readonly stop: 'running' | 'converged'
}

/** The fitted parameters of {@link s3vm}. */
export type S3vmParams = S3vmState & { readonly classes: number[]; readonly d: number }

/** What a fitted S3VM offers. */
export interface S3vmVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  /** The label of every training row: given, or the one the search ended with. */
  readonly transduction: readonly number[]
}

/** What {@link s3vmAlgorithm} writes. */
export interface S3vmChannels {
  readonly unlabelledWeight: RealSteps
  readonly switches: RealSteps
  readonly slackLabelled: RealSteps
  readonly slackUnlabelled: RealSteps
}

/**
 * The channels of {@link s3vmAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { s3vmChannels } from 'omai-engine/learn'
 * Object.keys(s3vmChannels) // => ['unlabelledWeight', 'switches', 'slackLabelled', 'slackUnlabelled']
 * ```
 */
export const s3vmChannels: ChannelTable<S3vmChannels> = {
  unlabelledWeight: stepChannels.real('the weight of the unlabelled rows’ margin violations'),
  switches: stepChannels.real('label switches so far', 'higher'),
  slackLabelled: stepChannels.real('margin slack of the labelled rows', 'lower'),
  slackUnlabelled: stepChannels.real('margin slack of the unlabelled rows under their current labels', 'lower'),
}

/**
 * The transductive SVM as an algorithm (Joachims 1999, TSVM): fit the base on the labelled rows, label the unlabelled
 * rows by the sign of its decision function (the top `positiveFraction` positive), then repeat: refit with the unlabelled
 * rows at weight `w`, switch the labels of the worst pair (a positive and a negative row whose margin slacks sum above
 * 2), and when no pair is left double `w` up to `unlabelledWeight`. One switch or doubling per step; logs
 * `unlabelledWeight`, `switches` and the slack sums.
 *
 * @param data - Features and targets with `-1` for the unlabelled rows; two classes among the labelled ones.
 * @param hyper - The base, the weights and the fraction.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { s3vmAlgorithm } from 'omai-engine/learn'
 * import { svc } from 'omai-engine/svm'
 * const alg = s3vmAlgorithm({ x: [[0], [1], [5], [6]], y: [0, -1, -1, 1] }, { estimator: svc({ kernel: 'linear' }), unlabelledWeight: 1, startWeight: 0.1, positiveFraction: null, maxIterations: 50 })
 * alg.name // => 's3vm'
 * ```
 */
export function s3vmAlgorithm(data: LearnData, hyper: S3vmHyper): Algorithm<S3vmState, keyof S3vmChannels> {
  const who = 's3vm'
  const { m, y, classes } = readPartial(data, who, true, hyper.unlabelled ?? UNLABELLED)
  if (classes.length !== 2) throw new OmaiError('value', `${who}: needs exactly two classes among the labelled rows`)
  const n = m.n
  const lab = labelledRows(y)
  const unl = unlabelledRows(y)
  const xAll = fromView(m)
  const given = Int8Array.from(y, (v) => (Number.isNaN(v) ? -1 : classes.indexOf(v)))
  const fraction = hyper.positiveFraction ?? lab.filter((i) => given[i] === 1).length / lab.length
  const fitFor = (codes: readonly number[], weight: number, key: Key, parent?: RunOptions['parent']): Json => {
    const labels = Float64Array.from(codes, (c) => classes[c] ?? 0)
    const w = Float64Array.from({ length: n }, (_, i) => (given[i] === -1 ? weight : 1))
    const rows = weight > 0 ? Array.from({ length: n }, (_, i) => i) : lab
    const sub = takeData({ ...data, weights: rowsTensor(w, [n]) }, rows)
    return hyper.estimator.fit(
      {
        ...sub,
        y: rowsTensor(
          rows.map((r) => labels[r] ?? 0),
          [rows.length],
        ),
      },
      innerFitOptions({}, key, parent),
    ).params
  }
  const slacks = (model: Json, codes: readonly number[]): Float64Array => {
    const f = confidence(hyper.estimator.revive(model), xAll)
    return Float64Array.from(f, (v, i) => Math.max(0, 1 - (codes[i] === 1 ? v : -v)))
  }
  const sums = (xi: Float64Array): { readonly lab: number; readonly unl: number } => ({
    lab: lab.reduce((a, i) => a + (xi[i] ?? 0), 0),
    unl: unl.reduce((a, i) => a + (xi[i] ?? 0), 0),
  })
  return {
    name: 's3vm',
    config: {
      base: hyper.estimator.name,
      unlabelledWeight: hyper.unlabelledWeight,
      startWeight: hyper.startWeight,
      rows: n,
    },
    schema: channelSchema(s3vmChannels),
    init: (key, _watching, run) => {
      const supervised = fitFor(
        Array.from(given, (c) => Math.max(0, c)),
        0,
        foldIn(key, 0),
        run,
      )
      const f = confidence(hyper.estimator.revive(supervised), tensorOfRows(m, unl))
      const positives = Math.round(fraction * unl.length)
      const order = unl.map((_, r) => r).sort((a, b) => (f[b] ?? 0) - (f[a] ?? 0) || a - b)
      const codes = Array.from(given, (c) => Math.max(0, c))
      order.forEach((r, rank) => {
        codes[unl[r] ?? 0] = rank < positives ? 1 : 0
      })
      const weight = Math.min(hyper.startWeight, hyper.unlabelledWeight)
      const model = fitFor(codes, weight, foldIn(key, 1), run)
      const s = sums(slacks(model, codes))
      return { codes, weight, model, switches: 0, slackLabelled: s.lab, slackUnlabelled: s.unl, stop: 'running' }
    },
    step: (s, ctx) => {
      const xi = slacks(s.model, s.codes)
      let best: { i: number; j: number; total: number } | undefined
      for (const i of unl)
        if (s.codes[i] === 1 && (xi[i] ?? 0) > 0)
          for (const j of unl)
            if (s.codes[j] === 0 && (xi[j] ?? 0) > 0) {
              const total = (xi[i] ?? 0) + (xi[j] ?? 0)
              if (total > 2 && (best === undefined || total > best.total)) best = { i, j, total }
            }
      let codes = s.codes
      let weight = s.weight
      let switches = s.switches
      if (best !== undefined) {
        codes = [...s.codes]
        codes[best.i] = 0
        codes[best.j] = 1
        switches++
      } else if (weight < hyper.unlabelledWeight) weight = Math.min(2 * weight, hyper.unlabelledWeight)
      else return { ...s, stop: 'converged' }
      const model = fitFor(
        codes,
        weight,
        foldIn(ctx.key, switches + 1000 * Math.round(Math.log2(weight / hyper.startWeight + 1))),
        ctx.run,
      )
      const sm = sums(slacks(model, codes))
      return { codes, weight, model, switches, slackLabelled: sm.lab, slackUnlabelled: sm.unl, stop: 'running' }
    },
    done: (s, t) =>
      brokenFit(hyper.estimator, s.model, data.x)
        ? 'diverged'
        : s.stop === 'converged'
          ? 'converged'
          : t >= hyper.maxIterations
            ? 'completed'
            : undefined,
    reason: (_s, _t, status) =>
      status === 'diverged'
        ? BROKEN_BASE
        : status === 'converged'
          ? 'the unlabelled weight reached its end and no pair of labels was switched'
          : status === 'completed'
            ? `maximum number of iterations (${hyper.maxIterations}) reached`
            : undefined,
    observe: (s): ObservationOf<S3vmChannels> => ({
      metrics: {
        unlabelledWeight: s.weight,
        switches: s.switches,
        slackLabelled: s.slackLabelled,
        slackUnlabelled: s.slackUnlabelled,
      },
    }),
  }
}

/** `s3vm` with typed observables: nothing is recorded unless switched on. */
export type S3vmEstimator = ObservableEstimator<
  S3vmHyper,
  S3vmState,
  S3vmParams,
  S3vmVerbs,
  never,
  PseudoLabelAnswers,
  S3vmFitChannels,
  S3vmPredictChannels
>

/**
 * The transductive SVM over any weighted binary classifier (Joachims 1999; Bennett and Demiriz 1998 for the idea): the
 * margin pushed through the low-density gap by labelling the unlabelled rows and improving the labelling pair by pair.
 * The fitted value is the final base model; `transduction` holds the labels the search ended with.
 *
 * @param base - A binary classifier with sample weights and a decision function, e.g. `svc` of `omai-engine/svm`.
 * @param hyper - `unlabelledWeight`, `startWeight`, `positiveFraction`, `maxIterations`.
 * @returns The estimator.
 * @index estimator Transductive support vector machine.
 * @example
 * ```ts
 * import { s3vm } from 'omai-engine/learn'
 * import { svc } from 'omai-engine/svm'
 * const f = s3vm({ estimator: svc({ kernel: 'linear', C: 10 }) }).fit({ x: [[0], [0.5], [1], [5], [5.5], [6]], y: [0, -1, -1, -1, -1, 1] })
 * f.transduction // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function s3vm<E extends Estimator>({
  estimator: base,
  ...hyper
}: Partial<Omit<S3vmHyper, 'estimator'>> & { readonly estimator: E }): Holding<S3vmEstimator, E, 'estimator'> {
  checkOptions(
    's3vm',
    { ...hyper, estimator: base },
    {
      unlabelled: 'number',
      maxIterations: 'number',
      unlabelledWeight: 'number',
      startWeight: 'number',
      positiveFraction: 'number',
      estimator: 'any',
    },
  )
  const h: S3vmHyper = {
    estimator: base,
    unlabelledWeight: 1,
    startWeight: 0.01,
    positiveFraction: null,
    maxIterations: 200,
    unlabelled: UNLABELLED,
    ...hyper,
  }
  return holding(
    observable<
      S3vmHyper,
      S3vmState,
      S3vmParams,
      S3vmVerbs,
      never,
      PseudoLabelAnswers,
      S3vmFitChannels,
      S3vmPredictChannels
    >(
      {
        channels: { fit: S3VM_FIT, predict: S3VM_PREDICT },
        chain: (p, c) => s3vmChain(c.estimator.revive(p.model)),
        name: 's3vm',
        kind: 'classifier',
        defaults: h,
        hyperSpace: (c) =>
          dict({
            unlabelledWeight: real(1e-3, 10, { log: true, default: c.unlabelledWeight, label: 'unlabelled weight' }),
          }),
        algorithm: (data, c) => s3vmAlgorithm(data, c),
        maxSteps: (c) => c.maxIterations + 1,
        params: (s, data, c) => ({
          ...s,
          classes: readPartial(data, 's3vm', true, c.unlabelled ?? UNLABELLED).classes,
          d: matrixView(data.x, 's3vm').d,
        }),
        verbs: (p, c, chain) => {
          const f = c.estimator.revive(p.model)
          const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
          return {
            predict,
            decisionFunction: requireVerb(f, 'decisionFunction', 's3vm'),
            ...(f.predictProba === undefined ? {} : { predictProba: (x) => chain(x).answers.proba?.() as Tensor }),
            score: accuracyOf(predict),
            classes: f.classes ?? p.classes,
            nFeaturesIn: p.d,
            transduction: p.codes.map((code) => p.classes[code] ?? 0),
          }
        },
      },
      h,
    ),
    'estimator',
    base,
  )
}

/** A query of the transductive SVM: the final model’s answers and its decision function. */
function s3vmChain(f: Fitted): PseudoChain<S3vmPredictChannels> {
  const predict = requireVerb(f, 'predict', 's3vm')
  const decisionFunction = requireVerb(f, 'decisionFunction', 's3vm')
  return (x, step) => ({
    answers: {
      predicted: step('predicted', () => predict(x)),
      ...(f.predictProba === undefined ? {} : { proba: step('proba', () => f.predictProba?.(x) as Tensor) }),
    },
    channels: {
      'query/score': step('query/score', () => ({ values: decisionFunction(x) as Tensor<'float64'> })),
    },
  })
}

// ---------------------------------------------------------------------------------------------------------------------
// Entropy minimisation

/** The hyperparameters of {@link entropyMinimisation}. */
export interface EntropyMinimisationHyper {
  /**
   * The target value that marks an unlabelled row (default -1, scikit-learn's convention); NaN always marks one. Give
   * NaN when -1 is a class.
   */
  readonly unlabelled?: number
  /** The weight of the entropy of the unlabelled rows; 0 is logistic regression on the labelled rows. */
  readonly lambda: number
  /** The L2 penalty on the weights. */
  readonly l2: number
  /** The budget of solver iterations. */
  readonly maxIterations: number
  /** How the objective is minimised: a configuration of `smoothSolvers` (default L-BFGS). */
  readonly solver: SpaceValue
}

/** The fitted parameters of {@link entropyMinimisation}: a softmax-linear model and the two parts of its objective. */
export type EntropyMinimisationParams = {
  readonly classes: number[]
  /** The weights `[d + 1][k]` row-major, the last row the bias. */
  readonly weights: number[]
  readonly d: number
  /** The mean cross-entropy of the labelled rows. */
  readonly crossEntropy: number
  /** The mean entropy of the predictions on the unlabelled rows, in nats. */
  readonly entropy: number
}

/** What a fitted entropy-minimisation classifier offers. */
export interface EntropyMinimisationVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
}

/** The estimator {@link entropyMinimisation}. */
export type EntropyMinimisationEstimator = ObservableEstimator<
  EntropyMinimisationHyper,
  SolverReached,
  EntropyMinimisationParams,
  EntropyMinimisationVerbs,
  never,
  ClassifierAnswers,
  EntropyMinimisationFitChannels,
  ProportionPredictChannels
>

/** The design, the one-hot labels of the labelled rows and each row's share of the two means. */
function entropyProblem(data: LearnData, who: string, marker: number = UNLABELLED) {
  const { y, classes } = readPartial(data, who, true, marker)
  if (classes.length < 2) throw new OmaiError('value', `${who}: needs labelled rows of two classes or more`)
  const { aug, n, d } = augmented(data.x, who)
  const k = classes.length
  const labelled = labelledRows(y).length
  // Which class each row is labelled with, one-hot; a row without a label has none.
  const own = equal(reshape(asTensor(y, 'float64'), [n, 1]), asTensor(classes, 'float64'))
  const oneHotShare = where(own, 1 / labelled, 0) as Tensor
  const unlabelledShare = where(sum(where(own, 1, 0), 1, true), 0, 1 / (n - labelled)) as Tensor
  /** The cross-entropy of the labelled rows and the entropy of the unlabelled ones at weights `[d + 1, k]`. */
  const parts = (w: Value): { readonly crossEntropy: Value; readonly entropy: Value } => {
    const logp = logSoftmax(matmul(aug, w), 1)
    return {
      crossEntropy: neg(sum(mul(oneHotShare, logp))),
      entropy: neg(sum(mul(unlabelledShare, mul(exp(logp), logp)))),
    }
  }
  return { classes, d, k, parts }
}

/**
 * Entropy minimisation (Grandvalet and Bengio 2005): a softmax-linear model fitted to the labelled rows (label -1: none)
 * while being made sure of the unlabelled ones, `cross-entropy + lambda * entropy + l2 |w|^2 / 2`, by L-BFGS from zero.
 * The entropy term pushes the boundary into the gaps between clumps of rows; the objective is not convex, so
 * {@link entropyMinimisationPath} raises lambda gradually from the supervised fit.
 *
 * With the channels on, `solver/crossEntropy` and `solver/entropy` show the two terms trade against each other.
 *
 * @param hyper - `lambda`, `l2` and `maxIterations`.
 * @returns The estimator.
 * @index estimator Semi-supervised logistic regression by entropy minimisation.
 * @example
 * ```ts
 * import { entropyMinimisation } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[-3], [-2.5], [-2], [2], [2.5], [3], [-1.9], [1.9]]
 * const fitted = entropyMinimisation().fit({ x, y: [0, -1, -1, -1, -1, 1, -1, -1] })
 * toFlat(fitted.predict([[-1], [1]])) // => [0, 1]
 * ```
 */
export function entropyMinimisation(hyper: Partial<EntropyMinimisationHyper> = {}): EntropyMinimisationEstimator {
  checkOptions('entropy-minimisation', hyper, {
    unlabelled: 'number',
    lambda: 'number',
    l2: 'number',
    maxIterations: 'number',
    solver: 'any',
  })
  const h: EntropyMinimisationHyper = {
    lambda: 1,
    l2: 0.01,
    maxIterations: 300,
    unlabelled: UNLABELLED,
    solver: DEFAULT_SMOOTH_SOLVER,
    ...hyper,
  }
  const who = 'entropyMinimisation'
  return observable<
    EntropyMinimisationHyper,
    SolverReached,
    EntropyMinimisationParams,
    EntropyMinimisationVerbs,
    never,
    ClassifierAnswers,
    EntropyMinimisationFitChannels,
    ProportionPredictChannels
  >(
    {
      channels: { fit: ENTROPY_MINIMISATION_FIT, predict: PROPORTION_PREDICT },
      chain: (p) => softmaxLinearChain(p, who),
      name: 'entropy-minimisation',
      kind: 'classifier',
      defaults: h,
      hyperSpace: (c) =>
        dict({
          lambda: real(0, Math.max(10, c.lambda), { default: c.lambda, label: 'weight of the entropy' }),
          l2: real(1e-6, 10, { log: true, default: c.l2, label: 'L2 penalty' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, c, key) => entropyAlgorithm(entropyProblem(data, who, c.unlabelled ?? UNLABELLED), c, key),
      maxSteps: (c) => c.maxIterations,
      params: (s, data, c) => {
        const p = entropyProblem(data, who, c.unlabelled ?? UNLABELLED)
        const at = p.parts(reshape(asTensor(s.x), [p.d + 1, p.k]))
        return {
          classes: p.classes,
          weights: toFlat(asTensor(s.x)),
          d: p.d,
          crossEntropy: item(at.crossEntropy),
          entropy: item(at.entropy),
        }
      },
      verbs: (p, _c, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        return {
          predict,
          predictProba: (x) => chain(x).answers.proba(),
          score: accuracyOf(predict),
          classes: p.classes,
          nFeaturesIn: p.d,
        }
      },
    },
    h,
  )
}

/** The solver of the slot on the objective from `start` (zero when not given), recording its two terms at every step. */
function entropyAlgorithm(
  problem: ReturnType<typeof entropyProblem>,
  h: EntropyMinimisationHyper,
  key: Key,
  start?: TensorLike,
): Algorithm<SolverReached> {
  const { d, k, parts } = problem
  const shape = [d + 1, k]
  const objective = (theta: TensorLike): Value => {
    const w = reshape(theta, shape)
    const at = parts(w)
    return add(add(at.crossEntropy, mul(at.entropy, h.lambda)), mul(sum(mul(w, w)), h.l2 / 2))
  }
  const base = smoothFit({ objective, x0: start ?? zeros([(d + 1) * k]) }, h.solver, key)
  return {
    ...base,
    name: 'entropy-minimisation',
    schema: channels({
      ...base.schema,
      metrics: {
        ...base.schema?.metrics,
        crossEntropy: { description: 'the mean cross-entropy of the labelled rows', direction: 'lower' },
        entropy: { description: 'the mean entropy of the predictions on the unlabelled rows', direction: 'lower' },
      },
      tensors: {
        ...base.schema?.tensors,
        weights: { role: 'param', description: 'the weights, the bias last', shape: ['features', 'classes'] },
      },
    }),
    observe: (s, t) => {
      const seen = base.observe?.(s, t) ?? {}
      const at = parts(reshape(asTensor(s.x), shape))
      return {
        ...seen,
        metrics: { ...seen.metrics, crossEntropy: item(at.crossEntropy), entropy: item(at.entropy) },
        tensors: { ...seen.tensors, weights: { role: 'param', value: s.x, shape } },
      }
    },
  }
}

/** One fit on the path of {@link entropyMinimisationPath}. */
export interface EntropyMinimisationStage extends EntropyMinimisationParams {
  readonly lambda: number
  /** `crossEntropy + lambda * entropy + l2 |w|^2 / 2`. */
  readonly objective: number
  readonly steps: number
  /** Whether the solver stopped at its tolerance rather than at the iteration budget. */
  readonly converged: boolean
}

/**
 * Entropy minimisation by continuation: fit at each lambda in turn, each fit starting from the one before, so that the
 * solution is carried from the supervised fit into the unsure region instead of being picked by one start.
 *
 * @param data - The rows, -1 marking the unlabelled targets.
 * @param options - The lambdas in the order to visit them (default 0, then 0.01 doubling to about 5), `l2` and `maxIterations`.
 * @returns One stage per lambda.
 * @index function Entropy minimisation along a path of rising entropy weights.
 * @example
 * ```ts
 * import { entropyMinimisationPath } from 'omai-engine/learn'
 * const x = [[-3], [-2.5], [-2], [2], [2.5], [3], [-1.9], [1.9]]
 * const path = entropyMinimisationPath({ x, y: [0, -1, -1, -1, -1, 1, -1, -1] }, { lambdas: [0, 1] })
 * path.map((s) => s.lambda) // => [0, 1]
 * ```
 */
export function entropyMinimisationPath(
  data: LearnData,
  options: {
    readonly lambdas?: readonly number[]
    readonly l2?: number
    readonly maxIterations?: number
    readonly solver?: SpaceValue
  } = {},
): EntropyMinimisationStage[] {
  checkOptions('entropy-minimisation-path', options, {
    lambdas: 'any',
    l2: 'number',
    maxIterations: 'number',
    solver: 'any',
  })
  const l2 = options.l2 ?? 0.01
  const maxIterations = options.maxIterations ?? 300
  const solver = options.solver ?? DEFAULT_SMOOTH_SOLVER
  const lambdas = options.lambdas ?? [0, ...toFlat(mul(0.01, pow(2, arange(0, 10, 1))) as Tensor)]
  const problem = entropyProblem(data, 'entropyMinimisationPath')
  let start: Tensor | undefined
  return lambdas.map((lambda) => {
    const algorithm = entropyAlgorithm(problem, { lambda, l2, maxIterations, solver }, seedKey(0), start)
    const run = runAlgorithm(algorithm, { maxSteps: maxIterations })
    start = asTensor(run.state.x) as Tensor
    const w = reshape(start, [problem.d + 1, problem.k])
    const at = problem.parts(w)
    const crossEntropy = item(at.crossEntropy)
    const entropy = item(at.entropy)
    return {
      lambda,
      classes: problem.classes,
      weights: toFlat(start),
      d: problem.d,
      crossEntropy,
      entropy,
      objective: crossEntropy + lambda * entropy + (l2 / 2) * item(sum(mul(w, w))),
      steps: run.steps,
      converged: run.status === 'converged',
    }
  })
}
