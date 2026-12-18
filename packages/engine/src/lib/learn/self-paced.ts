/**
 * Self-paced learning (Kumar, Packer and Koller, 2010): a model learns its easy rows first. Each round weights the rows
 * by how large their loss is under the current model against a threshold lambda, refits the base estimator on them, and
 * raises lambda, so harder rows join round by round. The weights are all or nothing, or fall off linearly or
 * logarithmically with the loss (Jiang et al. 2014; Meng, Zhao and Jiang 2015).
 */

import { type Json, OmaiError } from '../base/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import { quantile } from '../stats/index.ts'
import {
  add,
  all,
  argmax,
  argmin,
  asTensor,
  div,
  equal,
  greater,
  item,
  less,
  log,
  max,
  maximum,
  mean,
  mul,
  neg,
  nonzero,
  ones,
  reshape,
  scatter,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  takeAlongAxis,
  tensor,
  toFlat,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  onceChannel,
  onlyWhen,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { accuracyOf, r2Of } from './_classify.ts'
import { BROKEN_BASE, brokenFit } from './_staged.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from './bases/observable.ts'
import { type Estimator, type Fitted, type Holding, holding, type LearnData, requireVerb } from './estimator.ts'
import { fromView, matrixView, targetVector } from './validation.ts'

/** How a row's weight falls with its loss below the threshold. */
export type SelfPacedWeighting = 'hard' | 'linear' | 'log'

/**
 * The weight of each row at threshold `lambda`: `hard` 1 below it; `linear` `1 - loss / lambda`; `log`
 * `log(loss + 1 - lambda) / log(1 - lambda)`, for a threshold below 1; 0 at and above the threshold.
 *
 * @param losses - The loss of each row (not negative).
 * @param lambda - The threshold.
 * @param weighting - The form of the weights.
 * @returns A weight in `[0, 1]` per row.
 * @throws OmaiError `value` for `log` weights with a threshold of 1 or more.
 * @index function Row weights of self-paced learning from losses and a threshold.
 * @example
 * ```ts
 * import { selfPacedWeights } from 'omai-engine/learn'
 * selfPacedWeights([0.1, 0.4, 2], 0.5, 'hard') // => [1, 1, 0]
 * selfPacedWeights([0, 0.25, 2], 0.5, 'linear') // => [1, 0.5, 0]
 * ```
 */
export function selfPacedWeights(losses: TensorLike, lambda: number, weighting: SelfPacedWeighting = 'hard'): number[] {
  if (weighting === 'log' && !(lambda < 1))
    throw new OmaiError('value', `selfPacedWeights: log weights need a threshold below 1, got ${lambda}`)
  const loss = asTensor(losses, 'float64')
  const below = less(loss, lambda)
  if (weighting === 'hard') return toFlat(where(below, 1, 0))
  if (weighting === 'linear') return toFlat(where(below, sub(1, div(loss, lambda)), 0))
  return toFlat(where(below, div(log(add(loss, 1 - lambda)), Math.log(1 - lambda)), 0))
}

/** The hyperparameters of {@link selfPacedLearning}. */
export interface SelfPacedHyper {
  readonly base: Estimator
  /** The first threshold (`null`: the `startFraction` quantile of the losses under a fit on all rows). */
  readonly lambda0: number | null
  readonly startFraction: number
  /** The factor the threshold is multiplied by after each round. */
  readonly growth: number
  readonly rounds: number
  readonly weighting: SelfPacedWeighting
  /**
   * The loss of each row under a fitted model (`null`: minus the log probability of the row's class for a classifier,
   * the squared error for a regressor).
   */
  readonly loss: ((fitted: Fitted, data: LearnData) => TensorLike) | null
}

/** The state of {@link selfPacedAlgorithm}. */
export type SelfPacedState = {
  readonly round: number
  /** The threshold the weights of this round were set with. */
  readonly lambda: number
  /** The weight of each row `[n]`. */
  readonly weights: Tensor
  /** The loss of each row under `model` `[n]`. */
  readonly losses: Tensor
  readonly model: Json
}

/** What {@link selfPacedAlgorithm} writes. */
export interface SelfPacedChannels {
  readonly lambda: RealSteps
  readonly selected: CountSteps
  readonly meanLoss: RealSteps
  readonly weights: TensorSteps<'float64'>
  readonly losses: TensorSteps<'float64'>
}

/**
 * The channels of {@link selfPacedAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { selfPacedChannels } from 'omai-engine/learn'
 * Object.keys(selfPacedChannels) // => ['lambda', 'selected', 'meanLoss', 'weights', 'losses']
 * ```
 */
export const selfPacedChannels: ChannelTable<SelfPacedChannels> = {
  lambda: stepChannels.real('the threshold the weights of this round were set with'),
  selected: stepChannels.integer('rows with a weight above zero'),
  meanLoss: stepChannels.real('the mean loss of all rows under the model of this round', 'lower'),
  weights: stepChannels.float64('the weight of each row in this round', 'rows'),
  losses: stepChannels.float64('the loss of each row under the model of this round', 'rows'),
}

/** The targets of the rows `[n]`. */
function targets(data: LearnData, n: number): Tensor {
  return asTensor(targetVector(data.y ?? [], 'selfPacedLearning', n), 'float64') as Tensor
}

/** The default loss of a fitted model on each row. */
function defaultLoss(fitted: Fitted, data: LearnData): Value {
  const { n } = matrixView(data.x, 'selfPacedLearning')
  const y = targets(data, n)
  if (fitted.classes === undefined) return square(sub(y, requireVerb(fitted, 'predict', 'selfPacedLearning')(data.x)))
  const proba = requireVerb(fitted, 'predictProba', 'selfPacedLearning')(data.x)
  // The column of each row's class (the first for a class the model does not know).
  const at = argmax(equal(reshape(y, [n, 1]), asTensor(fitted.classes, 'float64')), 1)
  const own = takeAlongAxis(proba, reshape(at, [n, 1]), 1)
  return neg(log(maximum(reshape(own, [n]), 1e-12)))
}

/** The rows of the data with a weight above zero, carrying their weights unless every one of them is 1. */
function weighted(data: LearnData, weights: Tensor): LearnData {
  const m = matrixView(data.x, 'selfPacedLearning')
  const rows = nonzero(greater(weights, 0))[0] as Tensor
  const given = data.weights === undefined ? 1 : take(data.weights as TensorLike, rows, 0)
  const w = mul(take(weights, rows, 0), given) as Tensor
  return {
    x: take(fromView(m), rows, 0) as Tensor,
    y: take(targets(data, m.n), rows, 0) as Tensor,
    ...(item(all(equal(w, 1))) ? {} : { weights: w }),
  }
}

/**
 * Self-paced learning as a traced {@link Algorithm}: each step sets the weights at the current threshold, refits the base
 * on them, and raises the threshold. A classifier keeps at least the easiest row of every class, so that no class drops
 * out of a fit.
 *
 * @param data - Features and targets.
 * @param hyper - The base estimator and the schedule.
 * @returns The algorithm; `rounds` steps after a fit on all rows.
 * @throws OmaiError `value` for a schedule that is not positive, or one that takes `log` weights to a threshold of 1.
 * @index algorithm Self-paced learning, easy rows first, one refit per step.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, selfPacedAlgorithm } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [0.4], [5], [5.2], [5.4], [5.1]]
 * const hyper = { base: gaussianNaiveBayes(), lambda0: 1, startFraction: 0.5, growth: 2, rounds: 2, weighting: 'hard', loss: null } as const
 * const end = runAlgorithm(selfPacedAlgorithm({ x, y: [0, 0, 0, 1, 1, 1, 0] }, hyper), { maxSteps: 2 })
 * toFlat(end.state.weights) // => [1, 1, 1, 1, 1, 1, 0]
 * ```
 */
export function selfPacedAlgorithm(
  data: LearnData,
  hyper: SelfPacedHyper,
): Algorithm<SelfPacedState, keyof SelfPacedChannels> {
  const { base, growth, rounds, weighting, startFraction } = hyper
  if (!(growth > 0)) throw new OmaiError('value', `selfPacedLearning: growth must be positive, got ${growth}`)
  if (hyper.lambda0 !== null && !(hyper.lambda0 > 0))
    throw new OmaiError('value', `selfPacedLearning: lambda0 must be positive, got ${hyper.lambda0}`)
  if (!(startFraction > 0 && startFraction <= 1))
    throw new OmaiError('value', `selfPacedLearning: startFraction must be in (0, 1], got ${startFraction}`)
  const { n } = matrixView(data.x, 'selfPacedLearning')
  const y = targets(data, n)
  const lossOf = hyper.loss ?? defaultLoss
  const fitOn = (rows: LearnData, key: Key): { readonly model: Json; readonly losses: Tensor } => {
    const model = base.fit(rows, { key, explain: false }).params
    return { model, losses: asTensor(lossOf(base.revive(model), data), 'float64') as Tensor }
  }
  /** The weights at a threshold, with the easiest row of a class that would otherwise be left out. */
  const weightsAt = (losses: Tensor, lambda: number): Tensor => {
    let weights = tensor(selfPacedWeights(losses, lambda, weighting)) as Tensor
    if (base.kind !== 'classifier') return weights
    for (const c of toFlat(unique(y).values)) {
      const rows = nonzero(equal(y, c))[0] as Tensor
      if (item(max(take(weights, rows, 0))) > 0) continue
      const easiest = item(take(rows, argmin(take(losses, rows, 0)), 0))
      weights = scatter(weights, [[easiest]], [1]) as Tensor
    }
    return weights
  }
  return {
    name: 'self-paced',
    config: { base: base.name, growth, rounds, weighting, startFraction },
    schema: channels({
      metrics: {
        lambda: { description: selfPacedChannels.lambda.description },
        selected: { description: selfPacedChannels.selected.description, quantity: 'progress' },
        meanLoss: { description: selfPacedChannels.meanLoss.description, direction: 'lower', quantity: 'objective' },
      },
      tensors: {
        weights: { role: 'state', description: selfPacedChannels.weights.description, shape: ['n'] },
        losses: { role: 'state', description: selfPacedChannels.losses.description, shape: ['n'] },
      },
    }),
    init: (key) => {
      const first = fitOn(data, foldIn(key, 0))
      const lambda = hyper.lambda0 ?? quantile(first.losses, startFraction)
      const last = lambda * growth ** (rounds - 1)
      if (weighting === 'log' && !(last < 1))
        throw new OmaiError('value', `selfPacedLearning: log weights need every threshold below 1, the last is ${last}`)
      return { round: 0, lambda, weights: ones([n]) as Tensor, ...first }
    },
    step: (s, ctx) => {
      const round = s.round + 1
      const lambda = round === 1 ? s.lambda : s.lambda * growth
      const weights = weightsAt(s.losses, lambda)
      // Nothing under the threshold: keep the model and let the threshold rise.
      if (item(max(weights)) === 0) return { ...s, round, lambda, weights }
      return { round, lambda, weights, ...fitOn(weighted(data, weights), foldIn(ctx.key, round)) }
    },
    done: (s) => (brokenFit(base, s.model, data.x) ? 'diverged' : s.round >= rounds ? 'completed' : undefined),
    reason: (s, _t, status) =>
      status === 'diverged' ? BROKEN_BASE : status === 'completed' ? `${s.round} rounds` : undefined,
    observe: (s): ObservationOf<SelfPacedChannels> => ({
      metrics: {
        lambda: s.lambda,
        selected: item(sum(where(greater(s.weights, 0), 1, 0))),
        meanLoss: item(mean(s.losses)),
      },
      tensors: {
        weights: { role: 'state', value: s.weights, shape: [n] },
        losses: { role: 'state', value: s.losses, shape: [n] },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SelfPacedState,
  }
}

/** The fitted parameters of {@link selfPacedLearning}: the last round, as plain JSON, and what its queries need. */
export type SelfPacedParams = Omit<SelfPacedState, 'weights' | 'losses'> & {
  readonly weights: number[]
  readonly losses: number[]
  readonly classes: number[] | null
  readonly d: number
}

/** What a fitted self-paced model offers: the base's verbs, and the weight of each training row in the last round. */
export interface SelfPacedVerbs {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly classes?: readonly number[]
  readonly nFeaturesIn: number
  readonly score: (data: LearnData) => number
  readonly sampleWeights: readonly number[]
}

/** What `selfPacedLearning` records round by round. */
export interface SelfPacedFitChannels {
  readonly 'solver/lambda': RealSteps
  readonly 'solver/selected': CountSteps
  readonly 'solver/meanLoss': RealSteps
  readonly 'solver/weights': TensorSteps
  readonly 'solver/losses': TensorSteps
}

/** What a query of `selfPacedLearning` records. */
export interface SelfPacedPredictChannels {
  readonly 'query/proba': Tensor<'float64'>
}

const SELF_PACED_FIT: ChannelTable<SelfPacedFitChannels> = {
  'solver/lambda': selfPacedChannels.lambda,
  'solver/selected': selfPacedChannels.selected,
  'solver/meanLoss': selfPacedChannels.meanLoss,
  'solver/weights': selfPacedChannels.weights,
  'solver/losses': selfPacedChannels.losses,
}

const SELF_PACED_PREDICT: ChannelTable<SelfPacedPredictChannels> = {
  'query/proba': onlyWhen(
    'a classifier base',
    onceChannel("the class probabilities of the last round's model", valueTypes.float64(['queries', 'classes'])),
  ),
}

const DEFAULTS = {
  lambda0: null,
  startFraction: 0.5,
  growth: 1.3,
  rounds: 8,
  weighting: 'hard',
  loss: null,
} as const satisfies Omit<SelfPacedHyper, 'base'>

/** `selfPacedLearning` with typed observables: nothing is recorded unless switched on. */
export type SelfPacedEstimator = ObservableEstimator<
  SelfPacedHyper,
  SelfPacedState,
  SelfPacedParams,
  SelfPacedVerbs,
  never,
  ClassifierAnswers,
  SelfPacedFitChannels,
  SelfPacedPredictChannels
>

/**
 * Self-paced learning around a classifier or a regressor: easy rows first, harder ones as the threshold rises. The fitted
 * value predicts with the model of the last round and keeps the weight it gave each training row, so rows it never
 * accepted (often mislabelled ones) show as zeros.
 *
 * @param base - The base estimator; a classifier must offer `predictProba` unless `loss` is given, and soft weightings
 * need one that takes sample weights.
 * @param hyper - `lambda0` or `startFraction`, `growth`, `rounds`, `weighting` and `loss`.
 * @returns The estimator.
 * @index estimator Self-paced learning: refit on easy rows first, then harder ones.
 * @example
 * ```ts
 * import { gaussianNaiveBayes, selfPacedLearning } from 'omai-engine/learn'
 * const x = [[0], [0.2], [0.4], [5], [5.2], [5.4], [5.1]]
 * const f = selfPacedLearning(gaussianNaiveBayes(), { lambda0: 1, rounds: 3 }).fit({ x, y: [0, 0, 0, 1, 1, 1, 0] })
 * f.sampleWeights // => [1, 1, 1, 1, 1, 1, 0]
 * ```
 */
export function selfPacedLearning<E extends Estimator>(
  base: E,
  hyper: Partial<Omit<SelfPacedHyper, 'base'>> = {},
): Holding<SelfPacedEstimator, E, 'base'> {
  const h: SelfPacedHyper = { base, ...DEFAULTS, ...hyper }
  return holding(
    observable<
      SelfPacedHyper,
      SelfPacedState,
      SelfPacedParams,
      SelfPacedVerbs,
      never,
      ClassifierAnswers,
      SelfPacedFitChannels,
      SelfPacedPredictChannels
    >(
      {
        name: 'self-paced',
        kind: base.kind === 'classifier' ? 'classifier' : 'regressor',
        defaults: h,
        hyperSpace: (c) =>
          dict({
            startFraction: real(0.05, 1, { default: c.startFraction, label: 'share of rows at the start' }),
            growth: real(1, 4, { default: c.growth, label: 'threshold growth' }),
            rounds: int(1, 50, { default: c.rounds }),
          }),
        algorithm: (data, c) => selfPacedAlgorithm(data, c),
        maxSteps: (c) => c.rounds,
        params: (s, data) => {
          const m = matrixView(data.x, 'selfPacedLearning')
          const classes = base.kind === 'classifier' ? toFlat(unique(targets(data, m.n)).values) : null
          return { ...s, weights: toFlat(s.weights), losses: toFlat(s.losses), classes, d: m.d }
        },
        channels: { fit: SELF_PACED_FIT, predict: SELF_PACED_PREDICT },
        chain: (p, c) => {
          const f = c.base.revive(p.model)
          const predict = requireVerb(f, 'predict', 'selfPacedLearning')
          return (x, step) => {
            const proba = f.predictProba === undefined ? undefined : step('proba', () => f.predictProba?.(x) as Tensor)
            return {
              answers: { predicted: step('predicted', () => predict(x)), ...(proba === undefined ? {} : { proba }) },
              channels:
                proba === undefined ? {} : { 'query/proba': step('query/proba', () => proba() as Tensor<'float64'>) },
            } as never
          }
        },
        verbs: (p, _c, chain) => {
          const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
          return {
            predict,
            ...(p.classes === null
              ? { score: r2Of(predict) }
              : {
                  predictProba: (x: TensorLike) => chain(x).answers.proba?.() as Tensor,
                  classes: p.classes,
                  score: accuracyOf(predict),
                }),
            nFeaturesIn: p.d,
            sampleWeights: p.weights,
          }
        },
      },
      h,
    ),
    'base',
    base,
  )
}
