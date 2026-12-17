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
import { fromStorage, type Tensor, type TensorLike, tensor, toFlat } from '../tensor/index.ts'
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
import { matrixView, targetVector } from './validation.ts'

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
export function selfPacedWeights(
  losses: readonly number[],
  lambda: number,
  weighting: SelfPacedWeighting = 'hard',
): number[] {
  if (weighting === 'log' && !(lambda < 1))
    throw new OmaiError('value', `selfPacedWeights: log weights need a threshold below 1, got ${lambda}`)
  return losses.map((loss) => {
    if (!(loss < lambda)) return 0
    if (weighting === 'hard') return 1
    if (weighting === 'linear') return 1 - loss / lambda
    return Math.log(loss + 1 - lambda) / Math.log(1 - lambda)
  })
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
  readonly loss: ((fitted: Fitted, data: LearnData) => readonly number[]) | null
}

/** The state of {@link selfPacedAlgorithm}. */
export type SelfPacedState = {
  readonly round: number
  /** The threshold the weights of this round were set with. */
  readonly lambda: number
  readonly weights: number[]
  /** The loss of each row under `model`. */
  readonly losses: number[]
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

/** The default loss of a fitted model on each row. */
function defaultLoss(fitted: Fitted, data: LearnData): number[] {
  const y = Array.from(targetVector(data.y ?? [], 'selfPacedLearning', matrixView(data.x, 'selfPacedLearning').n))
  if (fitted.classes === undefined) {
    const predicted = toFlat(requireVerb(fitted, 'predict', 'selfPacedLearning')(data.x))
    return y.map((v, i) => (v - (predicted[i] as number)) ** 2)
  }
  const proba = requireVerb(fitted, 'predictProba', 'selfPacedLearning')(data.x)
  const p = toFlat(proba)
  const k = proba.shape[1] ?? 1
  const at = new Map(fitted.classes.map((c, j) => [c, j]))
  return y.map((v, i) => -Math.log(Math.max(p[i * k + (at.get(v) ?? 0)] as number, 1e-12)))
}

/** The rows of the data with a weight above zero, carrying their weights unless every one of them is 1. */
function weighted(data: LearnData, weights: readonly number[]): LearnData {
  const m = matrixView(data.x, 'selfPacedLearning')
  const y = targetVector(data.y ?? [], 'selfPacedLearning', m.n)
  const given = data.weights === undefined ? undefined : toFlat(data.weights as TensorLike as Tensor)
  const rows = weights.flatMap((w, i) => (w > 0 ? [i] : []))
  const x = rows.flatMap((i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d)))
  const w = rows.map((i) => (weights[i] as number) * ((given?.[i] as number | undefined) ?? 1))
  return {
    x: fromStorage(Float64Array.from(x), [rows.length, m.d], 'float64'),
    y: tensor(rows.map((i) => y[i] as number)),
    ...(w.every((v) => v === 1) ? {} : { weights: tensor(w) }),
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
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [0.4], [5], [5.2], [5.4], [5.1]]
 * const hyper = { base: gaussianNaiveBayes(), lambda0: 1, startFraction: 0.5, growth: 2, rounds: 2, weighting: 'hard', loss: null } as const
 * const end = runAlgorithm(selfPacedAlgorithm({ x, y: [0, 0, 0, 1, 1, 1, 0] }, hyper), { maxSteps: 2 })
 * end.state.weights // => [1, 1, 1, 1, 1, 1, 0]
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
  const y = Array.from(targetVector(data.y ?? [], 'selfPacedLearning', n))
  const lossOf = hyper.loss ?? defaultLoss
  const fitOn = (rows: LearnData, key: Key): { readonly model: Json; readonly losses: number[] } => {
    const model = base.fit(rows, { key, explain: false }).params
    return { model, losses: [...lossOf(base.revive(model), data)] }
  }
  /** The weights at a threshold, with the easiest row of a class that would otherwise be left out. */
  const weightsAt = (losses: readonly number[], lambda: number): number[] => {
    const weights = selfPacedWeights(losses, lambda, weighting)
    if (base.kind !== 'classifier') return weights
    for (const c of new Set(y)) {
      const rows = y.flatMap((v, i) => (v === c ? [i] : []))
      if (rows.some((i) => (weights[i] as number) > 0)) continue
      const easiest = rows.reduce((a, i) => ((losses[i] as number) < (losses[a] as number) ? i : a), rows[0] as number)
      weights[easiest] = 1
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
      const lambda = hyper.lambda0 ?? quantile(tensor(first.losses), startFraction)
      const last = lambda * growth ** (rounds - 1)
      if (weighting === 'log' && !(last < 1))
        throw new OmaiError('value', `selfPacedLearning: log weights need every threshold below 1, the last is ${last}`)
      return { round: 0, lambda, weights: first.losses.map(() => 1), ...first }
    },
    step: (s, ctx) => {
      const round = s.round + 1
      const lambda = round === 1 ? s.lambda : s.lambda * growth
      const weights = weightsAt(s.losses, lambda)
      // Nothing under the threshold: keep the model and let the threshold rise.
      if (weights.every((w) => w === 0)) return { ...s, round, lambda, weights }
      return { round, lambda, weights, ...fitOn(weighted(data, weights), foldIn(ctx.key, round)) }
    },
    done: (s) => (brokenFit(base, s.model, data.x) ? 'diverged' : s.round >= rounds ? 'completed' : undefined),
    reason: (s, _t, status) =>
      status === 'diverged' ? BROKEN_BASE : status === 'completed' ? `${s.round} rounds` : undefined,
    observe: (s): ObservationOf<SelfPacedChannels> => ({
      metrics: {
        lambda: s.lambda,
        selected: s.weights.filter((w) => w > 0).length,
        meanLoss: s.losses.reduce((a, v) => a + v, 0) / s.losses.length,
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

/** The fitted parameters of {@link selfPacedLearning}: the last round, and what its queries need. */
export type SelfPacedParams = SelfPacedState & { readonly classes: number[] | null; readonly d: number }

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
          const classes =
            base.kind === 'classifier' ? Array.from(targetVector(data.y ?? [], 'selfPacedLearning', m.n)) : null
          return { ...s, classes: classes === null ? null : [...new Set(classes)].sort((a, b) => a - b), d: m.d }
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
