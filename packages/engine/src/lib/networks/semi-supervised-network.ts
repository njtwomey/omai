/**
 * Semi-supervised classification with a network: a few rows with a label and many without (-1 in `y`). Each step takes
 * the cross-entropy of labelled rows plus a term on a batch of unlabelled ones, whose weight rises over the first
 * steps. The term is the `method` slot (`semiSupervisedMethods`): none (the supervised baseline), pseudo-labels,
 * entropy minimisation, agreement of two noisy passes (Pi-model), agreement with a moving-average teacher (mean
 * teacher), virtual adversarial training, or FixMatch (a confident label from a weakly corrupted row, taught on a
 * strongly corrupted one). All of them assume that rows close together, in one dense region, share a label; where that
 * is false they can do worse than the baseline. The way they go wrong is confirmation bias: a wrong label, believed, is
 * taught again and spreads. `semi/classShare` and `semi/probabilities` show it, and `fittedAt` the model of any step.
 */

import { grad, valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { UNLABELLED, unlabelledMask } from '../learn/semi-supervised.ts'
import { emaUpdate, type Params } from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, normal, randint } from '../random/index.ts'
import {
  choice,
  completeOption,
  dict,
  int,
  type Option,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  asTensor,
  cast,
  div,
  equal,
  floor,
  greaterEqual,
  item,
  log,
  logicalNot,
  logSoftmax,
  maximum,
  mean,
  mul,
  nonzero,
  oneHot,
  ones,
  searchsorted,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { networkOf } from './_mlp.ts'
import { viewMakers } from './views.ts'

const WHO = 'semiSupervisedClassifier'

/** One step's unlabelled rows and the networks a method may ask, to prepare what it will teach. */
export interface UnlabelledBatch {
  /** The rows `[m, d]`. */
  readonly rows: Tensor
  /** The standard deviation of each column of all the rows `[1, d]`. */
  readonly spread: Tensor
  /** The logits of the network being trained. It can be differentiated in its input, not in its weights. */
  readonly student: (x: Value) => Value
  /** The logits of the teacher: the moving average of the weights, or the weights themselves. */
  readonly teacher: (x: Value) => Value
  /** A weakly and a strongly corrupted view of rows, drawn from the key. */
  readonly weak: (x: TensorLike, key: Key) => Tensor
  readonly strong: (x: TensorLike, key: Key) => Tensor
  readonly key: Key
}

/** What a step holds fixed while the gradient is taken. */
export interface UnlabelledTarget {
  /** The rows the network is taught on `[m, d]`. */
  readonly input: Tensor
  /** The class probabilities it is taught, `[m, classes]`, for a method that teaches some. */
  readonly target?: Tensor
  /** 1 for a row that counts, else 0 `[m]`. */
  readonly used: Tensor
}

/** What the unlabelled rows add to the loss. */
export interface SemiSupervisedMethod {
  /** The weight the teacher keeps at each step (rising from 0 over the first ones); 0: it is the network itself. */
  readonly momentum: number
  /** What to hold fixed for a batch. Absent: the unlabelled rows add nothing. */
  readonly prepare?: (batch: UnlabelledBatch) => UnlabelledTarget
  /** The term, from the logits of `input`: the mean over the `m` rows, a row that does not count adding 0. */
  readonly loss: (logits: Value, fixed: UnlabelledTarget) => Value
}

/** What a kind of method asks of the run. */
export interface SemiSupervisedProperties {
  /** Whether it learns from the rows without a label. */
  readonly unlabelled: boolean
}

const everyRow = (rows: Tensor): Tensor => ones([rows.shape[0] ?? 0]) as Tensor

/** The mean over rows of `used * value`. */
const counted = (value: Value, used: Tensor): Value => mean(mul(value, used))

/** The cross-entropy of each row's logits with its target probabilities. */
const crossWith = (logits: Value, target: Value): Value => mul(sum(mul(target, logSoftmax(logits, 1)), 1), -1)

/** The entropy of the distribution each row of logits gives. */
const entropyOf = (logits: Value): Value => crossWith(logits, softmax(logits, 1))

/** The squared distance between the probabilities of logits and a target, per row. */
const distance = (logits: Value, target: Value): Value => sum(square(sub(softmax(logits, 1), target)), 1)

/** A confident guess as a one-hot target, and which rows pass the threshold. */
function confident(logits: Value, threshold: number): { target: Tensor; used: Tensor } {
  const p = softmax(logits, 1)
  const classes = p.shape[1] ?? 0
  const at = argmax(p, 1) as Tensor
  const top = sum(mul(p, oneHot(at, classes)), 1)
  return {
    target: oneHot(at, classes) as Tensor,
    used: cast(greaterEqual(top, threshold), 'float64') as Tensor,
  }
}

const teaching = (logits: Value, fixed: UnlabelledTarget): Value =>
  counted(crossWith(logits, fixed.target as Tensor), fixed.used)

const agreeing = (logits: Value, fixed: UnlabelledTarget): Value =>
  counted(distance(logits, fixed.target as Tensor), fixed.used)

/** Agreement of the network on one noisy view with the teacher on another. */
const consistency = (momentum: number): SemiSupervisedMethod => ({
  momentum,
  prepare: (b) => ({
    input: b.weak(b.rows, foldIn(b.key, 0)),
    target: softmax(b.teacher(b.weak(b.rows, foldIn(b.key, 1))), 1) as Tensor,
    used: everyRow(b.rows),
  }),
  loss: agreeing,
})

/** Rows of a matrix scaled to unit length. */
const unit = (z: Value): Value => div(z, sqrt(maximum(sum(square(z), 1, true), 1e-24)))

const thresholdKnobs = () => ({ threshold: real(0, 1, { default: 0.95, label: 'confidence threshold' }) })

const option = (
  description: string,
  space: Parameters<typeof dict>[0],
  make: Option<SemiSupervisedMethod, SemiSupervisedProperties>['make'],
  unlabelled = true,
): Option<SemiSupervisedMethod, SemiSupervisedProperties> => ({
  description,
  properties: { unlabelled },
  space: dict(space),
  make,
})

const supervisedMethod = option(
  'ignore the rows without a label',
  {},
  () => ({ momentum: 0, loss: () => 0 as unknown as Value }),
  false,
)

const pseudoLabelMethod = option('teach the network its own confident answers', thresholdKnobs(), (k) => ({
  momentum: 0,
  prepare: (b) => ({
    input: b.weak(b.rows, foldIn(b.key, 0)),
    ...confident(b.student(b.rows), Number(k['threshold'])),
  }),
  loss: teaching,
}))

const entropyMethod = option('be sure of some class on every row', {}, () => ({
  momentum: 0,
  prepare: (b) => ({ input: b.weak(b.rows, foldIn(b.key, 0)), used: everyRow(b.rows) }),
  loss: (logits, fixed) => counted(entropyOf(logits), fixed.used),
}))

const piModelMethod = option('answer alike on two noisy copies of a row', {}, () => consistency(0))

const meanTeacherMethod = option(
  'answer alike with a moving average of itself on another noisy copy',
  { momentum: real(0, 0.9999, { default: 0.98, label: 'teacher momentum' }) },
  (k) => consistency(Number(k['momentum'])),
)

const vatMethod = option(
  'answer alike in the direction that changes the answer most',
  {
    radius: real(1e-3, 10, { log: true, default: 0.3, label: 'radius (in spreads of the column)' }),
    entropy: real(0, 10, { default: 1, label: 'weight of entropy minimisation beside it' }),
  },
  (k) => ({
    momentum: 0,
    prepare: (b) => {
      const clean = softmax(b.student(b.rows), 1) as Tensor
      // The direction in which the answer changes fastest, found from a small random step.
      const step = mul(unit(normal(b.key, b.rows.shape)), 1e-6)
      const found = grad((r: Value) => mean(crossWith(b.student(add(b.rows, mul(r, b.spread))), clean)))(step) as Value
      const input = add(b.rows, mul(mul(unit(found), Number(k['radius'])), b.spread)) as Tensor
      return { input, target: clean, used: everyRow(b.rows) }
    },
    loss: (logits, fixed) => {
      const t = fixed.target as Tensor
      // Kullback-Leibler from the clean answer: the cross-entropy less the clean answer's own entropy.
      const own = mul(sum(mul(t, log(maximum(t, 1e-300))), 1), -1)
      const smooth = sub(crossWith(logits, t), own)
      return counted(add(smooth, mul(entropyOf(logits), Number(k['entropy']))), fixed.used)
    },
  }),
)

const fixMatchMethod = option(
  'teach the confident answer on a weakly corrupted row to a strongly corrupted one',
  thresholdKnobs(),
  (k) => ({
    momentum: 0,
    prepare: (b) => ({
      input: b.strong(b.rows, foldIn(b.key, 1)),
      ...confident(b.student(b.weak(b.rows, foldIn(b.key, 0))), Number(k['threshold'])),
    }),
    loss: teaching,
  }),
)

/**
 * What the rows without a label add to the loss: `supervised` (nothing, the baseline), `pseudoLabel` (the network's
 * own confident answers), `entropy` (be sure of some answer: the boundary leaves the dense regions), `piModel` (answer
 * alike on two noisy copies), `meanTeacher` (alike with a moving average of itself; the default), `vat` (alike in the
 * direction that would change the answer most, with entropy minimisation) and `fixMatch` (a confident answer on a
 * weakly corrupted row, taught on a strongly corrupted one).
 *
 * @index table Semi-supervised loss terms: pseudo-labels, consistency, mean teacher, VAT, FixMatch.
 * @example
 * ```ts
 * import { semiSupervisedMethods } from 'omai-engine/networks'
 * semiSupervisedMethods.names // => ['supervised', 'pseudoLabel', 'entropy', 'piModel', 'meanTeacher', 'vat', 'fixMatch']
 * semiSupervisedMethods.make({ kind: 'meanTeacher', momentum: 0.9 }).momentum // => 0.9
 * ```
 */
export const semiSupervisedMethods: OptionTable<SemiSupervisedMethod, SemiSupervisedProperties> = optionTable(
  {
    supervised: supervisedMethod,
    pseudoLabel: pseudoLabelMethod,
    entropy: entropyMethod,
    piModel: piModelMethod,
    meanTeacher: meanTeacherMethod,
    vat: vatMethod,
    fixMatch: fixMatchMethod,
  },
  { default: 'meanTeacher', label: 'unlabelled rows' },
)

/** The hyperparameters of {@link semiSupervisedClassifier}. */
export interface SemiSupervisedHyper {
  /** The target value that marks an unlabelled row (default -1); NaN always marks one. Give NaN when -1 is a class. */
  readonly unlabelled?: number
  /** A `semiSupervisedMethods` option (default mean teacher). */
  readonly method: SpaceValue
  /** The hidden widths (default `[32, 32]`). */
  readonly hidden: readonly number[]
  readonly activation: 'relu' | 'tanh'
  /** The weight of the unlabelled term once it has risen (default 10; pictures and larger tables often want less). */
  readonly weight: number
  /** The share of the steps over which that weight rises from near 0 (default 0.4). */
  readonly rampUp: number
  /** A `viewMakers` option: the noise of the consistency methods and of every labelled row. */
  readonly weak: SpaceValue
  /**
   * A `viewMakers` option: the strong view of FixMatch (default noise of 0.3 column spreads). It must keep the class of
   * a row: with 0.6, the noise moves a point of two moons onto the other moon, and FixMatch teaches the weak view's
   * confident class on a point of the other class (held out, below the network trained on its labels alone).
   */
  readonly strong: SpaceValue
  /** Gradient steps (default 1000). */
  readonly steps: number
  /** Unlabelled rows per step (default 64), drawn with replacement. */
  readonly batchSize: number
  /** Labelled rows per step (default 32; all of them if there are no more). */
  readonly labelledBatchSize: number
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/**
 * The defaults of {@link semiSupervisedClassifier}.
 *
 * @example
 * ```ts
 * import { SEMI_SUPERVISED_DEFAULTS } from 'omai-engine/networks'
 * SEMI_SUPERVISED_DEFAULTS.steps // => 1000
 * ```
 */
export const SEMI_SUPERVISED_DEFAULTS: SemiSupervisedHyper = {
  method: { kind: 'meanTeacher' },
  hidden: [32, 32],
  activation: 'relu',
  weight: 10,
  rampUp: 0.4,
  weak: { kind: 'tabular', corrupt: 0, noise: 0.2 },
  strong: { kind: 'tabular', corrupt: 0, noise: 0.3 },
  steps: 1000,
  batchSize: 64,
  labelledBatchSize: 32,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
}

/** What a semi-supervised training can report. The reference rows are up to 256 of the unlabelled ones. */
export interface SemiSupervisedFitChannels {
  /** The cross-entropy of the labelled rows of the step. */
  readonly 'semi/supervisedLoss': RealSteps
  /** The method's term on the unlabelled rows of the step, before its weight. */
  readonly 'semi/unlabelledLoss': RealSteps
  /** The weight of that term at the step. */
  readonly 'semi/weight': RealSteps
  /** The share of the step's unlabelled rows that counted (above the threshold, for methods that have one). */
  readonly 'semi/used': RealSteps
  /** The mean over the reference rows of the largest class probability. */
  readonly 'semi/confidence': RealSteps
  /** The share of the reference rows where the network and its teacher give the same class. */
  readonly 'semi/agreement': RealSteps
  /** The share of the reference rows given to each class `[classes]`: one taking over is confirmation bias. */
  readonly 'semi/classShare': TensorSteps<'float64'>
  /** The class probabilities of the reference rows `[rows, classes]`. */
  readonly 'semi/probabilities': TensorSteps<'float64'>
}

/** The fit channels of {@link semiSupervisedClassifier}. */
export const SEMI_SUPERVISED_FIT: ChannelTable<SemiSupervisedFitChannels> = {
  'semi/supervisedLoss': stepChannels.real('cross-entropy of the labelled rows of the step', 'lower'),
  'semi/unlabelledLoss': stepChannels.real('the unlabelled term, before its weight', 'lower'),
  'semi/weight': stepChannels.real('weight of the unlabelled term'),
  'semi/used': stepChannels.real('share of the unlabelled rows of the step that counted'),
  'semi/confidence': stepChannels.real('mean largest class probability of the reference rows'),
  'semi/agreement': stepChannels.real('share of the reference rows where network and teacher agree'),
  'semi/classShare': stepChannels.float64('share of the reference rows given to each class', 'classes'),
  'semi/probabilities': stepChannels.float64('class probabilities of the reference rows', 'rows', 'classes'),
}

/** What lies behind a query. */
export interface SemiSupervisedPredictChannels {
  /** The output of the network `[queries, classes]`. */
  readonly 'query/logits': Tensor<'float64'>
}

/** The predict channels of {@link semiSupervisedClassifier}. */
export const SEMI_SUPERVISED_PREDICT: ChannelTable<SemiSupervisedPredictChannels> = {
  'query/logits': onceChannel('the output of the network', valueTypes.float64(['queries', 'classes'])),
}

/** A fitted semi-supervised classifier as data. */
export type SemiSupervisedParams = {
  /** The teacher's weights when the method has a moving average, else the network's. */
  readonly weights: Json
  readonly widths: number[]
  readonly activation: 'relu' | 'tanh'
  readonly classes: number[]
  /** The class of every row of the fitted data, the labelled ones as given. */
  readonly transduction: number[]
}

/** What a fitted semi-supervised classifier does. */
export interface SemiSupervisedVerbs extends Verbs {
  readonly classes: readonly number[]
  /** The class of every row of the fitted data, the labelled ones as given. */
  readonly transduction: readonly number[]
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  /** The share of the labelled rows (targets not -1) predicted as given. */
  readonly score: (data: LearnData) => number
}

/** The state of a training. */
export interface SemiSupervisedState {
  readonly params: Params
  readonly teacher: Params
  readonly memory: unknown
  readonly step: number
}

/** {@link semiSupervisedClassifier} with typed observables. */
export type SemiSupervisedClassifier = ObservableEstimator<
  SemiSupervisedHyper,
  SemiSupervisedState,
  SemiSupervisedParams,
  SemiSupervisedVerbs,
  string,
  ClassifierAnswers,
  SemiSupervisedFitChannels,
  SemiSupervisedPredictChannels
>

/** The labelled and unlabelled rows of the data and the classes. */
function read(data: LearnData, marker: number) {
  const x = asTensor(data.x, 'float64') as Tensor
  if (x.shape.length !== 2) throw new OmaiError('shape', `${WHO}: the rows must be a matrix [n, d]`)
  const y = asTensor(requireTargets(data, WHO)) as Tensor
  if (y.shape.length !== 1 || y.shape[0] !== x.shape[0])
    throw new OmaiError('shape', `${WHO}: one target a row [n], ${marker} for the unlabelled`)
  const mask = unlabelledMask(y, marker)
  const [known] = nonzero(logicalNot(mask)) as [Tensor]
  const [unknown] = nonzero(mask) as [Tensor]
  const given = take(y, known, 0) as Tensor
  // With the default marker a class is 0 or more: another negative value is more likely a slip than a class.
  const slip = (v: number): boolean => !Number.isFinite(v) || (marker === UNLABELLED && v < 0)
  if (toFlat(given).some(slip))
    throw new OmaiError(
      'value',
      `${WHO}: a target is a class (0 or more unless unlabelled is given) or ${marker} for a row without one`,
    )
  const classes = unique(given).values as Tensor
  if ((classes.shape[0] ?? 0) < 2) throw new OmaiError('value', `${WHO}: needs labelled rows of at least two classes`)
  const column = sqrt(mean(square(sub(x, mean(x, 0, true))), 0, true)) as Tensor
  return {
    x,
    y,
    known,
    unknown,
    classes,
    targets: asTensor(searchsorted(classes, given), 'int32') as Tensor,
    spread: where(greaterEqual(column, 1e-12), column, 1) as Tensor,
  }
}

/** The rise of the weight of the unlabelled term: `exp(-5 (1 - t)^2)` of the share `t` of the ramp done. */
const ramp = (step: number, length: number): number =>
  length <= 0 ? 1 : Math.exp(-5 * (1 - Math.min(1, step / length)) ** 2)

/**
 * A network classifier that learns from the rows without a label as well. `fit` takes the rows in `x` and a target per
 * row in `y`, a class where known and `-1` where not. It returns the class of every row (`transduction`) and predicts
 * new ones; `session` steps the training. `method: { kind: 'supervised' }` is the baseline that ignores the unlabelled
 * rows: compare with it, on rows it never saw, before believing a method helps. Columns are used as given; the noise of
 * the views and the radius of virtual adversarial training are in units of each column's standard deviation.
 *
 * @param hyper - Changes to {@link SEMI_SUPERVISED_DEFAULTS}.
 * @returns The estimator.
 * @concept semi-supervised-learning
 * @index estimator Semi-supervised network: mean teacher, FixMatch, pseudo-labels, VAT.
 * @example
 * ```ts
 * import { semiSupervisedClassifier } from 'omai-engine/networks'
 * // Two groups of points on a line, one of each labelled.
 * const x = [[0], [0.2], [0.4], [0.6], [3], [3.2], [3.4], [3.6]]
 * const fitted = semiSupervisedClassifier({ steps: 100 }).fit({ x, y: [0, -1, -1, -1, 1, -1, -1, -1] })
 * fitted.transduction // => [0, 0, 0, 0, 1, 1, 1, 1]
 * ```
 */
export function semiSupervisedClassifier(hyper: Partial<SemiSupervisedHyper> = {}): SemiSupervisedClassifier {
  checkOptions('semiSupervisedClassifier', hyper, {
    unlabelled: 'number',
    method: 'any',
    hidden: 'any',
    activation: ['relu', 'tanh'],
    weight: 'number',
    rampUp: 'number',
    weak: 'any',
    strong: 'any',
    steps: 'number',
    batchSize: 'number',
    labelledBatchSize: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const complete = (h: Partial<SemiSupervisedHyper>): SemiSupervisedHyper => {
    const all = { ...SEMI_SUPERVISED_DEFAULTS, ...h }
    return {
      ...all,
      method: completeOption(semiSupervisedMethods, all.method),
      weak: completeOption(viewMakers, all.weak),
      strong: completeOption(viewMakers, all.strong),
      optimiser: completeOption(optimisers, all.optimiser),
    }
  }
  return observable<
    SemiSupervisedHyper,
    SemiSupervisedState,
    SemiSupervisedParams,
    SemiSupervisedVerbs,
    string,
    ClassifierAnswers,
    SemiSupervisedFitChannels,
    SemiSupervisedPredictChannels
  >(
    {
      name: WHO,
      kind: 'classifier',
      defaults: SEMI_SUPERVISED_DEFAULTS,
      channels: { fit: SEMI_SUPERVISED_FIT, predict: SEMI_SUPERVISED_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          method: semiSupervisedMethods.space,
          activation: choice(['relu', 'tanh'], { default: h.activation, label: 'activation' }),
          weight: real(0, 100, { default: h.weight, label: 'unlabelled weight' }),
          rampUp: real(0, 1, { default: h.rampUp, label: 'ramp-up share' }),
          weak: viewMakers.space,
          strong: viewMakers.space,
          steps: int(1, 100_000, { default: h.steps, label: 'steps' }),
          batchSize: int(1, 4096, { default: h.batchSize, label: 'unlabelled batch' }),
          labelledBatchSize: int(1, 4096, { default: h.labelledBatchSize, label: 'labelled batch' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      algorithm: (data, h, key) => {
        const { x, known, unknown, classes, targets, spread } = read(data, h.unlabelled ?? UNLABELLED)
        const k = classes.shape[0] ?? 0
        const labelled = known.shape[0] ?? 0
        const free = unknown.shape[0] ?? 0
        const widths = [x.shape[1] ?? 0, ...h.hidden, k]
        const net = networkOf(widths, h.activation, foldIn(key, 0))
        const apply = (p: Params, rows: Value): Value => net.apply(p, rows)
        const method = semiSupervisedMethods.make(h.method)
        const weak = viewMakers.make(h.weak)(x)
        const strong = viewMakers.make(h.strong)(x)
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const count = Math.min(free, 256)
        // Unlabelled rows spread over the data, for what is reported about them.
        const reference =
          count === 0
            ? undefined
            : (take(x, take(unknown, cast(floor(div(mul(arange(count), free), count)), 'int32'), 0), 0) as Tensor)
        const report = [
          'semi/confidence',
          'semi/agreement',
          'semi/classShare',
          'semi/probabilities',
          'semi/supervisedLoss',
          'semi/unlabelledLoss',
          'semi/weight',
          'semi/used',
        ]
        return {
          name: 'semi-supervised-network',
          config: { method: h.method as Json, labelled, unlabelled: free },
          init: () => ({ params: net.params, teacher: net.params, memory: tx.init(net.params), step: 0 }),
          step: (s, ctx) => {
            const at = foldIn(ctx.key, 1)
            const pick =
              labelled <= h.labelledBatchSize
                ? undefined
                : (randint(foldIn(at, 0), [h.labelledBatchSize], 0, labelled) as Tensor)
            const chosen = pick === undefined ? known : (take(known, pick, 0) as Tensor)
            const truth = pick === undefined ? targets : (take(targets, pick, 0) as Tensor)
            const seen = weak(take(x, chosen, 0), foldIn(at, 1))
            const answer = oneHot(truth, k) as Tensor
            let fixed: UnlabelledTarget | undefined
            if (method.prepare !== undefined && free > 0) {
              const some = randint(foldIn(at, 2), [h.batchSize], 0, free) as Tensor
              fixed = method.prepare({
                rows: take(x, take(unknown, some, 0), 0) as Tensor,
                spread,
                student: (rows) => apply(s.params, rows),
                teacher: (rows) => apply(s.teacher, rows),
                weak,
                strong,
                key: foldIn(at, 3),
              })
            }
            const weight = fixed === undefined ? 0 : h.weight * ramp(s.step, h.rampUp * h.steps)
            const supervisedOf = (p: Params): Value => mean(crossWith(apply(p, seen), answer))
            const unlabelledOf = (p: Params): Value =>
              method.loss(apply(p, (fixed as UnlabelledTarget).input), fixed as UnlabelledTarget)
            const lossOf = (p: Params): Value =>
              fixed === undefined ? supervisedOf(p) : add(supervisedOf(p), mul(unlabelledOf(p), weight))
            const g = valueAndGrad(lossOf)(s.params).grad
            const u = tx.update(g, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as Params
            // The teacher follows closely at first, when the average so far is mostly the random start.
            const teacher =
              method.momentum > 0
                ? emaUpdate(s.teacher, params, Math.min(method.momentum, 1 - 1 / (s.step + 2)))
                : params
            if (report.some((path) => ctx.wants(path))) {
              if (ctx.wants('semi/supervisedLoss'))
                ctx.log('semi/supervisedLoss', item(supervisedOf(s.params) as Tensor))
              if (ctx.wants('semi/unlabelledLoss') && fixed !== undefined)
                ctx.log('semi/unlabelledLoss', item(unlabelledOf(s.params) as Tensor))
              if (ctx.wants('semi/weight')) ctx.log('semi/weight', weight)
              if (ctx.wants('semi/used') && fixed !== undefined) ctx.log('semi/used', item(mean(fixed.used) as Tensor))
              if (reference !== undefined) {
                const logits = apply(teacher, reference)
                const p = softmax(logits, 1) as Tensor
                const found = argmax(p, 1) as Tensor
                const share = mean(oneHot(found, k), 0) as Tensor
                if (ctx.wants('semi/confidence'))
                  ctx.log('semi/confidence', item(mean(sum(mul(p, oneHot(found, k)), 1)) as Tensor))
                if (ctx.wants('semi/agreement')) {
                  const same = equal(found, argmax(apply(params, reference), 1))
                  ctx.log('semi/agreement', item(mean(cast(same, 'float64')) as Tensor))
                }
                if (ctx.wants('semi/classShare')) ctx.log('semi/classShare', share)
                if (ctx.wants('semi/probabilities')) ctx.log('semi/probabilities', p)
              }
            }
            return { params, teacher, memory: u.state, step: s.step + 1 }
          },
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'semi/supervisedLoss': scalar({
          description: 'cross-entropy of the labelled rows of the step',
          quantity: 'objective',
          direction: 'lower',
        }),
      }),
      params: (s, data, h) => {
        const { x, y, classes } = read(data, h.unlabelled ?? UNLABELLED)
        const widths = [x.shape[1] ?? 0, ...h.hidden, classes.shape[0] ?? 0]
        const logits = networkOf(widths, h.activation).apply(s.teacher, x)
        const found = take(classes, argmax(logits, 1), 0)
        return {
          weights: stateToJson(s.teacher),
          widths,
          activation: h.activation,
          classes: Array.from(toFlat(classes)),
          transduction: Array.from(toFlat(where(unlabelledMask(y, h.unlabelled ?? UNLABELLED), found, y) as Tensor)),
        }
      },
      chain: (p) => {
        const net = networkOf(p.widths, p.activation)
        const weights = stateFromJson(p.weights) as Params
        const classes = asTensor(p.classes, 'float64')
        return (x, step) => {
          const logits = step('query/logits', () => {
            const rows = asTensor(x, 'float64') as Tensor
            if (rows.shape.length !== 2 || rows.shape[1] !== p.widths[0])
              throw new OmaiError('shape', `${WHO}: the rows must be [m, ${p.widths[0]}]`)
            return net.apply(weights, rows) as Tensor<'float64'>
          })
          return {
            answers: {
              predicted: step('predicted', () => take(classes, argmax(logits(), 1), 0) as Tensor),
              proba: step('proba', () => softmax(logits(), 1) as Tensor),
            },
            channels: { 'query/logits': logits },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        return {
          classes: p.classes,
          transduction: p.transduction,
          nFeaturesIn: p.widths[0] as number,
          predict,
          predictProba: (x: TensorLike): Tensor => chain(x).answers.proba(),
          score: (data: LearnData): number => {
            const y = asTensor(requireTargets(data, WHO)) as Tensor
            const known = greaterEqual(y, 0)
            const right = equal(predict(data.x), y)
            const n = item(sum(cast(known, 'float64')) as Tensor)
            return item(sum(where(known, cast(right, 'float64'), 0)) as Tensor) / Math.max(1, n)
          },
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
