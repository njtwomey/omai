/**
 * Unsupervised domain adaptation of a network: labelled source inputs and unlabelled target inputs train one feature
 * extractor and one label head, so that the head that is right on the source is right on the target. The methods differ
 * in what they add to the source cross-entropy: nothing (`source-only`, the baseline), a weight p_T(x) / p_S(x) on each
 * source row (`importance`, for a shift in the inputs alone), the distance between the two domains' feature covariances
 * (`coral`, Deep CORAL) or their kernel mean embeddings (`mmd`, multi-kernel), or a domain classifier whose gradient
 * reaches the features reversed (`dann`, Ganin and Lempitsky 2015, with its schedule for the reversal factor). Partial
 * domain adaptation (the target has some of the source's classes only) takes class weights from the target's predicted
 * class proportions (PADA, Cao et al. 2018). `domainAdaptationAlgorithm` is the loop as an algorithm, one optimiser step
 * per step; `adaptDomains` runs it.
 */

import { gradientReversal, valueAndGrad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { binaryCrossEntropyWithLogits, coral, crossEntropy, mmd } from '../losses/index.ts'
import { type Module, mlp, type Params, Tanh } from '../nn/index.ts'
import { adam, applyUpdates, type GradientTransformation } from '../optim/index.ts'
import { foldIn, type Key, key as makeKey, randint } from '../random/index.ts'
import {
  add,
  asTensor,
  cast,
  concat,
  div,
  full,
  item,
  mean,
  mul,
  primalOf,
  reshape,
  softmax,
  sum,
  type TensorLike,
  take,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  withContract,
} from '../trace/index.ts'
import { classifierDensityRatio } from './density-ratio.ts'

/** What the alignment of the domains is made of. */
export type AdaptMethod = 'source-only' | 'importance' | 'coral' | 'mmd' | 'dann'

/** The parameters of an adaptation run: the extractor, the label head and, for `dann`, the domain head. */
export type DomainAdaptationParams = {
  readonly extractor: Params
  readonly head: Params
  readonly domain?: Params
}

/** Labelled source rows. */
export interface SourceSet {
  /** Inputs `[n, d]`. */
  readonly x: TensorLike
  /** Class indices `[n]`, integers from 0. */
  readonly y: TensorLike
}

/** Options of {@link adaptDomains} and {@link domainAdaptationAlgorithm}. */
export interface DomainAdaptationOptions {
  /** Maps inputs to features `[n, f]` (end it with the activation you want the features to have). */
  readonly extractor: Module<Value, Value>
  /** Maps features to class logits `[n, K]`. */
  readonly head: Module<Value, Value>
  /** For `dann`: maps features to one domain logit `[n, 1]` (default a tanh network of one hidden layer of 16 units). */
  readonly domainHead?: Module<Value, Value>
  readonly source: SourceSet
  /** Unlabelled target inputs `[m, d]`. */
  readonly target: { readonly x: TensorLike }
  readonly method: AdaptMethod
  /** The weight of the alignment term, and for `dann` the largest reversal factor (default 1). */
  readonly weight?: number
  /**
   * A multiplier on `weight` from the training progress `p` in [0, 1] (step over steps - 1). Default: 1, except for
   * `dann`, where it is Ganin's `2 / (1 + exp(-10 p)) - 1` ({@link dannSchedule}).
   */
  readonly schedule?: (progress: number) => number
  /**
   * Partial domain adaptation: every `n` steps (`true` is 25) weight each source row by the class weight `gamma_k`, the
   * mean predicted probability of class `k` on the target divided by the largest of them.
   */
  readonly classWeighting?: boolean | number
  /** For `importance`: the weight of each source row `[n]` (default the odds of a domain classifier, see {@link classifierDensityRatio}). */
  readonly importance?: TensorLike
  /** Rows per domain in the minibatch of the `coral` and `mmd` terms (default 32). */
  readonly batchSize?: number
  /** The Gaussian bandwidths of the `mmd` term (default 0.5, 1 and 2). */
  readonly bandwidths?: readonly number[]
  readonly steps: number
  /** Default Adam at 1e-3. */
  readonly optimiser?: GradientTransformation
  /** The starting point (default the modules' own parameters). */
  readonly params?: DomainAdaptationParams
  readonly key?: Key
}

/** One step of the run. */
export interface DomainAdaptationEntry {
  readonly step: number
  /** The objective that was minimised. */
  readonly loss: number
  /** The (weighted) source cross-entropy. */
  readonly sourceLoss: number
  /** The alignment term before its weight (NaN for methods that have none). */
  readonly alignment: number
  /** The weight the alignment term had (for `dann` the reversal factor). */
  readonly lambda: number
}

/** The state of an adaptation run. */
export interface DomainAdaptationState {
  readonly params: DomainAdaptationParams
  readonly optState: unknown
  readonly step: number
  /** The class weights of partial domain adaptation (all 1 without it). */
  readonly classWeights: readonly number[]
  readonly history: readonly DomainAdaptationEntry[]
}

/** The paths of an adaptation run. */
export type DomainAdaptationPath = 'adapt/loss' | 'adapt/sourceLoss' | 'adapt/alignment' | 'adapt/lambda'

/** What an adaptation run logs. */
export const domainAdaptationContract: Contract<DomainAdaptationState, DomainAdaptationPath> = defineContract({
  'adapt/loss': scalar({
    description: 'the objective: the source cross-entropy plus the weighted alignment term',
    direction: 'lower',
    quantity: 'objective',
  }),
  'adapt/sourceLoss': scalar({
    description: 'the (weighted) cross-entropy on the labelled source rows',
    direction: 'lower',
  }),
  'adapt/alignment': scalar({
    description: 'the alignment term before its weight: covariance or MMD distance, or the domain loss',
  }),
  'adapt/lambda': scalar({ description: 'the alignment weight after the schedule (the reversal factor for DANN)' }),
})

/**
 * The schedule of the reversal factor in DANN (Ganin and Lempitsky, 2015): `2 / (1 + exp(-steepness p)) - 1` at training
 * progress `p` in [0, 1], which starts at 0 so the domain classifier is not noise to the features, and tends to 1.
 *
 * @param progress - The share of the training done, in [0, 1].
 * @param steepness - How fast it rises (default 10, as in the paper).
 * @returns The factor in [0, 1).
 * @concept domain-adaptation
 * @index function Gradient-reversal factor schedule of domain-adversarial training.
 * @example
 * ```ts
 * import { dannSchedule } from 'omai-engine/learn'
 * dannSchedule(0) // => 0
 * dannSchedule(0.5, 10).toFixed(4) // => '0.9866'
 * ```
 */
export function dannSchedule(progress: number, steepness = 10): number {
  return 2 / (1 + Math.exp(-steepness * progress)) - 1
}

const DEFAULT_BANDWIDTHS: readonly number[] = [0.5, 1, 2]

/** What {@link domainAdaptationAlgorithm} writes. */
export interface DomainAdaptationChannels {
  readonly loss: RealSteps
  readonly sourceLoss: RealSteps
  readonly 'adapt/loss': RealSteps
  readonly 'adapt/sourceLoss': RealSteps
  readonly 'adapt/alignment': RealSteps
  readonly 'adapt/lambda': RealSteps
}

/**
 * The channels of {@link domainAdaptationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { domainAdaptationChannels } from 'omai-engine/learn'
 * Object.keys(domainAdaptationChannels).length // => 6
 * ```
 */
export const domainAdaptationChannels: ChannelTable<DomainAdaptationChannels> = {
  loss: stepChannels.real('the objective: source cross-entropy plus the weighted alignment', 'lower'),
  sourceLoss: stepChannels.real('the cross-entropy on the labelled source rows', 'lower'),
  'adapt/loss': stepChannels.real(domainAdaptationContract['adapt/loss'].description, 'lower'),
  'adapt/sourceLoss': stepChannels.real(domainAdaptationContract['adapt/sourceLoss'].description, 'lower'),
  'adapt/alignment': stepChannels.real(domainAdaptationContract['adapt/alignment'].description),
  'adapt/lambda': stepChannels.real(domainAdaptationContract['adapt/lambda'].description),
}

/**
 * Domain adaptation as an algorithm: one optimiser step on the source cross-entropy plus the method's alignment term per
 * step, with the source and target inputs full batch for the cross-entropy and minibatches of `batchSize` per domain for
 * the `coral` and `mmd` terms (drawn from the step's key). For `dann` the domain head sees the features through
 * {@link gradientReversal} with the factor `weight * schedule(progress)` and its own loss at full weight. Logs the loss,
 * the source loss, the alignment term and the weight of each step.
 *
 * @param options - The modules, the two domains, the method and its knobs.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for fewer than one step, a method that needs something it was not given, or source
 *   labels and inputs of different lengths.
 * @concept domain-adaptation
 * @index algorithm Unsupervised domain adaptation loop: source-only, importance, CORAL, MMD and DANN.
 * @example
 * ```ts
 * import { domainAdaptationAlgorithm } from 'omai-engine/learn'
 * import { Linear } from 'omai-engine/nn'
 * const algorithm = domainAdaptationAlgorithm({
 *   extractor: new Linear(2, 3),
 *   head: new Linear(3, 2),
 *   source: { x: [[0, 0], [1, 1]], y: [0, 1] },
 *   target: { x: [[0.5, 0.2], [0.9, 1.1]] },
 *   method: 'coral',
 *   steps: 2,
 * })
 * algorithm.name // => 'domain-adaptation-coral'
 * ```
 */
export function domainAdaptationAlgorithm(
  options: DomainAdaptationOptions,
): Algorithm<DomainAdaptationState, keyof DomainAdaptationChannels> {
  const who = 'domainAdaptationAlgorithm'
  const { extractor, head, method } = options
  if (!(options.steps >= 1)) throw new OmaiError('value', `${who}: needs at least one step`)
  const xs = asTensor(options.source.x) as Value
  const xt = asTensor(options.target.x) as Value
  const ns = xs.shape[0] ?? 0
  const nt = xt.shape[0] ?? 0
  const ys = cast(asTensor(options.source.y), 'int32') as Value
  if ((ys.shape[0] ?? -1) !== ns) throw new OmaiError('shape', `${who}: ${ys.shape[0]} labels for ${ns} source rows`)
  if (ns === 0 || nt === 0) throw new OmaiError('value', `${who}: needs source rows and target rows`)
  const start = options.params ?? { extractor: extractor.params, head: head.params }
  const featureWidth = (extractor.apply(start.extractor, take(xs, [0], 0)) as Value).shape[1] ?? 0
  const domainHead =
    method === 'dann'
      ? (options.domainHead ??
        mlp([featureWidth, 16, 1], { activation: () => new Tanh(), key: foldIn(options.key ?? makeKey(0), 2) }))
      : undefined
  const initial: DomainAdaptationParams = {
    extractor: start.extractor,
    head: start.head,
    ...(domainHead === undefined ? {} : { domain: start.domain ?? domainHead.params }),
  }
  const classes =
    (head.apply(start.head, take(extractor.apply(start.extractor, take(xs, [0], 0)) as Value, [0], 0)) as Value)
      .shape[1] ?? 0
  const weight = options.weight ?? 1
  const schedule = options.schedule ?? (method === 'dann' ? (p: number) => dannSchedule(p) : () => 1)
  const refresh =
    options.classWeighting === true ? 25 : options.classWeighting === false ? 0 : (options.classWeighting ?? 0)
  const batch = options.batchSize ?? 32
  const bandwidths = options.bandwidths ?? DEFAULT_BANDWIDTHS
  const optimiser = options.optimiser ?? adam({ learningRate: 1e-3 })
  // The weight of each source row for a shift in the inputs alone, with mean one.
  const importance: Value =
    method === 'importance'
      ? (() => {
          const w = asTensor(options.importance ?? classifierDensityRatio(xs, xt).trainWeights) as Value
          if ((w.shape[0] ?? -1) !== ns)
            throw new OmaiError('shape', `${who}: ${w.shape[0]} importance weights for ${ns} rows`)
          return div(w, mean(w)) as Value
        })()
      : (full([ns], 1) as Value)
  const domainLabels = concat([zeros([ns, 1]), full([nt, 1], 1)], 0) as Value
  const featuresOf = (p: DomainAdaptationParams, x: Value): Value => extractor.apply(p.extractor, x) as Value
  const logitsOf = (p: DomainAdaptationParams, x: Value): Value => head.apply(p.head, featuresOf(p, x)) as Value
  /** The class weights from the target's predicted class proportions. */
  const classWeightsOf = (p: DomainAdaptationParams): number[] => {
    const average = toFlat(mean(softmax(logitsOf(p, xt), -1), 0))
    const top = Math.max(...average)
    return Array.from(average, (v) => v / top)
  }

  return {
    name: `domain-adaptation-${method}`,
    schema: withContract(
      channels({
        metrics: {
          loss: { description: domainAdaptationChannels.loss.description, direction: 'lower' },
          sourceLoss: { description: domainAdaptationChannels.sourceLoss.description, direction: 'lower' },
        },
      }),
      domainAdaptationContract,
    ),
    config: { method, weight, steps: options.steps, batchSize: batch, classWeighting: refresh },
    init: () => ({
      params: initial,
      optState: optimiser.init(initial as never),
      step: 0,
      classWeights: Array.from(toFlat(full([classes], 1))),
      history: [],
    }),
    step: (s, ctx) => {
      const progress = s.step / Math.max(1, options.steps - 1)
      const lambda = weight * schedule(progress)
      const gamma = refresh > 0 && s.step > 0 && s.step % refresh === 0 ? classWeightsOf(s.params) : s.classWeights
      // Each source row weighs its importance times the weight of its class.
      const sourceWeight = mul(importance, take(tensor(gamma), ys, 0)) as Value
      const total = item(sum(sourceWeight))
      // The domain loss weighs each domain's rows to half of the rows in all.
      const domainWeight = reshape(
        concat([mul(sourceWeight, (ns + nt) / (2 * total)), full([nt], (ns + nt) / (2 * nt))], 0),
        [ns + nt, 1],
      ) as Value
      const bs = randint(foldIn(ctx.key, 0), [Math.min(batch, ns)], 0, ns)
      const bt = randint(foldIn(ctx.key, 1), [Math.min(batch, nt)], 0, nt)
      const objective = (p: DomainAdaptationParams): readonly [Value, { source: number; align: number }] => {
        const zs = featuresOf(p, xs)
        const terms = crossEntropy(head.apply(p.head, zs) as Value, ys, { reduction: 'none' })
        const ce = div(sum(mul(sourceWeight, terms)), total) as Value
        const sourceLoss = item(primalOf(ce))
        if (method === 'source-only' || method === 'importance') return [ce, { source: sourceLoss, align: Number.NaN }]
        const zt = featuresOf(p, xt)
        if (method === 'dann') {
          const reversed = gradientReversal(concat([zs, zt], 0), lambda)
          const logits = (domainHead as Module<Value, Value>).apply(p.domain as Params, reversed) as Value
          const align = binaryCrossEntropyWithLogits(logits, domainLabels, { weight: domainWeight })
          return [add(ce, align) as Value, { source: sourceLoss, align: item(primalOf(align)) }]
        }
        const a = take(zs, bs, 0)
        const b = take(zt, bt, 0)
        const align = method === 'coral' ? coral(a, b) : mmd(a, b, { bandwidths })
        return [add(ce, mul(lambda, align)) as Value, { source: sourceLoss, align: item(primalOf(align)) }]
      }
      const { value, grad, aux } = valueAndGrad(objective, { hasAux: true })(s.params)
      const u = optimiser.update(grad as never, s.optState as never, s.params as never)
      const parts = aux as { source: number; align: number }
      const entry: DomainAdaptationEntry = {
        step: s.step,
        loss: item(primalOf(value)),
        sourceLoss: parts.source,
        alignment: parts.align,
        lambda,
      }
      ctx.log('adapt/loss', entry.loss)
      ctx.log('adapt/sourceLoss', entry.sourceLoss)
      ctx.log('adapt/alignment', entry.alignment)
      ctx.log('adapt/lambda', lambda)
      return {
        params: applyUpdates(s.params as never, u.updates) as unknown as DomainAdaptationParams,
        optState: u.state,
        step: s.step + 1,
        classWeights: gamma,
        history: [...s.history, entry],
      }
    },
    done: (s) => (s.step >= options.steps ? 'completed' : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as DomainAdaptationState,
    observe: (s): ObservationOf<DomainAdaptationChannels> => {
      const last = s.history[s.history.length - 1]
      return { metrics: last === undefined ? {} : { loss: last.loss, sourceLoss: last.sourceLoss } }
    },
  }
}

/** The outcome of {@link adaptDomains}. */
export interface DomainAdaptationResult {
  readonly params: DomainAdaptationParams
  readonly history: readonly DomainAdaptationEntry[]
  /** The class weights at the end (all 1 without class weighting). */
  readonly classWeights: readonly number[]
  /** The adapted features of inputs `[n, d]`. */
  readonly features: (x: TensorLike) => Value
  /** The adapted class logits of inputs `[n, d]`. */
  readonly logits: (x: TensorLike) => Value
}

/**
 * Adapt a network to a target domain without target labels: runs {@link domainAdaptationAlgorithm} for `steps` steps and
 * returns the trained parameters, the per-step history and the adapted features and logits as functions.
 *
 * @param options - The modules, the two domains, the method (`source-only`, `importance`, `coral`, `mmd` or `dann`) and its knobs.
 * @returns The parameters, the history and the adapted network.
 * @throws OmaiError with code `value` as {@link domainAdaptationAlgorithm}.
 * @concept domain-adaptation
 * @index function Adapt a network to unlabelled target inputs: source-only, importance, CORAL, MMD or DANN.
 * @example
 * ```ts
 * import { adaptDomains } from 'omai-engine/learn'
 * import { Linear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * // Two domains, the target shifted by 2: the source loss falls whatever the method.
 * const source = { x: [[-1], [-0.5], [0.5], [1]], y: [0, 0, 1, 1] }
 * const result = adaptDomains({
 *   extractor: new Linear(1, 2, { key: key(1) }),
 *   head: new Linear(2, 2, { key: key(2) }),
 *   source,
 *   target: { x: [[1], [1.5], [2.5], [3]] },
 *   method: 'source-only',
 *   steps: 50,
 *   key: key(0),
 * })
 * result.history.length // => 50
 * (result.history.at(-1)?.sourceLoss ?? 1) < (result.history[0]?.sourceLoss ?? 0) // => true
 * ```
 */
export function adaptDomains(options: DomainAdaptationOptions): DomainAdaptationResult {
  const { state } = runAlgorithm(domainAdaptationAlgorithm(options), {
    maxSteps: options.steps,
    key: options.key ?? makeKey(0),
  })
  const featuresOf = (x: TensorLike): Value =>
    options.extractor.apply(state.params.extractor, asTensor(x) as Value) as Value
  return {
    params: state.params,
    history: state.history,
    classWeights: state.classWeights,
    features: featuresOf,
    logits: (x) => options.head.apply(state.params.head, featuresOf(x)) as Value,
  }
}
