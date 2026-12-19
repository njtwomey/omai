/**
 * Machinery shared by the on-policy agents (policy-gradient.ts, safe.ts, imitation.ts), private to the agents:
 * actor-critic networks over discrete or box action spaces, KL divergences between their policies, rollout batches with
 * generalised advantage estimation, and the epochs of minibatch updates that PPO and its constrained variant share.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, meanOf, OmaiError, range, varianceOf } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { explainedVarianceScore } from '../metrics/index.ts'
import type { ActivationName, Params } from '../nn/index.ts'
import type { GradientTransformation, ParamTree } from '../optim/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  categoricalPolicy,
  type Decision,
  gaussianPolicy,
  minibatchIndices,
  type PolicyHead,
  type RolloutStep,
  rolloutAdvantages,
  type Transition,
} from '../rl/index.ts'
import {
  add,
  broadcastTo,
  clip,
  exp,
  fromStorage,
  fromVector,
  greater,
  item,
  logSoftmax,
  mean,
  mul,
  primalOf,
  sliceAxis,
  softmax,
  square,
  sub,
  sum,
  type Tensor,
  take,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelFor,
  type ChannelTable,
  channels,
  innerRunOptions,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  type Steps,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../trace/index.ts'
import {
  actionBox,
  actionCount,
  applyGradient,
  observationSize,
  rowsTensor,
  type Spaces,
  vectorTensor,
} from './_common.ts'
import { mlpNet } from './_networks.ts'

/** An action of a policy-gradient agent: an index for discrete spaces, a vector for box spaces. */
export type PolicyAction = number | readonly number[]

/** Network options shared by the policy-gradient agents. */
export interface ActorCriticOptions {
  /** Hidden widths of the policy network (default `[64, 64]`, stable-baselines3's MlpPolicy). */
  readonly hidden?: readonly number[]
  /** Hidden widths of the value network (default `hidden`). */
  readonly valueHidden?: readonly number[]
  /** The hidden activation (default `'tanh'`, as stable-baselines3's on-policy agents). */
  readonly activation?: ActivationName
  /** Initial log standard deviation of Gaussian policies (default 0). */
  readonly logStdInit?: number
  /** The policy network outputs the log standard deviation too (default false: one learned vector). */
  readonly stateDependentStd?: boolean
  /** Squash Gaussian actions through tanh into the action bounds (default false: actions are unbounded samples). */
  readonly squash?: boolean
  /** The initialisation key (default key(0)). */
  readonly key?: Key
  /**
   * The actions an observation allows, as a truthy entry per action (discrete actions only; default all of them). A
   * forbidden action is never drawn, and the probabilities, their entropy and their gradients are over the allowed ones
   * alone (Huang and Ontanon, 2022).
   */
  readonly actionMask?: (observation: readonly number[]) => ArrayLike<number | boolean>
}

/** The logit of a forbidden action: its probability is exactly zero in float64 (stable-baselines3-contrib's value). */
const MASKED_LOGIT = -1e8

/** The mask of each observation of a batch, one row of 1s and 0s per observation. */
export function actionMasks(
  observations: Value,
  k: number,
  mask: NonNullable<ActorCriticOptions['actionMask']>,
): Tensor {
  const [rows = 0, d = 0] = observations.shape
  const flat = toFlat(primalOf(observations))
  return rowsTensor(
    range(rows).map((i) => {
      const allowed = mask(flat.slice(i * d, (i + 1) * d))
      if (allowed.length !== k) {
        throw new OmaiError('shape', `actionMask: ${allowed.length} entries for ${k} actions`)
      }
      const row = range(k).map((a) => (allowed[a] ? 1 : 0))
      if (!row.includes(1)) throw new OmaiError('value', 'actionMask: an observation allows no action')
      return row
    }),
    k,
  )
}

/** Logits with those of forbidden actions pushed to where their probability is zero. */
export function maskLogits(logits: Value, observations: Value, mask: ActorCriticOptions['actionMask']): Value {
  if (mask === undefined) return logits
  return where(greater(actionMasks(observations, logits.shape[1] ?? 0, mask), 0), logits, MASKED_LOGIT)
}

/** The parameters of an actor-critic: the policy (network and log std), the value network and an optional cost one. */
export interface ActorCriticParams {
  readonly policy: Params
  readonly value: Params
  readonly cost?: Params
}

/**
 * The distribution of one action of a policy: the probability of each action, or the mean and standard deviation of the
 * Gaussian over a box action space (before any squashing).
 */
export type ActionDistribution =
  | { readonly discrete: true; readonly probabilities: Tensor<'float64'> }
  | { readonly discrete: false; readonly mean: Tensor<'float64'>; readonly std: Tensor<'float64'> }

/** What lies behind an action of a policy agent: the distribution it was drawn from and the critic's value. */
export interface PolicyActChannels {
  readonly 'act/policy': Stepped<readonly ActionDistribution[]>
  readonly 'act/value': RealSteps
}

const actionDistributionType = valueTypes.either(
  'discrete',
  valueTypes.record({ discrete: valueTypes.flag(), probabilities: valueTypes.float64(['actions']) }),
  valueTypes.record({
    discrete: valueTypes.flag(),
    mean: valueTypes.float64(['actions']),
    std: valueTypes.float64(['actions']),
  }),
)

/** The declaration of an `act/policy` channel. */
export const policyChannel: ChannelFor<Stepped<readonly ActionDistribution[]>> = stepChannel(
  'the distribution the action is drawn from (a Gaussian: before any squashing)',
  actionDistributionType,
)

/** The act channels of a policy agent. */
export const policyActChannels: ChannelTable<PolicyActChannels> = {
  'act/policy': policyChannel,
  'act/value': stepChannels.real("the critic's value of the observation"),
}

/** A batch of policy distributions by their parameters. */
export type PolicyDist =
  | { readonly kind: 'categorical'; readonly logits: Value }
  | { readonly kind: 'gaussian'; readonly mean: Value; readonly logStd: Value }

/** An actor-critic network pair over an environment's spaces. */
export interface ActorCritic {
  readonly params: ActorCriticParams
  readonly discrete: boolean
  readonly observationSize: number
  /** The number of actions (discrete) or the action dimension (box). */
  readonly actionSize: number
  readonly low: readonly number[]
  readonly high: readonly number[]
  dist(policy: Params, observations: Value): PolicyDist
  head(dist: PolicyDist): PolicyHead
  /** State values `[B]` of a value network. */
  value(net: Params, observations: Value): Value
  /** Actions as a tensor (`[B]` indices or `[B, d]` vectors). */
  actions(actions: readonly PolicyAction[]): Tensor
  sample(policy: Params, observation: readonly number[], key: Key): PolicyAction
  greedy(policy: Params, observation: readonly number[]): PolicyAction
}

const LOG_STD_MIN = -20
const LOG_STD_MAX = 2

/** Build the actor-critic of an environment (`cost` adds a second value network for constraint costs). */
export function actorCritic(
  env: Spaces,
  options: ActorCriticOptions,
  name: string,
  extra: { readonly cost?: boolean } = {},
): ActorCritic {
  const d = observationSize(env.observationSpace)
  const discrete = env.actionSpace.kind === 'discrete'
  const box = discrete ? undefined : actionBox(env.actionSpace, name)
  const k = discrete ? actionCount(env.actionSpace, name) : (box?.size ?? 1)
  const hidden = options.hidden ?? [64, 64]
  const valueHidden = options.valueHidden ?? hidden
  const act = options.activation ?? 'tanh'
  const key = resolveKey(options, 'actorCritic')
  const stateStd = !discrete && options.stateDependentStd === true
  const squash = !discrete && options.squash === true
  const low = box?.low ?? []
  const high = box?.high ?? []
  const policyNet = mlpNet([d, ...hidden, stateStd ? 2 * k : k], act, foldIn(key, 0), 0.01)
  const valueNet = mlpNet([d, ...valueHidden, 1], act, foldIn(key, 1))
  const costNet = mlpNet([d, ...valueHidden, 1], act, foldIn(key, 2))
  const logStd0 = fromStorage(new Float64Array(k).fill(options.logStdInit ?? 0), [k], 'float64')
  const policyParams: Params =
    discrete || stateStd ? { net: policyNet.params } : { net: policyNet.params, logStd: logStd0 }
  if (options.actionMask !== undefined && !discrete) {
    throw new OmaiError('value', `${name}: an action mask needs a discrete action space`)
  }
  const dist = (p: Params, x: Value): PolicyDist => {
    const out = policyNet.apply(p['net'] as Params, x)
    if (discrete) return { kind: 'categorical', logits: maskLogits(out, x, options.actionMask) }
    if (stateStd) {
      const ls = clip(sliceAxis(out, 1, k, 2 * k), LOG_STD_MIN, LOG_STD_MAX)
      return { kind: 'gaussian', mean: sliceAxis(out, 1, 0, k), logStd: ls }
    }
    return { kind: 'gaussian', mean: out, logStd: broadcastTo(p['logStd'] as Value, out.shape) }
  }
  const head = (q: PolicyDist): PolicyHead =>
    q.kind === 'categorical'
      ? categoricalPolicy(q.logits)
      : gaussianPolicy(q.mean, q.logStd, squash ? { squash: true, low: [...low], high: [...high] } : {})
  const one = (o: readonly number[]): Tensor => rowsTensor([o], d)
  const toAction = (v: Value): PolicyAction => {
    const flat = toFlat(v)
    return discrete ? (flat[0] ?? 0) : flat
  }
  return {
    params: {
      policy: policyParams,
      value: valueNet.params,
      ...(extra.cost === true ? { cost: costNet.params } : {}),
    },
    discrete,
    observationSize: d,
    actionSize: k,
    low,
    high,
    dist,
    head,
    value: (net, x) => sum(valueNet.apply(net, x), -1),
    actions: (actions) =>
      discrete ? vectorTensor(actions as readonly number[]) : rowsTensor(actions as readonly (readonly number[])[], k),
    sample: (p, o, key2) => toAction(head(dist(p, one(o))).sample(key2)),
    greedy: (p, o) => {
      const a = toAction(head(dist(p, one(o))).mode())
      if (typeof a === 'number') return a
      return a.map((x, i) => Math.min(high[i] ?? Infinity, Math.max(low[i] ?? -Infinity, x)))
    },
  }
}

/**
 * KL(old || new) per batch row between two policy distributions of the same kind, in closed form (categorical, or
 * diagonal Gaussian summed over action dimensions; tanh squashing does not change the KL).
 */
export function policyKl(old: PolicyDist, next: PolicyDist): Value {
  if (old.kind === 'categorical' && next.kind === 'categorical') {
    const lp = logSoftmax(old.logits, -1)
    const lq = logSoftmax(next.logits, -1)
    return sum(mul(exp(lp), sub(lp, lq)), -1)
  }
  if (old.kind === 'gaussian' && next.kind === 'gaussian') {
    // log(s_new / s_old) + (s_old^2 + (m_old - m_new)^2) / (2 s_new^2) - 1/2, per dimension.
    const varOld = exp(mul(old.logStd, 2))
    const quad = mul(add(varOld, square(sub(old.mean, next.mean))), mul(0.5, exp(mul(next.logStd, -2))))
    return sum(sub(add(sub(next.logStd, old.logStd), quad), 0.5), -1)
  }
  throw new OmaiError('value', 'policyKl: distributions of different kinds')
}

/** The rows of a batch of distributions. */
export function distRows(q: PolicyDist, rows: Tensor): PolicyDist {
  return q.kind === 'categorical'
    ? { kind: 'categorical', logits: take(q.logits, rows, 0) }
    : { kind: 'gaussian', mean: take(q.mean, rows, 0), logStd: take(q.logStd, rows, 0) }
}

/** The distribution of the single row of a batch, as a channel holds it. */
export function actionDistribution(q: PolicyDist): ActionDistribution {
  const row = (x: Value): Tensor<'float64'> => fromVector(toFlat(x))
  return q.kind === 'categorical'
    ? { discrete: true, probabilities: row(softmax(q.logits, -1)) }
    : { discrete: false, mean: row(q.mean), std: row(exp(q.logStd)) }
}

/** The act channels of one decision of an actor-critic. */
export function policyBehind(
  net: ActorCritic,
  params: ActorCriticParams,
  observation: readonly number[],
  step: Steps,
): Decision<PolicyAction, PolicyActChannels>['channels'] {
  const rows = (): Tensor => rowsTensor([observation], net.observationSize)
  return {
    'act/policy': step('act/policy', () => actionDistribution(net.dist(params.policy, rows()))),
    'act/value': step('act/value', () => toFlat(net.value(params.value, rows()))[0] ?? 0),
  }
}

/** The concrete (untraced) version of a distribution. */
function concrete(q: PolicyDist): PolicyDist {
  return q.kind === 'categorical'
    ? { kind: 'categorical', logits: primalOf(q.logits) }
    : { kind: 'gaussian', mean: primalOf(q.mean), logStd: primalOf(q.logStd) }
}

/** Values, advantages and returns of one signal (reward or cost) over a rollout. */
export interface SignalEstimates {
  readonly values: readonly number[]
  readonly advantages: readonly number[]
  readonly returns: readonly number[]
}

/** A rollout ready for updates: inputs, the behaviour policy's log-probabilities and distributions, and estimates. */
export interface RolloutBatch {
  readonly observations: readonly (readonly number[])[]
  readonly actions: readonly PolicyAction[]
  readonly logProbs: readonly number[]
  readonly oldDist: PolicyDist
  readonly reward: SignalEstimates
  readonly cost?: SignalEstimates
}

function estimates(
  pending: readonly Transition<readonly number[], PolicyAction>[],
  signal: readonly number[],
  allValues: readonly number[],
  boot: ReadonlyMap<number, number>,
  logProbs: readonly number[],
  gamma: number,
  lambda: number,
): SignalEstimates {
  const n = pending.length
  const values = allValues.slice(0, n)
  const steps: RolloutStep<readonly number[], PolicyAction>[] = pending.map((t, i) => {
    const b = boot.get(i)
    return {
      observation: t.observation,
      action: t.action,
      reward: signal[i] ?? 0,
      value: values[i] ?? 0,
      logProb: logProbs[i] ?? 0,
      terminated: t.terminated,
      truncated: t.truncated,
      ...(b === undefined ? {} : { bootstrapValue: allValues[b] ?? 0 }),
    }
  })
  const lastIndex = boot.get(n)
  const last = lastIndex === undefined ? 0 : (allValues[lastIndex] ?? 0)
  const { advantages, returns } = rolloutAdvantages({ steps }, last, gamma, lambda)
  return { values, advantages, returns }
}

/**
 * How networks with a memory read a rollout. `rows` are the observations of the steps, then those to bootstrap from, and
 * `boot` maps a step index (or the number of steps, for the one after the rollout) to the latter.
 */
export type RolloutReader = (
  rows: readonly (readonly number[])[],
  boot: ReadonlyMap<number, number>,
) => {
  /** The policy at each step. */
  readonly dist: PolicyDist
  /** A value network at every row. */
  values(net: Params): readonly number[]
}

/**
 * Turn the pending transitions of a rollout into a batch in one forward pass of each network: values of every
 * observation, of the final observations of truncated steps (their bootstrap) and of the observation after the last
 * step, the behaviour policy's log-probabilities, and GAE advantages and returns (with `cost`, for the cost too).
 * `read` replaces the forward pass for networks that take more than one observation at a time.
 */
export function prepareRollout(
  net: ActorCritic,
  params: ActorCriticParams,
  pending: readonly Transition<readonly number[], PolicyAction>[],
  gamma: number,
  lambda: number,
  cost?: (t: Transition<readonly number[], PolicyAction>) => number,
  read?: RolloutReader,
): RolloutBatch {
  const n = pending.length
  const d = net.observationSize
  const observations = pending.map((t) => t.observation)
  const rows: (readonly number[])[] = [...observations]
  // boot maps a step index (or n, for the step after the rollout) to the row holding the observation to bootstrap from.
  const boot = new Map<number, number>()
  for (const [i, t] of pending.entries()) {
    if (t.truncated && !t.terminated) {
      boot.set(i, rows.length)
      rows.push(t.nextObservation)
    }
  }
  const last = pending[n - 1]
  if (last !== undefined && !(last.terminated || last.truncated)) {
    boot.set(n, rows.length)
    rows.push(last.nextObservation)
  }
  const seen = read?.(rows, boot) ?? {
    dist: net.dist(params.policy, rowsTensor(observations, d)),
    values: (v: Params) => toFlat(net.value(v, rowsTensor(rows, d))),
  }
  const actions = pending.map((t) => t.action)
  const oldDist = concrete(seen.dist)
  const logProbs = toFlat(net.head(oldDist).logProb(net.actions(actions)))
  const values = seen.values(params.value)
  const reward = estimates(
    pending,
    pending.map((t) => t.reward),
    values,
    boot,
    logProbs,
    gamma,
    lambda,
  )
  if (cost === undefined || params.cost === undefined) return { observations, actions, logProbs, oldDist, reward }
  const costValues = seen.values(params.cost)
  return {
    observations,
    actions,
    logProbs,
    oldDist,
    reward,
    cost: estimates(pending, pending.map(cost), costValues, boot, logProbs, gamma, lambda),
  }
}

/** Standardise to mean 0 and (sample) standard deviation 1, as stable-baselines3 normalises advantages. */
export function standardize(xs: readonly number[]): number[] {
  if (xs.length < 2) return [...xs]
  const m = meanOf(xs)
  const s = Math.sqrt(varianceOf(xs, 1))
  return xs.map((x) => (x - m) / (s + 1e-8))
}

/** The explained variance of value predictions for their targets (stable-baselines3's diagnostic). */
export function explainedVariance(values: readonly number[], returns: readonly number[]): number {
  return explainedVarianceScore(returns, values).estimate.value
}

/** The inputs of a policy objective on one minibatch. */
export interface ObjectiveInputs {
  readonly logProb: Value
  readonly oldLogProb: Tensor
  readonly advantages: Tensor
  /** KL(old || new) per row (computed on demand). */
  kl(): Value
}

/** A value head trained alongside the policy: its parameter slot, targets and the values at collection time. */
export interface ValueHead {
  readonly slot: 'value' | 'cost'
  readonly returns: readonly number[]
  readonly oldValues: readonly number[]
}

/** Rows of a rollout, with the policy's distribution and the value networks' outputs on them. */
export interface PpoMinibatch {
  /** The rows of the rollout, in the order of the outputs. */
  readonly rows: readonly number[]
  dist(policy: Params): PolicyDist
  value(net: Params): Value
}

/** Shuffled rows of the rollout, each minibatch read through the feed-forward networks. */
export function rowMinibatches(
  net: ActorCritic,
  batch: RolloutBatch,
  batchSize: number,
): (key: Key) => readonly PpoMinibatch[] {
  return (key) =>
    minibatchIndices(batch.observations.length, batchSize, key).map((rows) => {
      const obs = rowsTensor(pick(batch.observations, rows), net.observationSize)
      return { rows, dist: (policy) => net.dist(policy, obs), value: (v) => net.value(v, obs) }
    })
}

/** The configuration of {@link ppoEpochs}. */
export interface PpoEpochConfig {
  readonly epochs: number
  /** The minibatches of one epoch, drawn from its key (see {@link rowMinibatches}). */
  readonly minibatches: (key: Key) => readonly PpoMinibatch[]
  /** The surrogate objective to maximise on a minibatch. */
  readonly objective: (inputs: ObjectiveInputs) => Value
  readonly clipRange: number
  readonly clipRangeVf?: number
  readonly entCoef: number
  readonly vfCoef: number
  readonly normalizeAdvantage: boolean
  readonly targetKl?: number
  /** Learning-rate factor of this update (annealing). */
  readonly scale: number
}

/** What a run of PPO epochs did. */
export interface PpoEpochResult {
  readonly params: ActorCriticParams
  readonly optState: unknown
  readonly stats: Readonly<Record<string, number>>
}

const pick = <T>(xs: readonly T[], idx: readonly number[]): T[] => idx.map((i) => xs[i] as T)

/** Where a run of PPO epochs is: the weights, the optimiser, the next minibatch, and the sums of its statistics. */
interface EpochState {
  readonly params: ActorCriticParams
  readonly optState: unknown
  readonly epoch: number
  readonly index: number
  readonly sums: Readonly<Record<string, number>>
  readonly count: number
  readonly stopped: boolean
  /** The statistics of the last minibatch taken. */
  readonly last: Readonly<Record<string, number>>
}

/** The statistics of one minibatch update, written by the run of PPO epochs at its step. */
const EPOCH_METRICS: Readonly<Record<string, { readonly description: string; readonly direction?: 'lower' }>> = {
  policyLoss: { description: 'the negated surrogate objective of the minibatch', direction: 'lower' },
  valueLoss: { description: 'the value loss of the minibatch', direction: 'lower' },
  costValueLoss: { description: 'the cost value loss of the minibatch', direction: 'lower' },
  entropy: { description: 'the mean entropy of the policy on the minibatch' },
  approxKl: { description: 'the approximate KL from the rollout policy on the minibatch' },
  clipFraction: { description: 'the share of the minibatch whose ratio is outside the clip range' },
}

/**
 * Epochs of minibatch updates on a rollout (stable-baselines3's PPO.train): per minibatch, the surrogate objective,
 * the (optionally clipped) value losses of every value head, the entropy bonus and one optimiser step; with a target
 * KL, training stops as soon as a minibatch's approximate KL exceeds 1.5 times the target (before that step). Inside a
 * step that names its run (an agent base's session), the epochs are a run of their own under it, one step per
 * minibatch with its statistics; elsewhere the same updates run as a plain loop.
 */
export function ppoEpochs(
  net: Pick<ActorCritic, 'head' | 'actions'>,
  params: ActorCriticParams,
  optState: unknown,
  opt: GradientTransformation,
  batch: RolloutBatch,
  advantages: readonly number[],
  heads: readonly ValueHead[],
  config: PpoEpochConfig,
  key: Key,
): PpoEpochResult {
  // The minibatches of each epoch, drawn from its key once.
  const drawn = new Map<number, readonly PpoMinibatch[]>()
  const minibatchesOf = (epoch: number): readonly PpoMinibatch[] => {
    const known = drawn.get(epoch)
    if (known !== undefined) return known
    const fresh = config.minibatches(foldIn(key, epoch))
    drawn.set(epoch, fresh)
    return fresh
  }
  const finished = (s: EpochState): boolean => s.stopped || s.epoch >= config.epochs
  // One minibatch: its update, or the early stop before it.
  const advance = (s: EpochState): EpochState => {
    const minibatches = minibatchesOf(s.epoch)
    const minibatch = minibatches[s.index]
    const following =
      s.index + 1 < minibatches.length ? { epoch: s.epoch, index: s.index + 1 } : { epoch: s.epoch + 1, index: 0 }
    if (minibatch === undefined) return { ...s, ...following }
    const idx = minibatch.rows
    const actions = net.actions(pick(batch.actions, idx))
    const oldLogProb = vectorTensor(pick(batch.logProbs, idx))
    const adv = pick(advantages, idx)
    const advT = vectorTensor(config.normalizeAdvantage ? standardize(adv) : adv)
    const oldDist = distRows(batch.oldDist, vectorTensor(idx))
    const targets = heads.map((h) => ({
      slot: h.slot,
      returns: vectorTensor(pick(h.returns, idx)),
      old: vectorTensor(pick(h.oldValues, idx)),
    }))
    const aux: Record<string, number> = {}
    const loss = (tree: ParamTree): Value => {
      const q = tree as ActorCriticParams
      const dist = minibatch.dist(q.policy)
      const head = net.head(dist)
      const logProb = head.logProb(actions)
      const objective = config.objective({
        logProb,
        oldLogProb,
        advantages: advT,
        kl: () => policyKl(oldDist, dist),
      })
      const entropy = mean(head.entropy())
      let total = sub(mul(config.entCoef, neg1(entropy)), objective)
      for (const t of targets) {
        const net2 = q[t.slot]
        if (net2 === undefined) continue
        let v = minibatch.value(net2)
        if (config.clipRangeVf !== undefined)
          v = add(t.old, clip(sub(v, t.old), -config.clipRangeVf, config.clipRangeVf))
        const vl = mean(square(sub(t.returns, v)))
        aux[t.slot === 'value' ? 'valueLoss' : 'costValueLoss'] = item(primalOf(vl))
        total = add(total, mul(config.vfCoef, vl))
      }
      const logRatio = toFlat(primalOf(sub(logProb, oldLogProb)))
      let kl = 0
      let clipped = 0
      for (const r of logRatio) {
        kl += (Math.exp(r) - 1 - r) / logRatio.length
        if (Math.abs(Math.exp(r) - 1) > config.clipRange) clipped += 1 / logRatio.length
      }
      aux['policyLoss'] = -item(primalOf(objective))
      aux['entropy'] = item(primalOf(entropy))
      aux['approxKl'] = kl
      aux['clipFraction'] = clipped
      return total
    }
    const { grad } = valueAndGrad(loss)(s.params)
    if (config.targetKl !== undefined && (aux['approxKl'] ?? 0) > 1.5 * config.targetKl)
      return { ...s, stopped: true, last: aux }
    const step = applyGradient(grad, s.params, opt, s.optState, config.scale)
    const sums: Record<string, number> = { ...s.sums }
    for (const [k, v] of Object.entries(aux)) sums[k] = (sums[k] ?? 0) + v
    return {
      ...s,
      ...following,
      params: step.params as ActorCriticParams,
      optState: step.optState,
      sums,
      count: s.count + 1,
      last: aux,
    }
  }
  const start: EpochState = { params, optState, epoch: 0, index: 0, sums: {}, count: 0, stopped: false, last: {} }
  const parent = innerRunOptions()
  let s = start
  if (parent.parent === undefined) {
    while (!finished(s)) s = advance(s)
  } else {
    const steps = config.epochs * Math.max(1, minibatchesOf(0).length)
    const algorithm: Algorithm<EpochState, string> = {
      name: 'ppoEpochs',
      config: {
        epochs: config.epochs,
        minibatches: minibatchesOf(0).length,
        targetKl: config.targetKl ?? null,
      } as Json,
      schema: channels({ metrics: EPOCH_METRICS }),
      init: () => start,
      step: (state) => advance(state),
      done: (state) => (state.stopped ? 'converged' : state.epoch >= config.epochs ? 'completed' : undefined),
      reason: (state, _t, status) =>
        status === 'converged'
          ? `the approximate KL of a minibatch passed 1.5 times the target (${config.targetKl})`
          : status === 'completed'
            ? `all ${config.epochs} epochs are done`
            : undefined,
      observe: (state) => ({ metrics: state.last }),
      // The weights and the optimiser's moments are the update's own business: a checkpoint of the epochs keeps none.
      serialise: () => null,
    }
    s = runAlgorithm(algorithm, { key, maxSteps: steps, ...parent }).state
  }
  const stats: Record<string, number> = {}
  for (const [k, v] of Object.entries(s.sums)) stats[k] = v / Math.max(1, s.count)
  stats['explainedVariance'] = explainedVariance(batch.reward.values, batch.reward.returns)
  stats['earlyStop'] = s.stopped ? 1 : 0
  return { params: s.params, optState: s.optState, stats }
}

const neg1 = (x: Value): Value => mul(x, -1)
