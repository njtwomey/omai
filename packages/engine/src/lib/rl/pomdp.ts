/**
 * Partially observable Markov decision processes on small tables: the model and its builder, the belief update (a
 * prediction through the transitions followed by Bayes' rule), exact finite-horizon value iteration over alpha vectors
 * with incremental pruning (an upper-envelope sweep for two states, a linear program per vector otherwise) and an
 * epsilon tolerance, point-based value iteration over a set of beliefs, the value of a belief and the action an
 * alpha-vector set takes there, a rollout, and the tiger problem of Kaelbling, Littman and Cassandra (1998).
 */

import { argmaxOf, type Json, OmaiError } from '../base/index.ts'
import { bayesRule } from '../foundations/index.ts'
import { ddot } from '../numerics/linalg/index.ts'
import { linprog } from '../optim/index.ts'
import { categorical, foldIn, type Key } from '../random/index.ts'
import {
  add,
  concat,
  full,
  ones,
  reshape,
  sub,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  toMatrix,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'

/**
 * A finite POMDP in nested tables: `transitions[a][s][s']` is the probability of moving from s to s' under action a,
 * `observations[a][s'][o]` the probability of observing o when action a lands in s', `rewards[s][a]` the expected
 * reward of action a in state s, and `gamma` the discount. The tables are small, so they are plain nested arrays.
 *
 * @concept partially-observable-mdp
 * @index structure A finite POMDP: transitions, observations, rewards, discount.
 */
export interface Pomdp {
  readonly nStates: number
  readonly nActions: number
  readonly nObservations: number
  readonly transitions: readonly (readonly (readonly number[])[])[]
  readonly observations: readonly (readonly (readonly number[])[])[]
  readonly rewards: readonly (readonly number[])[]
  readonly gamma: number
}

/** A linear function of the belief, `b -> sum_s b(s) values[s]`, with the action at the root of its conditional plan. */
export interface AlphaVector {
  readonly values: readonly number[]
  /** The action at the root of the plan; -1 for the zero vector of horizon 0. */
  readonly action: number
}

/** How a set of alpha vectors is pruned after each backup. */
export type PrunePolicy = 'incremental' | 'none'

/** Options of the exact value iteration. */
export interface PomdpValueOptions {
  /** Drop a vector that raises the value anywhere by less than this times the value scale (default 1e-4). */
  readonly epsilon?: number
  /** `incremental` prunes after each observation's cross-sum and after the union over actions; `none` never. */
  readonly prune?: PrunePolicy
}

const TOL = 1e-9
const DEFAULT_EPSILON = 1e-4

function checkRows(rows: readonly (readonly number[])[], width: number, what: string): void {
  for (const [i, row] of rows.entries()) {
    if (row.length !== width)
      throw new OmaiError('value', `pomdp: ${what}[${i}] has ${row.length} entries, not ${width}`)
    const total = row.reduce((acc, x) => acc + x, 0)
    if (row.some((x) => x < 0) || Math.abs(total - 1) > 1e-9) {
      throw new OmaiError('value', `pomdp: ${what}[${i}] sums to ${total}, not 1`)
    }
  }
}

/**
 * Build a POMDP from nested tables and check that every row of probabilities is a distribution.
 *
 * @param spec - `transitions[a][s][s']`, `observations[a][s'][o]`, `rewards[s][a]` and the discount (default 0.95).
 * @returns The POMDP.
 * @throws OmaiError with code `value` when a row is not a distribution or the tables disagree in size.
 * @concept partially-observable-mdp
 * @example
 * ```ts
 * import { pomdp } from 'omai-engine/rl'
 * const p = pomdp({
 *   transitions: [[[1, 0], [0, 1]]],
 *   observations: [[[0.9, 0.1], [0.1, 0.9]]],
 *   rewards: [[0], [0]],
 * })
 * [p.nStates, p.nActions, p.nObservations] // => [2, 1, 2]
 * ```
 */
export function pomdp(spec: {
  readonly transitions: readonly (readonly (readonly number[])[])[]
  readonly observations: readonly (readonly (readonly number[])[])[]
  readonly rewards: readonly (readonly number[])[]
  readonly gamma?: number
}): Pomdp {
  const nA = spec.transitions.length
  const nS = spec.rewards.length
  const nO = spec.observations[0]?.[0]?.length ?? 0
  if (spec.observations.length !== nA) {
    throw new OmaiError('value', 'pomdp: transitions and observations differ in the number of actions')
  }
  for (const [a, rows] of spec.transitions.entries()) {
    if (rows.length !== nS) throw new OmaiError('value', `pomdp: transitions[${a}] has ${rows.length} rows, not ${nS}`)
    checkRows(rows, nS, `transitions[${a}]`)
    const obs = spec.observations[a] ?? []
    if (obs.length !== nS) throw new OmaiError('value', `pomdp: observations[${a}] has ${obs.length} rows, not ${nS}`)
    checkRows(obs, nO, `observations[${a}]`)
  }
  for (const [s, row] of spec.rewards.entries()) {
    if (row.length !== nA) throw new OmaiError('value', `pomdp: rewards[${s}] has ${row.length} entries, not ${nA}`)
  }
  return {
    nStates: nS,
    nActions: nA,
    nObservations: nO,
    transitions: spec.transitions,
    observations: spec.observations,
    rewards: spec.rewards,
    gamma: spec.gamma ?? 0.95,
  }
}

/** State, action and observation indices of the tiger problem. */
export const TIGER = {
  left: 0,
  right: 1,
  listen: 0,
  openLeft: 1,
  openRight: 2,
  hearLeft: 0,
  hearRight: 1,
} as const

/** The options of the tiger problem. */
export interface TigerOptions {
  /** Probability that listening hears the tiger on the side it is (0.85 in the original). */
  readonly accuracy?: number
  /** The cost of listening (1). */
  readonly listenCost?: number
  /** Reward of opening the door without the tiger (+10). */
  readonly treasure?: number
  /** The size of the penalty of opening the door with the tiger (100, paid as -100). */
  readonly tigerPenalty?: number
  readonly gamma?: number
}

/**
 * The tiger problem (Kaelbling, Littman and Cassandra 1998): a tiger is behind the left or the right door. Listening
 * costs 1 and hears the tiger on its side with probability `accuracy`; opening the door without the tiger pays 10,
 * opening the door with the tiger pays -100, and either opening resets the tiger to a random side and gives an
 * uninformative observation. States: tiger left, tiger right; actions: listen, open left, open right; observations:
 * hear left, hear right (see {@link TIGER}).
 *
 * @param options - Accuracy, costs and discount.
 * @returns The POMDP.
 * @concept partially-observable-mdp
 * @index function The tiger POMDP of Kaelbling, Littman and Cassandra.
 * @example
 * ```ts
 * import { tigerPomdp } from 'omai-engine/rl'
 * tigerPomdp({ accuracy: 0.85 }).observations[0] // => [[0.85, 0.15], [0.15, 0.85]]
 * ```
 */
export function tigerPomdp(options: TigerOptions = {}): Pomdp {
  const q = options.accuracy ?? 0.85
  const listen = -(options.listenCost ?? 1)
  const win = options.treasure ?? 10
  const lose = -(options.tigerPenalty ?? 100)
  const stay = [
    [1, 0],
    [0, 1],
  ]
  const reset = [
    [0.5, 0.5],
    [0.5, 0.5],
  ]
  return pomdp({
    transitions: [stay, reset, reset],
    observations: [
      [
        [q, 1 - q],
        [1 - q, q],
      ],
      reset,
      reset,
    ],
    rewards: [
      [listen, lose, win],
      [listen, win, lose],
    ],
    gamma: options.gamma ?? 0.95,
  })
}

/** The belief after an action and an observation, with the belief before the observation and P(o | b, a). */
export interface BeliefStep {
  readonly predicted: number[]
  readonly posterior: number[]
  readonly evidence: number
}

/**
 * The belief update `b'(s') ∝ O(o | s', a) Σ_s T(s' | s, a) b(s)`: predict through the transitions, then apply Bayes' rule
 * ({@link bayesRule}) with the observation likelihoods.
 *
 * @param p - The POMDP.
 * @param belief - The belief over states.
 * @param action - The action taken.
 * @param observation - The observation received.
 * @returns The predicted belief, the posterior and the evidence P(o | b, a).
 * @throws OmaiError with code `value` when the observation has probability zero under the belief.
 * @concept partially-observable-mdp
 * @index function The belief update of a POMDP: predict, then Bayes' rule.
 * @example
 * ```ts
 * import { beliefUpdate, tigerPomdp, TIGER } from 'omai-engine/rl'
 * const step = beliefUpdate(tigerPomdp({ accuracy: 0.85 }), [0.5, 0.5], TIGER.listen, TIGER.hearLeft)
 * step.posterior // => [0.85, 0.15]
 * ```
 */
export function beliefUpdate(p: Pomdp, belief: readonly number[], action: number, observation: number): BeliefStep {
  const nS = p.nStates
  const T = p.transitions[action] ?? []
  const O = p.observations[action] ?? []
  const predicted = toFlat(zeros([nS]))
  for (let s = 0; s < nS; s++) {
    const w = belief[s] ?? 0
    const row = T[s] ?? []
    for (let s2 = 0; s2 < nS; s2++) predicted[s2] = (predicted[s2] ?? 0) + w * (row[s2] ?? 0)
  }
  const likelihood = predicted.map((_, s2) => O[s2]?.[observation] ?? 0)
  const update = bayesRule(predicted, likelihood)
  return { predicted, posterior: update.posterior, evidence: update.evidence }
}

/**
 * The value of a belief under an alpha-vector set and the index of the maximising vector (the first on ties).
 *
 * @param alphas - The vectors.
 * @param belief - The belief.
 * @returns The value and the index.
 * @concept partially-observable-mdp
 * @index function The value of a belief under alpha vectors and the maximising vector.
 * @example
 * ```ts
 * import { beliefValue } from 'omai-engine/rl'
 * const alphas = [{ values: [1, 0], action: 0 }, { values: [0, 2], action: 1 }]
 * beliefValue(alphas, [0.25, 0.75]) // => { value: 1.5, index: 1 }
 * ```
 */
export function beliefValue(
  alphas: readonly AlphaVector[],
  belief: readonly number[],
): { value: number; index: number } {
  let value = -Infinity
  let index = -1
  for (const [i, alpha] of alphas.entries()) {
    const v = ddot(alpha.values, belief)
    if (v > value + 1e-12) {
      value = v
      index = i
    }
  }
  return { value, index }
}

/** Remove vectors dominated at every state, and duplicates. */
function pointwisePrune(vs: readonly AlphaVector[]): AlphaVector[] {
  const out: AlphaVector[] = []
  for (const v of vs) {
    if (out.some((w) => w.values.every((x, s) => x >= (v.values[s] ?? 0) - TOL))) continue
    for (let i = out.length - 1; i >= 0; i--) {
      if (v.values.every((x, s) => x >= (out[i]?.values[s] ?? 0) - TOL)) out.splice(i, 1)
    }
    out.push(v)
  }
  return out
}

interface Line {
  readonly v: AlphaVector
  readonly c: number
  readonly m: number
}

/**
 * The vectors that are maximal somewhere on the two-state belief simplex, ordered from b(s0) = 0 to b(s0) = 1: as
 * lines `v(x) = values[1] + x (values[0] - values[1])` in x = b(s0), the upper envelope on [0, 1] by the hull of lines
 * by slope, and then epsilon-pruning: a line that raises the envelope of its neighbours by less than `epsilon` times the
 * value scale anywhere is dropped.
 */
function envelopePrune(vs: readonly AlphaVector[], epsilon: number): AlphaVector[] {
  const lines: Line[] = pointwisePrune(vs)
    .map((v) => ({ v, c: v.values[1] ?? 0, m: (v.values[0] ?? 0) - (v.values[1] ?? 0) }))
    .sort((a, b) => a.m - b.m || b.c - a.c)
  const cross = (a: Line, b: Line): number => (a.c - b.c) / (b.m - a.m)
  const at = (l: Line, x: number): number => l.c + l.m * x
  const hull: Line[] = []
  for (const l of lines) {
    const top = hull[hull.length - 1]
    if (top !== undefined && Math.abs(top.m - l.m) < TOL) continue
    while (hull.length >= 2) {
      const a = hull[hull.length - 2] as Line
      const b = hull[hull.length - 1] as Line
      if (cross(a, l) > cross(a, b)) break
      hull.pop()
    }
    hull.push(l)
  }
  const kept = hull.filter((l, i) => {
    const prev = hull[i - 1]
    const next = hull[i + 1]
    const lo = prev === undefined ? -Infinity : cross(prev, l)
    const hi = next === undefined ? Infinity : cross(l, next)
    return Math.min(hi, 1) - Math.max(lo, 0) > TOL
  })
  const scale = 1 + Math.max(0, ...kept.map((l) => Math.max(Math.abs(l.c), Math.abs(l.c + l.m))))
  // The most a line raises the envelope of its neighbours is where they cross (or at an end of [0, 1]).
  const gain = (i: number): number => {
    const l = kept[i] as Line
    const left = kept[i - 1]
    const right = kept[i + 1]
    if (left === undefined && right === undefined) return Infinity
    let x = 0
    if (left !== undefined && right !== undefined) x = Math.min(1, Math.max(0, cross(left, right)))
    else if (left !== undefined) x = 1
    const best = Math.max(left === undefined ? -Infinity : at(left, x), right === undefined ? -Infinity : at(right, x))
    return at(l, x) - best
  }
  while (kept.length > 1) {
    let worst = -1
    let least = epsilon * scale
    for (let i = 0; i < kept.length; i++) {
      const g = gain(i)
      if (g < least) {
        least = g
        worst = i
      }
    }
    if (worst < 0) break
    kept.splice(worst, 1)
  }
  return kept.map((l) => l.v)
}

/**
 * How much better than every vector of `others` the vector `w` is at its best belief: the optimum of the linear
 * program `max δ  s.t.  b·(w − u) ≥ δ for every u, Σb = 1, b ≥ 0, δ ≥ 0` (Cassandra, Littman and Zhang 1997). A vector
 * that is beaten at every belief makes the program infeasible, which is an advantage of zero.
 */
function advantage(w: AlphaVector, others: readonly AlphaVector[]): number {
  const nS = w.values.length
  const m = others.length
  const diff = sub(tensor(others.map((u) => [...u.values])), tensor([...w.values]))
  // Variables (b, δ): b·(u − w) + δ <= 0 for every u, Σb = 1.
  const r = linprog({
    c: concat([zeros([nS]), full([1], -1)]),
    aUb: concat([diff, ones([m, 1])], 1),
    bUb: zeros([m]),
    aEq: concat([ones([1, nS]), zeros([1, 1])], 1),
    bEq: [1],
  })
  return r.status === 'optimal' ? -r.fun : 0
}

/**
 * Remove the vectors of a set that are best nowhere, by one linear program each: a vector is dropped when its best
 * advantage over the rest of the set is at most `epsilon` times the value scale.
 */
function lpPrune(vs: readonly AlphaVector[], epsilon: number): AlphaVector[] {
  const kept = pointwisePrune(vs)
  const scale = 1 + Math.max(0, ...kept.map((v) => Math.max(...v.values.map(Math.abs))))
  let i = 0
  while (i < kept.length && kept.length > 1) {
    const w = kept[i] as AlphaVector
    const others = kept.filter((_, j) => j !== i)
    if (advantage(w, others) <= Math.max(epsilon * scale, TOL)) kept.splice(i, 1)
    else i += 1
  }
  return kept
}

/**
 * Prune a set of alpha vectors to those that are maximal somewhere (up to `epsilon` times the value scale): the
 * upper envelope of lines for two states, one linear program per vector for more.
 *
 * @param p - The POMDP (its number of states chooses the method).
 * @param vectors - The vectors.
 * @param epsilon - The tolerance (default 1e-4).
 * @returns The pruned set; for two states ordered from b(s0) = 0 to b(s0) = 1.
 * @concept partially-observable-mdp
 * @example
 * ```ts
 * import { pruneAlphaVectors, tigerPomdp } from 'omai-engine/rl'
 * const vs = [{ values: [1, 0], action: 0 }, { values: [0, 1], action: 1 }, { values: [0.2, 0.2], action: 2 }]
 * // The constant vector is below the envelope max(x, 1 - x) everywhere.
 * pruneAlphaVectors(tigerPomdp(), vs).length // => 2
 * ```
 */
export function pruneAlphaVectors(
  p: Pomdp,
  vectors: readonly AlphaVector[],
  epsilon: number = DEFAULT_EPSILON,
): AlphaVector[] {
  return p.nStates === 2 ? envelopePrune(vectors, epsilon) : lpPrune(vectors, epsilon)
}

/**
 * The back-projections of a set of vectors through action a: `g[o][k](s) = γ Σ_s' T(s' | s, a) O(o | s', a) α_k(s')`.
 */
function projections(p: Pomdp, alphas: readonly AlphaVector[], a: number): number[][][] {
  const nS = p.nStates
  const T = p.transitions[a] ?? []
  const O = p.observations[a] ?? []
  const out: number[][][] = []
  for (let o = 0; o < p.nObservations; o++) {
    // weights[s] = γ T(· | s, a) ⊙ O(o | ·, a)
    const weights = T.map((row) => row.map((t, s2) => p.gamma * t * (O[s2]?.[o] ?? 0)))
    out.push(
      alphas.map((alpha) => {
        const g = toFlat(zeros([nS]))
        for (let s = 0; s < nS; s++) g[s] = ddot(weights[s] ?? [], alpha.values)
        return g
      }),
    )
  }
  return out
}

/** The reward of action a in every state, as a vector. */
function rewardVector(p: Pomdp, a: number): number[] {
  return p.rewards.map((row) => row[a] ?? 0)
}

/** The cross-sum of two sets of vectors: every sum of one of each. */
function crossSum(left: readonly (readonly number[])[], right: readonly (readonly number[])[]): number[][] {
  const nS = left[0]?.length ?? 0
  const sums = add(
    reshape(tensor(left.map((v) => [...v])), [left.length, 1, nS]),
    reshape(tensor(right.map((v) => [...v])), [1, right.length, nS]),
  )
  return toArray(reshape(sums, [left.length * right.length, nS])) as number[][]
}

function backupExact(p: Pomdp, alphas: readonly AlphaVector[], options: Required<PomdpValueOptions>): AlphaVector[] {
  const incremental = options.prune === 'incremental'
  const candidates: AlphaVector[] = []
  for (let a = 0; a < p.nActions; a++) {
    let sums: number[][] = [rewardVector(p, a)]
    for (const g of projections(p, alphas, a)) {
      sums = crossSum(sums, g)
      if (incremental)
        sums = pruneAlphaVectors(
          p,
          sums.map((values) => ({ values, action: a })),
          options.epsilon,
        ).map((v) => [...v.values])
    }
    for (const values of sums) candidates.push({ values, action: a })
  }
  return incremental ? pruneAlphaVectors(p, candidates, options.epsilon) : candidates
}

/** The state of {@link pomdpValueIterationAlgorithm}: the pruned alpha-vector sets of horizons 0 to `horizon`. */
export interface PomdpValueState {
  readonly layers: readonly (readonly AlphaVector[])[]
  readonly horizon: number
}

/** What {@link pomdpValueIterationAlgorithm} writes. */
export interface PomdpValueIterationChannels {
  readonly vectors: RealSteps
  readonly uniformValue: RealSteps
  readonly alphas: TensorSteps<'float64'>
  readonly actions: TensorSteps<'int32'>
}

/**
 * The channels of {@link pomdpValueIterationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pomdpValueIterationChannels } from 'omai-engine/rl'
 * Object.keys(pomdpValueIterationChannels) // => ['vectors', 'uniformValue', 'alphas', 'actions']
 * ```
 */
export const pomdpValueIterationChannels: ChannelTable<PomdpValueIterationChannels> = {
  vectors: stepChannels.real('alpha vectors in the current layer', 'lower'),
  uniformValue: stepChannels.real('value of the uniform belief', 'higher'),
  alphas: stepChannels.float64('the alpha vectors of the current layer, one row each', 'vectors', 'states'),
  actions: stepChannels.int32('the action at the root of the plan of each alpha vector', 'vectors'),
}

const ALPHA_TENSORS = {
  alphas: { role: 'state', description: 'the alpha vectors, one row each', shape: ['vectors', 'states'] },
  actions: { role: 'output', description: 'the action of each alpha vector', shape: ['vectors'] },
} as const

/** The vectors of a set as rows, and the action of each. */
function alphaTensors(
  vectors: readonly AlphaVector[],
  nStates: number,
): NonNullable<ObservationOf<PomdpValueIterationChannels>['tensors']> {
  const n = vectors.length
  return {
    alphas: { role: 'state', value: vectors.flatMap((v) => v.values), shape: [n, nStates] },
    actions: {
      role: 'output',
      value: tensor(
        vectors.map((v) => v.action),
        { dtype: 'int32' },
      ),
      shape: [n],
    },
  }
}

/**
 * Exact finite-horizon POMDP value iteration over alpha vectors (Smallwood and Sondik 1973) as an {@link Algorithm}, one
 * backup per step. The backup of the set of horizon t-1 picks, for each action a, one vector α_o of that set per
 * observation o: `α(s) = r(s, a) + γ Σ_o Σ_s' T(s' | s, a) O(o | s', a) α_o(s')`; the cross-sum over observations is pruned
 * after each observation (incremental pruning, Cassandra, Littman and Zhang 1997), and the union over actions at the
 * end. Pruning is by the upper envelope for two states and by one linear program per vector otherwise, with an
 * epsilon tolerance that keeps near-duplicate vectors from piling up as the values converge.
 *
 * @param p - The POMDP.
 * @param options - The pruning tolerance and policy.
 * @returns The algorithm; its state holds every layer so far (layer 0 is the zero vector).
 * @concept partially-observable-mdp
 * @index algorithm Exact POMDP value iteration over alpha vectors with incremental pruning.
 * @example
 * ```ts
 * import { pomdpValueIterationAlgorithm, tigerPomdp } from 'omai-engine/rl'
 * pomdpValueIterationAlgorithm(tigerPomdp()).name // => 'pomdpValueIteration'
 * ```
 */
export function pomdpValueIterationAlgorithm(
  p: Pomdp,
  options: PomdpValueOptions = {},
): Algorithm<PomdpValueState, keyof PomdpValueIterationChannels> {
  const resolved: Required<PomdpValueOptions> = {
    epsilon: options.epsilon ?? DEFAULT_EPSILON,
    prune: options.prune ?? 'incremental',
  }
  const uniform = toFlat(full([p.nStates], 1 / p.nStates))
  return {
    name: 'pomdpValueIteration',
    config: {
      nStates: p.nStates,
      nActions: p.nActions,
      nObservations: p.nObservations,
      gamma: p.gamma,
      ...resolved,
    } as Json,
    schema: channels({
      metrics: {
        vectors: { description: pomdpValueIterationChannels.vectors.description, direction: 'lower' },
        uniformValue: { description: pomdpValueIterationChannels.uniformValue.description, direction: 'higher' },
      },
      tensors: ALPHA_TENSORS,
    }),
    init: () => ({ layers: [[{ values: toFlat(zeros([p.nStates])), action: -1 }]], horizon: 0 }),
    step: (s) => {
      const last = s.layers[s.layers.length - 1] ?? []
      return { layers: [...s.layers, backupExact(p, last, resolved)], horizon: s.horizon + 1 }
    },
    // A finite-horizon recursion tests nothing: it only stops early when a value overflows.
    done: (s) => {
      const layer = s.layers[s.layers.length - 1] ?? []
      return layer.length === 0 ? 'diverged' : divergedIfNotFinite(layer.map((v) => v.values))
    },
    reason: (_s, _t, status) => (status === 'diverged' ? 'a value of the current layer is not finite' : undefined),
    observe: (s): ObservationOf<PomdpValueIterationChannels> => {
      const layer = s.layers[s.layers.length - 1] ?? []
      return {
        metrics: { vectors: layer.length, uniformValue: beliefValue(layer, uniform).value },
        tensors: alphaTensors(layer, p.nStates),
      }
    },
  }
}

/**
 * Exact finite-horizon POMDP value iteration: the pruned alpha-vector sets of horizons 0 to `horizon`, each vector
 * carrying the action at the root of its plan. See {@link pomdpValueIterationAlgorithm}.
 *
 * @param p - The POMDP.
 * @param horizon - The number of backups.
 * @param options - The pruning tolerance and policy, and the run options.
 * @returns `layers[t]` is the set for horizon t; the value of a belief is {@link beliefValue} of the set.
 * @concept partially-observable-mdp
 * @index function Exact finite-horizon POMDP value iteration; returns the alpha-vector layers.
 * @example
 * ```ts
 * import { beliefValue, pomdpValueIteration, tigerPomdp } from 'omai-engine/rl'
 * const { layers } = pomdpValueIteration(tigerPomdp(), 1)
 * // One step to go at the uniform belief: opening a door is worth (10 - 100) / 2 and listening is worth -1.
 * beliefValue(layers[1] ?? [], [0.5, 0.5]).value // => -1
 * ```
 */
export function pomdpValueIteration(
  p: Pomdp,
  horizon: number,
  options: PomdpValueOptions & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): { layers: AlphaVector[][] } {
  const { epsilon, prune, ...run } = options
  const solver: PomdpValueOptions = {
    ...(epsilon === undefined ? {} : { epsilon }),
    ...(prune === undefined ? {} : { prune }),
  }
  const result = runAlgorithm(pomdpValueIterationAlgorithm(p, solver), { ...run, maxSteps: horizon })
  return { layers: result.state.layers.map((layer) => [...layer]) }
}

/** The state of {@link pointBasedValueIterationAlgorithm}. */
export interface PointBasedState {
  readonly alphas: readonly AlphaVector[]
  readonly iteration: number
  /** The largest change of the value over the belief set in the last backup. */
  readonly delta: number
}

/** Options of point-based value iteration. */
export interface PointBasedOptions {
  /** The vectors to start from (default: the lowest possible return, min r / (1 - γ), or zero when γ = 1). */
  readonly init?: readonly AlphaVector[]
  /** Stop when no belief's value changes by more than this (default 1e-8). */
  readonly tol?: number
}

/** The best vector at belief b for one point-based backup (Pineau, Gordon and Thrun 2003). */
function backupAt(p: Pomdp, alphas: readonly AlphaVector[], b: readonly number[]): AlphaVector {
  let best: AlphaVector = { values: [], action: -1 }
  let bestValue = -Infinity
  for (let a = 0; a < p.nActions; a++) {
    let values = rewardVector(p, a)
    for (const g of projections(p, alphas, a)) {
      const k = argmaxOf(g.map((v) => ddot(v, b)))
      values = toFlat(add(tensor(values), tensor(g[k] ?? [])))
    }
    const value = ddot(values, b)
    if (value > bestValue + 1e-12) {
      bestValue = value
      best = { values, action: a }
    }
  }
  return best
}

/** What {@link pointBasedValueIterationAlgorithm} writes. */
export interface PointBasedValueIterationChannels {
  readonly delta: RealSteps
  readonly vectors: RealSteps
  readonly alphas: TensorSteps<'float64'>
  readonly actions: TensorSteps<'int32'>
}

/**
 * The channels of {@link pointBasedValueIterationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pointBasedValueIterationChannels } from 'omai-engine/rl'
 * Object.keys(pointBasedValueIterationChannels) // => ['delta', 'vectors', 'alphas', 'actions']
 * ```
 */
export const pointBasedValueIterationChannels: ChannelTable<PointBasedValueIterationChannels> = {
  delta: stepChannels.real('largest change of the value over the belief set', 'lower'),
  vectors: stepChannels.real('alpha vectors', 'lower'),
  alphas: pomdpValueIterationChannels.alphas,
  actions: pomdpValueIterationChannels.actions,
}

/**
 * Point-based value iteration (Pineau, Gordon and Thrun 2003) as an {@link Algorithm}: each step backs up one alpha
 * vector at every belief of a fixed set, so the set of vectors never grows beyond the number of beliefs. The vectors
 * are a lower bound of the optimal value when the start is (the default start is), and the value at each belief of the
 * set never decreases. This is the route to problems with more states than exact value iteration handles.
 *
 * @param p - The POMDP.
 * @param beliefs - The beliefs to back up at.
 * @param options - The starting vectors and the tolerance.
 * @returns The algorithm.
 * @concept partially-observable-mdp
 * @index algorithm Point-based POMDP value iteration over a fixed set of beliefs.
 * @example
 * ```ts
 * import { pointBasedValueIterationAlgorithm, tigerPomdp } from 'omai-engine/rl'
 * pointBasedValueIterationAlgorithm(tigerPomdp(), [[0.5, 0.5]]).name // => 'pointBasedValueIteration'
 * ```
 */
export function pointBasedValueIterationAlgorithm(
  p: Pomdp,
  beliefs: TensorLike,
  options: PointBasedOptions = {},
): Algorithm<PointBasedState, keyof PointBasedValueIterationChannels> {
  const beliefsRows = toMatrix(beliefs, 'pointBasedValueIterationAlgorithm')
  const tol = options.tol ?? 1e-8
  const lowest = p.gamma < 1 ? Math.min(...p.rewards.map((row) => Math.min(...row))) / (1 - p.gamma) : 0
  const start = options.init ?? [{ values: toFlat(full([p.nStates], lowest)), action: -1 }]
  const values = (alphas: readonly AlphaVector[]): number[] => beliefsRows.map((b) => beliefValue(alphas, b).value)
  // An infinite reward (an action that is forbidden, or one that wins outright) makes the changes between the vectors
  // infinite or undefined, for a while or for good; that is the model speaking. With finite rewards a change that is
  // not finite means the vectors are lost.
  const unbounded =
    p.rewards.some((row) => row.includes(-Infinity) || row.includes(Infinity)) &&
    !p.rewards.some((row) => row.some(Number.isNaN))
  return {
    name: 'pointBasedValueIteration',
    config: { nStates: p.nStates, nActions: p.nActions, gamma: p.gamma, beliefs: beliefsRows.length, tol } as Json,
    schema: channels({
      metrics: {
        delta: {
          description: pointBasedValueIterationChannels.delta.description,
          direction: 'lower',
          quantity: 'change',
        },
        vectors: { description: pointBasedValueIterationChannels.vectors.description, direction: 'lower' },
      },
      tensors: ALPHA_TENSORS,
    }),
    init: () => ({ alphas: start, iteration: 0, delta: Infinity }),
    step: (s) => {
      const next: AlphaVector[] = []
      for (const b of beliefsRows) {
        const alpha = backupAt(p, s.alphas, b)
        if (!next.some((w) => w.action === alpha.action && w.values.every((x, i) => x === alpha.values[i])))
          next.push(alpha)
      }
      const before = values(s.alphas)
      const delta = Math.max(0, ...values(next).map((v, i) => Math.abs(v - (before[i] ?? 0))))
      return { alphas: next, iteration: s.iteration + 1, delta }
    },
    done: (s) => {
      if (s.iteration === 0) return undefined
      if (!unbounded && !Number.isFinite(s.delta)) return 'diverged'
      if (!(s.delta < tol)) return undefined
      // Vectors with no entries at all are no value function, however little they move.
      return s.alphas.every((a) => a.values.length === 0) ? 'diverged' : 'converged'
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'no finite value function was found'
      return status === 'converged'
        ? toleranceStop('the largest change of a value over the beliefs fell below the tolerance', s.delta, tol)
        : undefined
    },
    observe: (s): ObservationOf<PointBasedValueIterationChannels> => ({
      metrics: { ...(s.iteration === 0 ? {} : { delta: s.delta }), vectors: s.alphas.length },
      tensors: alphaTensors(s.alphas, p.nStates),
    }),
  }
}

/**
 * Point-based value iteration over a set of beliefs, run to convergence or `iterations` backups.
 *
 * @param p - The POMDP.
 * @param beliefs - The beliefs.
 * @param options - Starting vectors, tolerance, the iteration cap (default 500) and the run options.
 * @returns The alpha vectors, the number of backups and whether it converged.
 * @concept partially-observable-mdp
 * @index function Point-based POMDP value iteration; returns the alpha vectors.
 * @example
 * ```ts
 * import { beliefValue, pointBasedValueIteration, tigerPomdp } from 'omai-engine/rl'
 * const beliefs = [[0.5, 0.5], [0.95, 0.05], [0.05, 0.95]]
 * const { alphas } = pointBasedValueIteration(tigerPomdp(), beliefs, { iterations: 200 })
 * beliefValue(alphas, [0.95, 0.05]).value > beliefValue(alphas, [0.5, 0.5]).value // => true
 * ```
 */
export function pointBasedValueIteration(
  p: Pomdp,
  beliefs: TensorLike,
  options: PointBasedOptions & { readonly iterations?: number } & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): { alphas: AlphaVector[]; iterations: number; converged: boolean } {
  const beliefsRows = toMatrix(beliefs, 'pointBasedValueIteration')
  const { iterations, init, tol, ...run } = options
  const solver: PointBasedOptions = { ...(init === undefined ? {} : { init }), ...(tol === undefined ? {} : { tol }) }
  const result = runAlgorithm(pointBasedValueIterationAlgorithm(p, beliefsRows, solver), {
    ...run,
    maxSteps: iterations ?? 500,
  })
  return {
    alphas: [...result.state.alphas],
    iterations: result.state.iteration,
    converged: result.status === 'converged',
  }
}

/** A rollout of a POMDP policy: the true states and the beliefs (one more than the steps), then what each step did. */
export interface PomdpRollout {
  readonly states: number[]
  readonly beliefs: number[][]
  readonly actions: number[]
  readonly rewards: number[]
  readonly observations: number[]
}

/**
 * A rollout of `steps` steps from the belief `belief0`, acting by an alpha-vector set (the action of the vector that is
 * maximal at the current belief) or by a function of the belief, with the true state drawn from `belief0` and every
 * transition and observation drawn from the model by keys folded from `key`.
 *
 * @param p - The POMDP.
 * @param policy - Alpha vectors, or a function from a belief to an action.
 * @param belief0 - The initial belief.
 * @param steps - The number of steps.
 * @param key - The random key.
 * @returns States, beliefs, actions, rewards and observations.
 * @concept partially-observable-mdp
 * @index function Rollout of a POMDP policy with its beliefs.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { simulatePomdp, tigerPomdp } from 'omai-engine/rl'
 * const run = simulatePomdp(tigerPomdp(), () => 0, [0.5, 0.5], 3, key(0))
 * run.actions // => [0, 0, 0]
 * ```
 */
export function simulatePomdp(
  p: Pomdp,
  policy: readonly AlphaVector[] | ((belief: readonly number[]) => number),
  belief0: readonly number[],
  steps: number,
  key: Key,
): PomdpRollout {
  const act = (b: readonly number[]): number => {
    if (typeof policy === 'function') return policy(b)
    const alpha = policy[beliefValue(policy, b).index]
    return Math.max(0, alpha?.action ?? 0)
  }
  let s = categorical(foldIn(key, 0), belief0, []).data[0] ?? 0
  let b = [...belief0]
  const out: PomdpRollout = { states: [s], beliefs: [b], actions: [], rewards: [], observations: [] }
  for (let t = 0; t < steps; t++) {
    const k = foldIn(foldIn(key, 1), t)
    const a = act(b)
    const s2 = categorical(foldIn(k, 0), p.transitions[a]?.[s] ?? [], []).data[0] ?? 0
    const o = categorical(foldIn(k, 1), p.observations[a]?.[s2] ?? [], []).data[0] ?? 0
    out.actions.push(a)
    out.rewards.push(p.rewards[s]?.[a] ?? 0)
    out.observations.push(o)
    b = beliefUpdate(p, b, a, o).posterior
    s = s2
    out.states.push(s)
    out.beliefs.push(b)
  }
  return out
}

/**
 * The intervals of b(s0) in [0, 1] on which each vector of a two-state set is maximal, left to right: where the
 * optimal action changes as the belief moves.
 *
 * @param alphas - A set of two-state vectors.
 * @returns The intervals with the action of the maximal vector on each.
 * @concept partially-observable-mdp
 * @example
 * ```ts
 * import { beliefRegions } from 'omai-engine/rl'
 * beliefRegions([{ values: [1, 0], action: 0 }, { values: [0, 1], action: 1 }])
 * // => [{ from: 0, to: 0.5, action: 1 }, { from: 0.5, to: 1, action: 0 }]
 * ```
 */
export function beliefRegions(alphas: readonly AlphaVector[]): { from: number; to: number; action: number }[] {
  const lines = alphas.map((al) => ({
    c: al.values[1] ?? 0,
    m: (al.values[0] ?? 0) - (al.values[1] ?? 0),
    action: al.action,
  }))
  const at = (x: number): number => {
    let best = 0
    for (const [i, l] of lines.entries()) {
      const top = lines[best] as (typeof lines)[number]
      if (l.c + l.m * x > top.c + top.m * x + 1e-12) best = i
    }
    return best
  }
  const out: { from: number; to: number; action: number }[] = []
  let x = 0
  let i = at(0)
  for (let guard = 0; guard <= lines.length && lines.length > 0; guard++) {
    const current = lines[i] as (typeof lines)[number]
    let next = 1
    let j = -1
    for (const [k, l] of lines.entries()) {
      if (k === i || l.m <= current.m) continue
      const xc = (current.c - l.c) / (l.m - current.m)
      if (xc > x + 1e-12 && xc < next) {
        next = xc
        j = k
      }
    }
    out.push({ from: x, to: next, action: current.action })
    if (j < 0) break
    x = next
    i = j
  }
  return out
}
