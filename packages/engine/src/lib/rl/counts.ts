/**
 * Count tables of a tabular environment and the models they give: visits of every state-action pair and where they
 * went, kept as a persistent value that one transition at a time extends, the empirical MDP of the counts with a stated
 * rule for pairs never tried, the optimistic R-max model, and a draw of an MDP from the posterior (Dirichlet transitions
 * and Gaussian rewards). Model-based exploration (R-max, UCB-VI, posterior sampling), Dyna-style planners and offline
 * learners all work from such tables.
 */

import { OmaiError } from '../base/index.ts'
import { dirichlet, type Key, normal, split } from '../random/index.ts'
import {
  add,
  arange,
  concat,
  div,
  floorDiv,
  fromStorage,
  full,
  greater,
  greaterEqual,
  maximum,
  mul,
  oneHot,
  ones,
  primalOf,
  reshape,
  slice,
  sqrt,
  stack,
  take,
  tile,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import type { TabularMdp } from './mdp.ts'

/**
 * What has been seen of a tabular environment: for every pair `(s, a)` (index `s * nActions + a`) how many times it was
 * tried, where the continuing transitions went, how many ended the episode and the sum of the rewards. It is a value:
 * {@link addTransition} returns a new table and shares the rows it did not change.
 *
 * @concept model-based-rl
 */
export interface TransitionCounts {
  readonly nStates: number
  readonly nActions: number
  /** `N(s, a)` by pair. */
  readonly n: Float64Array
  /** `N(s, a, s')` of the transitions that continued: one row of `nStates` counts per pair. */
  readonly next: readonly Float64Array[]
  /** How many of the `N(s, a)` transitions ended the episode. */
  readonly ended: Float64Array
  /** The sum of the rewards received after the pair. */
  readonly rewardSum: Float64Array
}

/**
 * An empty count table.
 *
 * @param nStates - The number of states.
 * @param nActions - The number of actions.
 * @returns The table with every count zero.
 * @throws OmaiError with code `value` unless both sizes are positive integers.
 * @concept model-based-rl
 * @index function Empty transition count table.
 * @example
 * ```ts
 * import { transitionCounts } from 'omai-engine/rl'
 * transitionCounts(3, 2).n.length // => 6
 * ```
 */
export function transitionCounts(nStates: number, nActions: number): TransitionCounts {
  if (!(Number.isInteger(nStates) && nStates >= 1 && Number.isInteger(nActions) && nActions >= 1))
    throw new OmaiError('value', 'transitionCounts: nStates and nActions must be positive integers')
  const pairs = nStates * nActions
  const empty = new Float64Array(nStates)
  return {
    nStates,
    nActions,
    n: new Float64Array(pairs),
    next: Array.from({ length: pairs }, () => empty),
    ended: new Float64Array(pairs),
    rewardSum: new Float64Array(pairs),
  }
}

/**
 * The counts after one more transition, as a new table (the old one is unchanged). A transition that ended the episode
 * counts as an ending of its pair, not as a visit of the state it ended in, so a terminal state that is never left
 * stays unvisited and nothing flows into it.
 *
 * @param counts - The table.
 * @param state - The state the transition left.
 * @param action - The action taken.
 * @param reward - The reward received.
 * @param next - The state reached.
 * @param terminated - Whether the episode ended with the transition (default false).
 * @returns The extended table.
 * @throws OmaiError with code `value` for a state or action out of range.
 * @concept model-based-rl
 * @index function Extend a transition count table by one transition, persistently.
 * @example
 * ```ts
 * import { addTransition, transitionCounts } from 'omai-engine/rl'
 * const c = addTransition(transitionCounts(2, 1), 0, 0, 1.5, 1)
 * [c.n[0], c.rewardSum[0], c.next[0]?.[1]] // => [1, 1.5, 1]
 * ```
 */
export function addTransition(
  counts: TransitionCounts,
  state: number,
  action: number,
  reward: number,
  next: number,
  terminated = false,
): TransitionCounts {
  const { nStates: S, nActions: A } = counts
  if (!(Number.isInteger(state) && state >= 0 && state < S && Number.isInteger(next) && next >= 0 && next < S))
    throw new OmaiError('value', `addTransition: states must be in 0 ... ${S - 1}, got ${state} -> ${next}`)
  if (!(Number.isInteger(action) && action >= 0 && action < A))
    throw new OmaiError('value', `addTransition: action ${action} is not in 0 ... ${A - 1}`)
  const pair = state * A + action
  const n = counts.n.slice()
  const rewardSum = counts.rewardSum.slice()
  const ended = counts.ended.slice()
  n[pair] = (n[pair] ?? 0) + 1
  rewardSum[pair] = (rewardSum[pair] ?? 0) + reward
  if (terminated) {
    ended[pair] = (ended[pair] ?? 0) + 1
    return { ...counts, n, ended, rewardSum }
  }
  const row = (counts.next[pair] ?? new Float64Array(S)).slice()
  row[next] = (row[next] ?? 0) + 1
  const rows = counts.next.slice()
  rows[pair] = row
  return { ...counts, n, next: rows, ended, rewardSum }
}

/** What a pair that was never tried does in the model of a table. */
export type UnvisitedRule = 'terminate' | 'selfLoop' | 'uniform' | { readonly reward: number }

/** Options of {@link mdpFromCounts}. */
export interface MdpFromCountsOptions {
  /** The discount of the MDP (default 1). */
  readonly gamma?: number
  /**
   * What a pair that was never tried does: `'terminate'` (the default) ends the episode with reward 0, `{ reward }`
   * ends it with that reward (a penalty makes the model pessimistic), `'selfLoop'` stays in the state with reward 0 and
   * `'uniform'` moves to a uniformly drawn state with reward 0.
   */
  readonly unvisited?: UnvisitedRule
  /** The start distribution (default uniform over the states). */
  readonly initial?: ArrayLike<number>
}

const flat = (v: Value): Float64Array => Float64Array.from(toFlat(primalOf(v)))

/** The counts as tensors: the continuing next-state counts as `[pairs, states]`. */
const nextMatrix = (counts: TransitionCounts): Value =>
  counts.next.length === 0
    ? zeros([0, counts.nStates])
    : stack(counts.next.map((r) => fromStorage(r, [counts.nStates], 'float64')))

const startDistribution = (S: number, initial: ArrayLike<number> | undefined, who: string): Float64Array => {
  if (initial === undefined) return flat(div(ones([S]), S))
  if (initial.length !== S)
    throw new OmaiError('shape', `${who}: initial has ${initial.length} entries for ${S} states`)
  return Float64Array.from(initial)
}

/**
 * The empirical MDP of a count table: the transition probabilities of a pair are the shares of its transitions that went
 * to each next state or ended the episode, its reward the mean reward, and a pair never tried follows the `unvisited`
 * rule. Any solver of `rl` then runs on it.
 *
 * @param counts - The table.
 * @param options - The discount, the rule for untried pairs and the start distribution.
 * @returns The MDP.
 * @throws OmaiError with code `value` for a non-finite penalty or an unknown rule, and with code `shape` for a start
 *   distribution of the wrong length.
 * @concept model-based-rl
 * @index function The empirical MDP of a transition count table.
 * @example
 * ```ts
 * import { addTransition, mdpFromCounts, transitionCounts } from 'omai-engine/rl'
 * let c = transitionCounts(2, 1)
 * c = addTransition(c, 0, 0, 1, 1)
 * c = addTransition(c, 0, 0, 3, 0)
 * const mdp = mdpFromCounts(c, { unvisited: 'selfLoop' })
 * [Array.from(mdp.transitions), Array.from(mdp.rewards)] // => [[0.5, 0.5, 0, 1], [2, 0]]
 * ```
 */
export function mdpFromCounts(counts: TransitionCounts, options: MdpFromCountsOptions = {}): TabularMdp {
  const { nStates: S, nActions: A } = counts
  const P = S * A
  const rule = options.unvisited ?? 'terminate'
  if (typeof rule === 'object' && !Number.isFinite(rule.reward))
    throw new OmaiError('value', 'mdpFromCounts: the unvisited reward must be finite')
  if (typeof rule === 'string' && rule !== 'terminate' && rule !== 'selfLoop' && rule !== 'uniform')
    throw new OmaiError('value', `mdpFromCounts: unknown unvisited rule ${String(rule)}`)
  const n = fromStorage(counts.n, [P], 'float64')
  const seen = greater(n, 0)
  const denominator = maximum(n, 1)
  const observed = div(nextMatrix(counts), reshape(denominator, [P, 1]))
  const ended = div(fromStorage(counts.ended, [P], 'float64'), denominator)
  const meanReward = div(fromStorage(counts.rewardSum, [P], 'float64'), denominator)
  const fallback =
    rule === 'selfLoop' ? oneHot(floorDiv(arange(P), A), S) : rule === 'uniform' ? div(ones([P, S]), S) : zeros([P, S])
  const stays = rule === 'selfLoop' || rule === 'uniform'
  return {
    nStates: S,
    nActions: A,
    transitions: flat(where(reshape(seen, [P, 1]), observed, fallback)),
    terminal: flat(where(seen, ended, stays ? 0 : 1)),
    rewards: flat(where(seen, meanReward, typeof rule === 'object' ? rule.reward : 0)),
    initial: startDistribution(S, options.initial, 'mdpFromCounts'),
    gamma: options.gamma ?? 1,
  }
}

/** Options of {@link rmaxMdp}. */
export interface RmaxOptions {
  /** A pair is known after this many tries (`m`). */
  readonly visitThreshold: number
  /** The largest reward of one step, which the unknown pairs are assumed to pay for ever. */
  readonly rMax: number
  /** The discount of the MDP (default 1). */
  readonly gamma?: number
}

/**
 * The R-max model of a count table (Brafman and Tennenholtz 2002): the pairs tried at least `visitThreshold` times are as
 * estimated; every other pair, and an extra absorbing state numbered `nStates`, lead to that extra state, where every
 * action pays `rMax` on every step. Planning in it sends the agent to the nearest pair it does not yet know.
 *
 * @param counts - The table.
 * @param options - The visit threshold, the largest reward and the discount.
 * @returns An MDP with `nStates + 1` states (the last is the absorbing one); its start distribution is uniform over the
 *   real states.
 * @throws OmaiError with code `value` when `visitThreshold` is below 1.
 * @concept model-based-rl
 * @reference Brafman and Tennenholtz (2002), R-max, a general polynomial time algorithm for near-optimal reinforcement learning.
 * @index function R-max optimistic model built from transition counts.
 * @example
 * ```ts
 * import { addTransition, rmaxMdp, transitionCounts } from 'omai-engine/rl'
 * const c = addTransition(transitionCounts(2, 1), 0, 0, 0.5, 1)
 * const mdp = rmaxMdp(c, { visitThreshold: 1, rMax: 1 })
 * [mdp.nStates, Array.from(mdp.rewards)] // => [3, [0.5, 1, 1]]
 * ```
 */
export function rmaxMdp(counts: TransitionCounts, options: RmaxOptions): TabularMdp {
  const { nStates: S, nActions: A } = counts
  const P = S * A
  if (!(options.visitThreshold >= 1)) throw new OmaiError('value', 'rmaxMdp: visitThreshold must be at least 1')
  const n = fromStorage(counts.n, [P], 'float64')
  const known = greaterEqual(n, options.visitThreshold)
  const denominator = maximum(n, 1)
  const observed = div(nextMatrix(counts), reshape(denominator, [P, 1]))
  const ended = div(fromStorage(counts.ended, [P], 'float64'), denominator)
  const meanReward = div(fromStorage(counts.rewardSum, [P], 'float64'), denominator)
  const heaven = oneHot(S, S + 1)
  const knownRows = concat([observed, zeros([P, 1])], 1)
  const transitions = concat(
    [where(reshape(known, [P, 1]), knownRows, heaven), tile(reshape(heaven, [1, S + 1]), [A, 1])],
    0,
  )
  const terminal = concat([where(known, ended, 0), zeros([A])], 0)
  const rewards = concat([where(known, meanReward, options.rMax), full([A], options.rMax)], 0)
  return {
    nStates: S + 1,
    nActions: A,
    transitions: flat(transitions),
    terminal: flat(terminal),
    rewards: flat(rewards),
    initial: flat(concat([div(ones([S]), S), zeros([1])], 0)),
    gamma: options.gamma ?? 1,
  }
}

/** Options of {@link samplePosteriorMdp}. */
export interface PosteriorOptions {
  /** The Dirichlet prior weight on every next state (default 1). */
  readonly transitionPrior?: number
  /** The Gaussian prior on a pair's mean reward (default mean 0, sd 1). */
  readonly rewardPrior?: { readonly mean: number; readonly sd: number }
  /** The standard deviation of the reward noise (default 1). */
  readonly noiseSd?: number
  /** The discount of the MDP (default 1). */
  readonly gamma?: number
  /** The start distribution (default uniform). */
  readonly initial?: ArrayLike<number>
}

/**
 * One MDP drawn from the posterior of a count table (posterior sampling for reinforcement learning, Strens 2000): the
 * next-state probabilities of each pair are Dirichlet with the prior weight plus the counts (with one more category for
 * the episode's end when any ending has been seen), and the mean reward is Gaussian with the conjugate posterior of the
 * prior and the noise: precision `1 / sd^2 + N / noiseSd^2`, mean `(m0 / sd^2 + sum R / noiseSd^2)` over it. With the
 * default prior (mean 0, sd 1, noise 1) the mean is `sum R / (N + 1)` and the standard deviation `1 / sqrt(N + 1)`.
 *
 * @param counts - The table.
 * @param key - The key of the draw.
 * @param options - The priors, the noise, the discount and the start distribution.
 * @returns The sampled MDP.
 * @throws OmaiError with code `value` for a non-positive prior or noise.
 * @concept model-based-rl
 * @reference Strens (2000), A Bayesian framework for reinforcement learning.
 * @index function One MDP drawn from the posterior of a transition count table.
 * @example
 * ```ts
 * import { addTransition, samplePosteriorMdp, transitionCounts } from 'omai-engine/rl'
 * import { key } from 'omai-engine/random'
 * const mdp = samplePosteriorMdp(addTransition(transitionCounts(2, 1), 0, 0, 1, 1), key(0))
 * Array.from(mdp.transitions).slice(0, 2).reduce((a, b) => a + b, 0).toFixed(6) // => '1.000000'
 * ```
 */
export function samplePosteriorMdp(counts: TransitionCounts, key: Key, options: PosteriorOptions = {}): TabularMdp {
  const { nStates: S, nActions: A } = counts
  const P = S * A
  const prior = options.transitionPrior ?? 1
  const m0 = options.rewardPrior?.mean ?? 0
  const sd0 = options.rewardPrior?.sd ?? 1
  const noise = options.noiseSd ?? 1
  if (!(prior > 0 && sd0 > 0 && noise > 0))
    throw new OmaiError('value', 'samplePosteriorMdp: the priors and the noise must be positive')
  const anyEnded = counts.ended.some((x) => x > 0)
  const K = S + (anyEnded ? 1 : 0)
  const keys = split(key, P + 1)
  const alpha = add(
    prior,
    concat(
      anyEnded
        ? [nextMatrix(counts), reshape(fromStorage(counts.ended, [P], 'float64'), [P, 1])]
        : [nextMatrix(counts)],
      1,
    ),
  )
  const rows = keys.slice(0, P).map((k, p) => dirichlet(k, reshape(take(alpha, p), [K]), 1))
  const draws = reshape(concat(rows, 0), [P, K])
  const precision = add(1 / sd0 ** 2, mul(fromStorage(counts.n, [P], 'float64'), 1 / noise ** 2))
  const mean = div(add(m0 / sd0 ** 2, mul(fromStorage(counts.rewardSum, [P], 'float64'), 1 / noise ** 2)), precision)
  const rewards = add(mean, div(normal(keys[P] as Key, [P]), sqrt(precision)))
  return {
    nStates: S,
    nActions: A,
    transitions: flat(anyEnded ? slice(draws, [0, 0], [P, S]) : draws),
    terminal: anyEnded ? flat(reshape(slice(draws, [0, S], [P, S + 1]), [P])) : new Float64Array(P),
    rewards: flat(rewards),
    initial: startDistribution(S, options.initial, 'samplePosteriorMdp'),
    gamma: options.gamma ?? 1,
  }
}
