// Shared plumbing of the tabular agents (private to methods/rl/agents): observations to state indices, step sizes,
// exploration schedules, random tie-breaking, copy-on-write tables and the working tables of one update.
import { maxOf, OmaiError } from '../base/index.ts'
import type { LearningRateSchedule } from '../optim/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { nestedTable as nested, tableRow as row } from '../rl/tables.ts'
import type { Space } from '../space/index.ts'
import { fromStorage, type Tensor } from '../tensor/index.ts'

/** What a tabular agent needs from an environment: its spaces (and, for type inference, its observations). */
export interface TabularEnvLike<O> {
  readonly observationSpace: Space
  readonly actionSpace: Space
  reset?(key: Key): { readonly observation: O }
}

/** How observations map to rows of a table. */
export interface TabularCoding<O> {
  readonly nStates: number
  readonly nActions: number
  encode(observation: O): number
}

/** Options shared by every tabular agent for mapping observations to table rows. */
export interface TabularCodingOptions<O> {
  /** Map an observation to a state index in `[0, nStates)` (default: discrete, tuple-of-discrete or multi-discrete). */
  readonly encode?: (observation: O) => number
  /** The number of states (default from the observation space). */
  readonly nStates?: number
  /** The number of actions (default from the discrete action space). */
  readonly nActions?: number
}

function radices(space: Space): number[] | undefined {
  if (space.kind === 'discrete') return [space.n]
  if (space.kind === 'multiDiscrete') return [...space.nvec]
  if (space.kind === 'tuple') {
    const out: number[] = []
    for (const s of space.spaces) {
      if (s.kind !== 'discrete') return undefined
      out.push(s.n)
    }
    return out
  }
  return undefined
}

/**
 * The coding of a tabular agent: the given `encode`, or a mixed-radix code of a discrete, tuple-of-discrete or
 * multi-discrete observation space (`[a, b, c]` in spaces of sizes `[na, nb, nc]` is `(a nb + b) nc + c`).
 */
export function tabularCoding<O>(
  env: TabularEnvLike<O>,
  options: TabularCodingOptions<O>,
  name: string,
): TabularCoding<O> {
  const action = env.actionSpace
  const nActions = options.nActions ?? (action.kind === 'discrete' ? action.n : undefined)
  if (nActions === undefined) throw new OmaiError('value', `${name}: needs a discrete action space or nActions`)
  const space = env.observationSpace
  const r = radices(space)
  const start = space.kind === 'discrete' ? (space.start ?? 0) : 0
  let nStates = options.nStates
  if (nStates === undefined && r !== undefined) nStates = r.reduce((a, b) => a * b, 1)
  if (nStates === undefined) throw new OmaiError('value', `${name}: give nStates for this observation space`)
  if (options.encode !== undefined) return { nStates, nActions, encode: options.encode }
  if (r === undefined) throw new OmaiError('value', `${name}: give encode for this observation space`)
  const encode = (o: O): number => {
    if (typeof o === 'number') return o - start
    const xs = o as unknown as readonly number[]
    let code = 0
    for (const [i, n] of r.entries()) code = code * n + (xs[i] ?? 0)
    return code
  }
  return { nStates, nActions, encode }
}

/** A step size: a constant, sample averages (`1 / n`) or any function of the visit count `n`. */
export type StepSize = number | 'sample-average' | ((visits: number) => number)

/** The step size after `visits` visits (counting the current one). */
export function stepSizeAt(alpha: StepSize, visits: number): number {
  if (typeof alpha === 'number') return alpha
  if (alpha === 'sample-average') return 1 / Math.max(visits, 1)
  return alpha(visits)
}

/** A rate (exploration or step size) as a constant or a schedule. */
export type Rate = number | LearningRateSchedule

/** The value of a rate at a count. */
export function rateAt(rate: Rate, count: number): number {
  return typeof rate === 'number' ? rate : rate(count)
}

/** A uniform number in [0, 1) from a key. */
export function unit(k: Key): number {
  return uniform(k, []).data[0] ?? 0
}

/** A uniformly random index below `n`. */
export function randomIndex(k: Key, n: number): number {
  return Math.min(n - 1, Math.floor(unit(k) * n))
}

/** Whether an epsilon-greedy policy draws its action at random for this key. */
export function explores(epsilon: number, k: Key): boolean {
  return epsilon > 0 && unit(foldIn(k, 0)) < epsilon
}

/** The maximising index of `values[offset .. offset + n)`, ties broken uniformly at random by the key. */
export function argmaxRandom(values: ArrayLike<number>, offset: number, n: number, k: Key): number {
  let best = -Infinity
  let count = 0
  let choice = 0
  const u = uniform(k, [n]).data
  // Reservoir sampling over the maximisers: one pass, every maximiser equally likely.
  for (let a = 0; a < n; a++) {
    const v = values[offset + a] ?? -Infinity
    if (v > best) {
      best = v
      count = 1
      choice = a
    } else if (v === best) {
      count += 1
      if ((u[a] ?? 0) * count < 1) choice = a
    }
  }
  return choice
}

/**
 * The value of row `s` under an epsilon-greedy policy: `(1 - epsilon) max_a Q(s, a) + epsilon mean_a Q(s, a)` (the
 * expectation does not depend on how ties are broken).
 */
export function epsilonGreedyValue(
  Q: Float64Array,
  s: number,
  nA: number,
  epsilon: number,
  legal?: readonly number[],
): number {
  if (legal !== undefined) {
    if (legal.length === 0) return 0
    let sum = 0
    for (const a of legal) sum += Q[s * nA + a] ?? 0
    return (1 - epsilon) * maxAmong(Q, s, nA, legal) + (epsilon * sum) / legal.length
  }
  let total = 0
  for (let a = 0; a < nA; a++) total += Q[s * nA + a] ?? 0
  return (1 - epsilon) * maxOf(row(Q, s, nA)) + (epsilon * total) / nA
}

/** The largest `Q(s, a)` over the legal actions `a` of a row (0 when none is legal: nothing to bootstrap from). */
export function maxAmong(Q: ArrayLike<number>, s: number, nA: number, legal: readonly number[]): number {
  let best = -Infinity
  for (const a of legal) best = Math.max(best, Q[s * nA + a] ?? -Infinity)
  return legal.length === 0 ? 0 : best
}

/** The maximising legal action of a row, ties broken uniformly at random by the key. */
export function argmaxAmong(Q: ArrayLike<number>, s: number, nA: number, legal: readonly number[], k: Key): number {
  if (legal.length === 0) throw new OmaiError('value', `no legal action in state ${s}`)
  const top = maxAmong(Q, s, nA, legal)
  const tied = legal.filter((a) => (Q[s * nA + a] ?? -Infinity) === top)
  return tied[randomIndex(k, tied.length)] ?? 0
}

/**
 * Epsilon-greedy action of row `s`: uniform with probability epsilon, else a greedy action (random ties). With `legal`
 * the exploration and the greedy choice stay among those actions.
 */
export function epsilonGreedyRow(
  Q: ArrayLike<number>,
  s: number,
  nA: number,
  epsilon: number,
  k: Key,
  legal?: readonly number[],
): number {
  if (legal !== undefined) {
    if (explores(epsilon, k)) {
      if (legal.length === 0) throw new OmaiError('value', `no legal action in state ${s}`)
      return legal[randomIndex(foldIn(k, 1), legal.length)] ?? 0
    }
    return argmaxAmong(Q, s, nA, legal, foldIn(k, 2))
  }
  if (explores(epsilon, k)) return randomIndex(foldIn(k, 1), nA)
  return argmaxRandom(Q, s * nA, nA, foldIn(k, 2))
}

/** A copy of a table with one entry replaced. */
export function withEntry(table: Float64Array, index: number, value: number): Float64Array {
  const out = table.slice()
  out[index] = value
  return out
}

/**
 * The tables one update changes, `Q` and the visit counts: the state's own arrays until the first write, then copies that
 * every later write of the same update changes in place, so an update of fifty writes (a planning loop) copies each table
 * once and one that writes nothing hands the state's own tables back. The state an update returns holds these arrays and
 * nothing changes them after it, and the state it started from is never written to.
 */
export interface WorkingTables {
  Q: Float64Array
  visits: Float64Array
  /** Whether `Q` and `visits` are this update's own copies already. */
  owned: boolean
}

/** The working tables of an update of a state: its own tables, copied by the first write (see {@link writeTables}). */
export function workingTables(state: { readonly Q: Float64Array; readonly visits: Float64Array }): WorkingTables {
  return { Q: state.Q, visits: state.visits, owned: false }
}

/** Take this update's own copies of the working tables (the first write of the update; later calls do nothing). */
export function writeTables(tables: WorkingTables): void {
  if (tables.owned) return
  tables.Q = tables.Q.slice()
  tables.visits = tables.visits.slice()
  tables.owned = true
}

/** A copy of a flat table of an agent's state as a float64 tensor of this shape. */
export function tableTensor(table: Float64Array, ...shape: number[]): Tensor<'float64'> {
  return fromStorage(table.slice(), shape, 'float64')
}

/** A copy of a table of counts as an int32 tensor of this shape. */
export function countTensor(table: ArrayLike<number>, ...shape: number[]): Tensor<'int32'> {
  return fromStorage(Int32Array.from(table), shape, 'int32')
}

/** A table filled with a value. */
export function filled(n: number, value: number): Float64Array {
  return new Float64Array(n).fill(value)
}

export { nested, row }
