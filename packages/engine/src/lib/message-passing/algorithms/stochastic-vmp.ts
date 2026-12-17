/**
 * Stochastic natural-gradient variational inference over a compiled factor graph (Hoffman, Blei, Wang and Paisley 2013, joined to
 * the variational message passing of Winn and Bishop 2005). The variables of the graph are split into global ones (shared by every
 * row of the data: the means, rates and mixing weights) and local ones (one set per row: a group effect, a topic assignment). The
 * local variables of a row are updated exactly by the variational message rules of their factors given the global beliefs, for
 * a minibatch of rows. The global variables take a stochastic natural-gradient step: for a conjugate-exponential model the belief
 * of a global variable is a natural parameter, the sum of the messages of its factors, and the messages of the rows of the minibatch,
 * scaled by N / B, are an unbiased estimate of the sum over all N rows, so `lambda <- (1 - rho) lambda + rho (prior messages + N / B
 * row messages)` is the natural-gradient step on the ELBO with the Robbins-Monro rate `rho_t = (t + tau)^(-kappa)`. With the whole data
 * as the batch, a rate of one and one local sweep a step is one sweep of batch variational message passing; with rows
 * sampled, the global beliefs converge to the batch fixed point. The rows are the connected components of the graph once the global
 * variables are taken out, so the model needs no plate language: whatever the compiler expanded.
 */

import type { Json } from '../../base/index.ts'
import { foldIn, type Key, normal, permutation } from '../../random/index.ts'
import { mul, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  toleranceStop,
  valueTypes,
} from '../../trace/index.ts'
import { ParameterError } from '../core/errors.ts'
import type { CompiledGraph } from '../core/graph.ts'
import type { Eta } from '../core/types.ts'
import { advancerOf } from '../engine/_advance.ts'
import { refreshDefined } from '../engine/_arguments.ts'
import { lostData } from '../engine/_restart.ts'
import { propose } from '../engine/_update.ts'
import { beliefOf, marginalsOf } from '../engine/cavity.ts'
import { evidenceOf } from '../engine/evidence.ts'
import { klqpProjection } from '../engine/projections.ts'
import { messagePassingAlgorithm } from '../engine/run.ts'
import type { InitialMessage, MpState } from '../engine/state.ts'
import { messagePassingSettings, vmpDefaults } from './named.ts'

/** How the global beliefs move toward the minibatch estimate of their target. */
export type SviGraphSchedule = 'robbins-monro' | 'constant' | 'unit'

/** The knobs of {@link stochasticVmpAlgorithm}. */
export interface StochasticVmpOptions {
  /** The names of the global variables of the graph (see {@link partitionGraph}). */
  readonly globals: readonly string[]
  /**
   * The globals given are all of them (default false): a defined variable among them follows its inputs, and no other defined variable is
   * taken for a global because its inputs are. A compiler that knows which site each variable belongs to says so.
   */
  readonly complete?: boolean
  /** Rows per step; 0 (default) or the number of rows is the whole data. */
  readonly batch?: number
  /** The delay `tau` of the rate `(t + tau)^(-kappa)` (default 1: the first rate is one). */
  readonly tau?: number
  /** The forgetting exponent `kappa` (default 0.7; 0.5 < kappa <= 1 for the Robbins-Monro conditions). */
  readonly kappa?: number
  /** `robbins-monro` (default): `(t + tau)^(-kappa)`; `constant`: `1 / tau`; `unit`: one, so a step moves to the minibatch target (CAVI on the whole data). */
  readonly schedule?: SviGraphSchedule
  /** Sweeps of the local messages of the rows of the batch per step (default 5; one local update is exact for a row whose variables do not interact). */
  readonly localSweeps?: number
  /** The full-data bound is evaluated every this many steps, from a local pass over every row (default 10; 0: never). */
  readonly elboEvery?: number
  /** Messages to start from instead of the flat ones (see {@link randomLocalStart}: the random start of the discrete local variables). */
  readonly initial?: readonly InitialMessage[]
  /** Stop `converged` when no global belief moves more than this in a step (default 0: never; meaningful with the whole data as the batch). */
  readonly tol?: number
}

/** The rows and the globals of a graph: the split the algorithm runs on. */
export interface GraphPartition {
  /** The global variables (by index in the graph): those given, then the variables defined by them alone. */
  readonly globals: readonly number[]
  /** Of those, the ones defined as a function of global variables alone: they follow their inputs, they are not stepped. */
  readonly derived: readonly number[]
  /**
   * The rows: the connected components of the local variables, each with its variables and the factors that read them, and, after them,
   * every data factor that reads no local variable (an observation of the globals) as a row of its own with no variable.
   */
  readonly rows: readonly { readonly variables: readonly number[]; readonly factors: readonly number[] }[]
  /** The factors that read no local variable (the priors and the links among globals). */
  readonly globalFactors: readonly number[]
  /** The row of each factor (`-1` for a global factor). */
  readonly rowOf: readonly number[]
}

/**
 * The split of a graph into global variables and rows: given the names of the global variables, every other variable that is
 * neither observed nor a function of globals alone is local, and the rows are the connected components of the local variables
 * (two local variables are connected when a factor reads both). A factor that reads a local variable belongs to its row; a factor
 * that reads none but reads an observed variable is a row of its own (a model whose latents are all global has the observations as
 * its rows); a factor that reads neither is a global factor.
 *
 * @param g - The compiled graph.
 * @param globals - The names of the global variables.
 * @param options - `complete`: the names are all the global variables (a defined variable among them is allowed, and none is promoted).
 * @returns The partition.
 * @throws ParameterError for a name that is not a variable, an observed one, a defined one (unless `complete`) or a defined one with local inputs, or when there is no row.
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, partitionGraph } from 'omai-engine/message-passing'
 * const g = compileGraph(
 *   {
 *     variables: [
 *       { name: 'mu', family: { kind: 'gaussian' } }, { name: 'a', family: { kind: 'gaussian' } }, { name: 'b', family: { kind: 'gaussian' } },
 *       { name: 'ya', family: { kind: 'gaussian' }, observed: 1 }, { name: 'yb', family: { kind: 'gaussian' }, observed: 2 },
 *     ],
 *     factors: [
 *       { operator: 'prior', args: ['mu'], params: { eta: [0, 0.1] } },
 *       { operator: 'gaussian', args: ['a', 'mu'], params: { precision: 1 } }, { operator: 'gaussian', args: ['ya', 'a'], params: { precision: 4 } },
 *       { operator: 'gaussian', args: ['b', 'mu'], params: { precision: 1 } }, { operator: 'gaussian', args: ['yb', 'b'], params: { precision: 4 } },
 *     ],
 *   },
 *   defaultOperators(),
 * )
 * const p = partitionGraph(g, ['mu'])
 * [p.rows.length, p.globalFactors, p.rows.map((r) => r.factors)] // => [2, [0], [[1, 2], [3, 4]]]
 * ```
 */
export function partitionGraph(
  g: CompiledGraph,
  globals: readonly string[],
  options: { readonly complete?: boolean } = {},
): GraphPartition {
  const complete = options.complete === true
  const isGlobal = new Set<number>()
  const named: number[] = []
  for (const name of globals) {
    const i = g.index.get(name)
    const v = i === undefined ? undefined : g.variables[i]
    if (i === undefined || v === undefined)
      throw new ParameterError(`stochastic vmp: the global ${name} is not a variable of the graph`)
    if (v.observed !== undefined) throw new ParameterError(`stochastic vmp: the global ${name} is observed`)
    if (v.definer !== undefined && !complete)
      throw new ParameterError(
        `stochastic vmp: the global ${name} is defined by a deterministic factor, which makes it follow its inputs`,
      )
    isGlobal.add(i)
    named.push(i)
  }
  const free = (i: number): boolean => (g.variables[i] as CompiledGraph['variables'][number]).observed === undefined
  // A defined variable whose inputs are all global or observed follows them: it is global too, and is refreshed, not stepped.
  const derived: number[] = []
  if (complete) {
    // The caller named every global variable: a defined one among them must be a function of globals alone, and none is promoted.
    for (const i of named) {
      const v = g.variables[i] as CompiledGraph['variables'][number]
      if (v.definer === undefined) continue
      const f = g.factors[
        (g.edges[v.definer] as CompiledGraph['edges'][number]).factor
      ] as CompiledGraph['factors'][number]
      const stray = f.ports.filter(
        (p) => p.variable !== undefined && p.edge >= 0 && p.variable !== i && !isGlobal.has(p.variable),
      )
      if (stray.length > 0)
        throw new ParameterError(
          `stochastic vmp: the global ${v.name} is defined by ${f.id} from ${stray.map((p) => (g.variables[p.variable as number] as CompiledGraph['variables'][number]).name).join(', ')}, which are not global`,
        )
      derived.push(i)
    }
  }
  let grew = !complete
  while (grew) {
    grew = false
    for (const f of g.factors) {
      const k = f.operator.defines
      const out = k === undefined ? undefined : f.ports[k]
      if (k === undefined || out === undefined || out.edge < 0 || isGlobal.has(out.variable as number)) continue
      const inputs = f.ports.filter((p, q) => q !== k && p.variable !== undefined && p.edge >= 0)
      if (inputs.every((p) => isGlobal.has(p.variable as number))) {
        isGlobal.add(out.variable as number)
        derived.push(out.variable as number)
        grew = true
      }
    }
  }
  const locals = g.variables.flatMap((_, i) => (free(i) && !isGlobal.has(i) ? [i] : []))
  const parent = new Map(locals.map((i) => [i, i] as const))
  const find = (i: number): number => {
    let r = i
    while (parent.get(r) !== r) r = parent.get(r) as number
    return r
  }
  const localPorts = (f: CompiledGraph['factors'][number]): number[] =>
    f.ports.flatMap((p) => (p.variable !== undefined && p.edge >= 0 && parent.has(p.variable) ? [p.variable] : []))
  for (const f of g.factors) {
    const vs = localPorts(f)
    for (let k = 1; k < vs.length; k++) parent.set(find(vs[k] as number), find(vs[0] as number))
  }
  const rowIndex = new Map<number, number>()
  const rows: { variables: number[]; factors: number[] }[] = []
  for (const i of locals) {
    const r = find(i)
    if (!rowIndex.has(r)) {
      rowIndex.set(r, rows.length)
      rows.push({ variables: [], factors: [] })
    }
    rows[rowIndex.get(r) as number]?.variables.push(i)
  }
  const rowOf = g.factors.map(() => -1)
  const globalFactors: number[] = []
  for (const f of g.factors) {
    const vs = localPorts(f)
    // A factor that reads no local variable but reads an observed one is a data factor: a row of its own (the observations of a model
    // whose latents are all global are the rows a minibatch takes). One that reads neither is a prior or a link among globals.
    if (vs.length === 0 && f.ports.some((p) => p.variable !== undefined && p.value !== undefined)) {
      rowOf[f.index] = rows.length
      rows.push({ variables: [], factors: [f.index] })
    } else if (vs.length === 0) globalFactors.push(f.index)
    else {
      const r = rowIndex.get(find(vs[0] as number)) as number
      rowOf[f.index] = r
      rows[r]?.factors.push(f.index)
    }
  }
  if (rows.length === 0)
    throw new ParameterError(
      'stochastic vmp: there is no local variable and no data factor, so there are no rows to sample',
    )
  return { globals: [...isGlobal].sort((a, b) => a - b), derived, rows, globalFactors, rowOf }
}

/** The state of {@link stochasticVmpAlgorithm}: the engine's (the messages carry each global variable's belief on its first edge), the step, the rate, the last bound and the rows of the last batch. */
export interface StochasticVmpState extends MpState {
  /** Steps taken. */
  readonly t: number
  /** The rate of the last step. */
  readonly rate: number
  /** The last full-data bound (NaN before the first evaluation). */
  readonly elbo: number
  /** The rows of the last minibatch. */
  readonly batch: readonly number[]
}

/**
 * The step size of a step: `(t + tau)^(-kappa)` for `robbins-monro`, `1 / tau` for `constant` and one for `unit`.
 *
 * @param schedule - The schedule.
 * @param t - The step (from 0).
 * @param tau - The delay.
 * @param kappa - The forgetting exponent.
 * @returns The rate.
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { sviGraphRate } from 'omai-engine/message-passing'
 * [sviGraphRate('robbins-monro', 0, 1, 0.5), sviGraphRate('robbins-monro', 3, 1, 0.5), sviGraphRate('constant', 9, 4, 0.7), sviGraphRate('unit', 9, 4, 0.7)] // => [1, 0.5, 0.25, 1]
 * ```
 */
export function sviGraphRate(schedule: SviGraphSchedule, t: number, tau: number, kappa: number): number {
  if (schedule === 'unit') return 1
  if (schedule === 'constant') return Math.min(1, 1 / tau)
  return Math.min(1, (t + tau) ** -kappa)
}

const copyOf = (messages: readonly (readonly number[])[]): number[][] => messages.map((m) => [...m])

/** The belief of a global variable as a message on its first edge and nothing on the others. */
function carry(g: CompiledGraph, messages: number[][], variable: number, belief: Eta): void {
  const v = g.variables[variable] as CompiledGraph['variables'][number]
  v.edges.forEach((e, k) => {
    messages[e] = k === 0 ? [...belief] : [...v.family.flat]
  })
}

/** What {@link stochasticVmpAlgorithm} writes. */
export interface StochasticVmpChannels {
  readonly rate: RealSteps
  readonly change: RealSteps
  readonly elbo: RealSteps
  readonly rows: CountSteps
  readonly skipped: RealSteps
  readonly marginals: Stepped<readonly Json[]>
}

/**
 * The channels of {@link stochasticVmpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { stochasticVmpChannels } from 'omai-engine/message-passing/algorithms'
 * Object.keys(stochasticVmpChannels) // => ['rate', 'change', 'elbo', 'rows', 'skipped', 'marginals']
 * ```
 */
export const stochasticVmpChannels: ChannelTable<StochasticVmpChannels> = {
  rate: stepChannels.real('the rate of the natural-gradient step'),
  change: stepChannels.real('the largest change of a global belief over the step', 'lower'),
  elbo: stepChannels.real('the full-data bound, from a local pass over every row (every elboEvery steps)', 'higher'),
  rows: stepChannels.integer('rows in the minibatch'),
  skipped: stepChannels.real(
    'global updates dropped because they could not be computed or would make a belief improper',
  ),
  marginals: stepChannel('the current marginal of every variable, by variable id', valueTypes.json()),
}

/**
 * Stochastic natural-gradient variational inference over a compiled factor graph: variational message passing in which the
 * rows of a minibatch update their local variables and the global variables take a natural-gradient step of rate
 * `(t + tau)^(-kappa)` toward the prior messages plus `N / B` times the messages of the rows. Its fixed point is that of batch
 * variational message passing; with `batch` the whole data, `schedule: 'unit'` and one local sweep a step is exactly one sweep of
 * the batch algorithm in the order (the messages of the global factors, the local messages of every row, the messages to each
 * global variable in turn). The state is the engine's, so a run serialises and resumes; `stochasticVmpLocals` gives the local
 * beliefs of every row at a state, which a minibatch run only has for the rows it has visited.
 *
 * @param g - The compiled graph.
 * @param options - The global variables, the batch, the rate schedule, the local sweeps and the stopping tolerance.
 * @returns The algorithm.
 * @throws ParameterError for a bad partition (see {@link partitionGraph}), a batch that is not a count of rows, a rate outside its range, or a global variable that no global factor gives a belief to (a prior).
 * @concept variational-message-passing
 * @index algorithm Stochastic natural-gradient VI over a factor graph: minibatch rows, global rate steps.
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, marginalsOf, stochasticVmpAlgorithm } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A global mean mu with a prior N(0, 10), and four rows a_j ~ N(mu, 1) seen through y_j ~ N(a_j, 1 / 4).
 * const names = ['a', 'b', 'c', 'd']
 * const g = compileGraph(
 *   {
 *     variables: [
 *       { name: 'mu', family: { kind: 'gaussian' } },
 *       ...names.map((n) => ({ name: n, family: { kind: 'gaussian' as const } })),
 *       ...names.map((n, i) => ({ name: `y${n}`, family: { kind: 'gaussian' as const }, observed: i - 1.5 })),
 *     ],
 *     factors: [
 *       { operator: 'prior', args: ['mu'], params: { eta: [0, 0.1] } },
 *       ...names.flatMap((n) => [
 *         { operator: 'gaussian', args: [n, 'mu'], params: { precision: 1 } },
 *         { operator: 'gaussian', args: [`y${n}`, n], params: { precision: 4 } },
 *       ]),
 *     ],
 *   },
 *   defaultOperators(),
 * )
 * const r = runAlgorithm(stochasticVmpAlgorithm(g, { globals: ['mu'], batch: 2, localSweeps: 1, elboEvery: 0 }), { maxSteps: 2000, seed: 1 })
 * Math.abs(Number(marginalsOf(g, r.state).mu?.mean) - 0) < 0.15 // => true
 * ```
 */
export function stochasticVmpAlgorithm(
  g: CompiledGraph,
  options: StochasticVmpOptions,
): Algorithm<StochasticVmpState, keyof StochasticVmpChannels> {
  const partition = partitionGraph(g, options.globals, { complete: options.complete === true })
  const N = partition.rows.length
  const batchOption = options.batch ?? 0
  if (!Number.isInteger(batchOption) || batchOption < 0)
    throw new ParameterError(`stochastic vmp: the batch is a count of rows (0 for all), got ${batchOption}`)
  const B = batchOption === 0 || batchOption >= N ? N : batchOption
  const tau = options.tau ?? 1
  const kappa = options.kappa ?? 0.7
  const schedule = options.schedule ?? 'robbins-monro'
  const localSweeps = options.localSweeps ?? 5
  const elboEvery = options.elboEvery ?? 10
  const tol = options.tol ?? 0
  if (!(tau > 0)) throw new ParameterError(`stochastic vmp: tau is positive, got ${tau}`)
  if (!(kappa >= 0 && kappa <= 1)) throw new ParameterError(`stochastic vmp: kappa is in [0, 1], got ${kappa}`)
  if (!Number.isInteger(localSweeps) || localSweeps < 1)
    throw new ParameterError('stochastic vmp: localSweeps is a count of at least one')
  const globalSet = new Set(partition.globals)
  const derivedSet = new Set(partition.derived)
  const stepped = partition.globals.filter((i) => !derivedSet.has(i))
  // A global variable is given its starting belief by the global factors that read it: without any it has none.
  for (const i of stepped) {
    const v = g.variables[i] as CompiledGraph['variables'][number]
    const own = v.edges.filter((e) => partition.rowOf[(g.edges[e] as CompiledGraph['edges'][number]).factor] === -1)
    if (own.length === 0)
      throw new ParameterError(
        `stochastic vmp: the global variable ${v.name} has no factor of its own (a prior): its belief would start flat`,
      )
  }
  const settings = messagePassingSettings(
    klqpProjection,
    vmpDefaults,
    options.initial === undefined ? {} : { initial: options.initial },
  )
  const base = messagePassingAlgorithm(g, settings)
  const edgeOf = (f: number, q: number): number =>
    (g.factors[f] as CompiledGraph['factors'][number]).ports[q]?.edge ?? -1
  // The local edges of some rows, in factor order: what one local sweep sends.
  const localOrder = (rows: readonly number[]): [number, number][] => {
    const take = new Set(rows)
    return g.factors.flatMap((f) =>
      take.has(partition.rowOf[f.index] as number)
        ? f.ports.flatMap((p, q): [number, number][] =>
            p.edge >= 0 && !globalSet.has(p.variable as number) ? [[f.index, q]] : [],
          )
        : [],
    )
  }
  const localSweep = (state: MpState, rows: readonly number[]): MpState => {
    const order = localOrder(rows)
    if (order.length === 0) return state
    const edges = order.map(([f, q]) => edgeOf(f, q))
    return advancerOf(g, settings, { groups: [edges], size: edges.length }).advance(state)
  }
  const allRows = partition.rows.map((_, r) => r)
  const settle = (state: MpState, rows: readonly number[], sweeps: number): MpState => {
    let s = state
    for (let k = 0; k < sweeps; k++) s = localSweep(s, rows)
    return s
  }
  const globalOrder = partition.globalFactors.flatMap((f) =>
    (g.factors[f] as CompiledGraph['factors'][number]).ports.flatMap((p, q): number[] =>
      p.edge >= 0 && globalSet.has(p.variable as number) && !derivedSet.has(p.variable as number) ? [edgeOf(f, q)] : [],
    ),
  )

  // The target of a global variable: the messages of its global factors and of the rows `include` takes (scaled by `scale`), or nothing
  // when one of them could not be computed.
  const targetOf = (
    messages: readonly (readonly number[])[],
    i: number,
    include: (row: number) => boolean,
    scale: number,
  ): Eta | undefined => {
    const v = g.variables[i] as CompiledGraph['variables'][number]
    const family = v.family
    let target: Eta = family.flat
    for (const e of v.edges) {
      const edge = g.edges[e] as CompiledGraph['edges'][number]
      const row = partition.rowOf[edge.factor] as number
      if (row !== -1 && !include(row)) continue
      const p = propose(g, settings, messages, e)
      if (p.kind === 'blocked' || p.kind === 'failed') return undefined
      const m: Eta = p.kind === 'flat' ? family.flat : p.eta
      target = family.product(target, row === -1 || scale === 1 ? m : family.power(m, scale))
    }
    return target
  }

  const init = (key: Key): StochasticVmpState => {
    const s0 = base.init(key)
    let s: MpState = s0
    // The first belief of every global variable: the messages of the global factors, once, in factor order.
    if (globalOrder.length > 0)
      s = advancerOf(g, settings, { groups: [globalOrder], size: globalOrder.length }).advance(s0)
    const messages = copyOf(s.messages)
    for (const i of stepped) carry(g, messages, i, beliefOf(g, messages, i))
    // A start of the local variables is used first: the global beliefs are the messages of every row under it (the M step of EM from
    // the starting responsibilities), or the local start would be overwritten by the first local sweep from flat global beliefs.
    if ((options.initial?.length ?? 0) > 0)
      for (const i of stepped) {
        const family = (g.variables[i] as CompiledGraph['variables'][number]).family
        const target = targetOf(messages, i, () => true, 1)
        if (target !== undefined && family.isProper(target)) carry(g, messages, i, target)
      }
    refreshDefined(
      g,
      klqpProjection,
      messages,
      stepped.flatMap((i) => (g.variables[i] as CompiledGraph['variables'][number]).edges),
    )
    return {
      ...s,
      messages,
      start: g.variables.map((_, i) => [...beliefOf(g, messages, i)]),
      sweeps: 0,
      updates: 0,
      change: Number.POSITIVE_INFINITY,
      t: 0,
      rate: Number.NaN,
      elbo: Number.NaN,
      batch: [],
    }
  }

  const bound = (s: MpState): number => {
    const scratch = settle(s, allRows, localSweeps)
    return evidenceOf(g, { projection: klqpProjection }, scratch)
  }

  const step = (s: StochasticVmpState, ctx: { readonly t: number; readonly key: Key }): StochasticVmpState => {
    const rho = sviGraphRate(schedule, ctx.t, tau, kappa)
    const rows = B >= N ? allRows : [...toFlat(permutation(foldIn(ctx.key, 0), N)).slice(0, B)].sort((a, b) => a - b)
    const inBatch = new Set(rows)
    const scale = N / B
    // The local messages of the rows of the batch, given the global beliefs.
    const local = settle(s, rows, localSweeps)
    const messages = copyOf(local.messages)
    const counts: { events: number; skipped: number; damped: number; reset: number } = { ...local.improper }
    let change = 0
    let unresolved = 0
    for (const i of stepped) {
      const v = g.variables[i] as CompiledGraph['variables'][number]
      const family = v.family
      const target = targetOf(messages, i, (row) => inBatch.has(row), scale)
      const complete = target !== undefined
      const old = beliefOf(g, messages, i)
      if (!complete) {
        unresolved++
        counts.events++
        counts.skipped++
        continue
      }
      const next = rho === 1 ? target : family.product(family.power(old, 1 - rho), family.power(target as Eta, rho))
      if (!family.isProper(next) && family.isProper(old)) {
        counts.events++
        counts.skipped++
        unresolved++
        continue
      }
      carry(g, messages, i, next)
      if (family.isProper(old) && family.isProper(next)) change = Math.max(change, family.change(old, next))
      else if (!family.isProper(old)) change = Number.POSITIVE_INFINITY
    }
    refreshDefined(
      g,
      klqpProjection,
      messages,
      stepped.flatMap((i) => (g.variables[i] as CompiledGraph['variables'][number]).edges),
    )
    const next: MpState = {
      ...local,
      messages,
      improper: counts,
      start: g.variables.map((_, i) => [...beliefOf(g, messages, i)]),
      sweeps: s.sweeps + 1,
      updates: s.updates + rows.length,
      change,
      unresolved,
    }
    const t = s.t + 1
    const evaluated = elboEvery > 0 && (t === 1 || t % elboEvery === 0)
    return { ...next, t, rate: rho, elbo: evaluated ? bound(next) : s.elbo, batch: rows }
  }

  return {
    name: 'stochastic-vmp',
    config: { batch: B, tau, kappa, schedule, localSweeps, rows: N, globals: partition.globals.length } as Json,
    schema: channels({
      metrics: {
        rate: { description: stochasticVmpChannels.rate.description },
        change: {
          description: stochasticVmpChannels.change.description,
          direction: 'lower',
          quantity: 'change',
        },
        elbo: {
          description: stochasticVmpChannels.elbo.description,
          direction: 'higher',
          quantity: 'objective',
        },
        rows: { description: stochasticVmpChannels.rows.description },
        skipped: {
          description: stochasticVmpChannels.skipped.description,
        },
      },
      messages: { marginals: { description: stochasticVmpChannels.marginals.description } },
    }),
    init,
    step: (s, ctx) => step(s, ctx),
    done: (s) => {
      // A value that is not a number is never read, so the run would go on as if the row were not there.
      if (s.t > 0 && lostData(g)) return 'diverged'
      return tol > 0 && s.t > 0 && s.change < tol ? 'converged' : undefined
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'an observation or a constant of the graph is not a number'
      if (status !== 'converged') return undefined
      return toleranceStop('largest change of a global belief below tolerance', s.change, tol)
    },
    observe: (s): ObservationOf<StochasticVmpChannels> => ({
      metrics: {
        ...(Number.isFinite(s.rate) ? { rate: s.rate } : {}),
        ...(Number.isFinite(s.change) ? { change: s.change } : {}),
        ...(Number.isFinite(s.elbo) ? { elbo: s.elbo } : {}),
        rows: s.batch.length,
        skipped: s.improper.skipped,
      },
      messages: [{ kind: 'marginals', payload: marginalsOf(g, s) as Json }],
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as unknown as StochasticVmpState,
  }
}

/**
 * The state with the local messages of every row brought up to date for its global beliefs: `sweeps` local sweeps over all the rows,
 * on a copy. A minibatch run has local beliefs only for the rows it has visited and as of the step it visited them; the posterior
 * of the model reads this.
 *
 * @param g - The compiled graph.
 * @param globals - The names of the global variables (as given to {@link stochasticVmpAlgorithm}), or the partition ({@link partitionGraph}).
 * @param state - A state of the run.
 * @param sweeps - Local sweeps (default 10).
 * @returns The state with every row's local beliefs; the state itself when the graph has no local variable (every latent is
 *   global and the rows are observations of them), where there is nothing to settle.
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, marginalsOf, stochasticVmpAlgorithm, stochasticVmpLocals } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const g = compileGraph(
 *   {
 *     variables: [
 *       { name: 'mu', family: { kind: 'gaussian' } }, { name: 'a', family: { kind: 'gaussian' } }, { name: 'b', family: { kind: 'gaussian' } },
 *       { name: 'ya', family: { kind: 'gaussian' }, observed: 1 }, { name: 'yb', family: { kind: 'gaussian' }, observed: 3 },
 *     ],
 *     factors: [
 *       { operator: 'prior', args: ['mu'], params: { eta: [0, 1] } },
 *       { operator: 'gaussian', args: ['a', 'mu'], params: { precision: 1 } }, { operator: 'gaussian', args: ['ya', 'a'], params: { precision: 1 } },
 *       { operator: 'gaussian', args: ['b', 'mu'], params: { precision: 1 } }, { operator: 'gaussian', args: ['yb', 'b'], params: { precision: 1 } },
 *     ],
 *   },
 *   defaultOperators(),
 * )
 * const r = runAlgorithm(stochasticVmpAlgorithm(g, { globals: ['mu'], batch: 1, localSweeps: 1, elboEvery: 0 }), { maxSteps: 1, seed: 0 })
 * const done = stochasticVmpLocals(g, ['mu'], r.state)
 * Object.keys(marginalsOf(g, done)).filter((k) => marginalsOf(g, done)[k]?.improper !== true && !k.startsWith('y')).length // => 3
 * ```
 */
export function stochasticVmpLocals(
  g: CompiledGraph,
  globals: readonly string[] | GraphPartition,
  state: StochasticVmpState,
  sweeps = 10,
): StochasticVmpState {
  const partition = Array.isArray(globals)
    ? partitionGraph(g, globals as readonly string[])
    : (globals as GraphPartition)
  const globalSet = new Set(partition.globals)
  const settings = messagePassingSettings(klqpProjection, vmpDefaults, {})
  const order = g.factors.flatMap((f) =>
    f.ports.flatMap((p): number[] => (p.edge >= 0 && !globalSet.has(p.variable as number) ? [p.edge] : [])),
  )
  if (order.length === 0) return state
  let s: MpState = state
  for (let k = 0; k < sweeps; k++) s = advancerOf(g, settings, { groups: [order], size: order.length }).advance(s)
  return { ...state, messages: s.messages, start: s.start }
}

/**
 * A random start for the discrete local variables: a message of independent normal log weights on the last edge of each (the one
 * of the factor that reads its data, so it is the starting responsibility the first sweep sees), the usual way to break the symmetry
 * of a mixture or a topic model, where the flat start has every component alike. Pass the result as `initial` to
 * {@link stochasticVmpAlgorithm} or to `vmpAlgorithm`, which gives the batch run the same start.
 *
 * @param g - The compiled graph.
 * @param partition - The split of the graph ({@link partitionGraph}).
 * @param key - The key the log weights are drawn from.
 * @param scale - The standard deviation of the log weights (default 1).
 * @returns The start messages, none when no local variable is discrete.
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, partitionGraph, randomLocalStart } from 'omai-engine/message-passing'
 * import { key } from 'omai-engine/random'
 * const g = compileGraph(
 *   {
 *     variables: [
 *       { name: 'p', family: { kind: 'dirichlet', size: 2 } }, { name: 'z', family: { kind: 'discrete', size: 2 } },
 *       { name: 'y', family: { kind: 'discrete', size: 2 }, observed: 1 },
 *     ],
 *     factors: [
 *       { operator: 'prior', args: ['p'], params: { eta: [0, 0] } },
 *       { operator: 'discrete', args: ['z', 'p'] },
 *       { operator: 'table', args: ['y', 'z'], params: { states: [2, 2], values: [0.8, 0.2, 0.3, 0.7] } },
 *     ],
 *   },
 *   defaultOperators(),
 * )
 * randomLocalStart(g, partitionGraph(g, ['p']), key(0)).map((m) => [m.factor, m.port, m.eta.length]) // => [[2, 1, 2]]
 * ```
 */
export function randomLocalStart(
  g: CompiledGraph,
  partition: GraphPartition,
  key: Key,
  scale = 1,
): readonly InitialMessage[] {
  const out: InitialMessage[] = []
  const locals = partition.rows.flatMap((r) => r.variables)
  for (const [k, i] of locals.entries()) {
    const v = g.variables[i] as CompiledGraph['variables'][number]
    if (v.family.kind !== 'discrete' && v.family.kind !== 'bernoulli') continue
    const e = v.edges[v.edges.length - 1]
    if (e === undefined) continue
    const edge = g.edges[e] as CompiledGraph['edges'][number]
    out.push({
      factor: edge.factor,
      port: edge.port,
      eta: toFlat(mul(normal(foldIn(key, k), [v.family.size]), scale)),
    })
  }
  return out
}
