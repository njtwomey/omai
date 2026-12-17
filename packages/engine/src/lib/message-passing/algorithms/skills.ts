/**
 * TrueSkill through time (Dangauthier, Herbrich, Minka and Graepel 2007; Landfried and Mocskos's TrueSkill Through Time):
 * the skills of players drift between the periods in which they play, and the whole history of matches is one factor
 * graph solved by expectation propagation. Each player has one skill per period it plays in, with a Gaussian prior at
 * its first period and a Gaussian drift of variance gamma^2 times the time elapsed to the next; each match adds a
 * performance per player (the skill plus noise of variance beta^2), a team performance (their sum), the difference of
 * consecutive teams in the order of finishing, and the comparison of that difference with the draw margin (a win, or a
 * draw inside it). The operators are the engine's (`gaussian`, `sum`, `difference`, `greater-than`,
 * `is-between`), and the schedule is TrueSkill Through Time's: a forward pass through the periods (each match updated
 * in full, so the first pass is TrueSkill's filtering) and a backward pass that carries what later matches say back to
 * earlier skills, repeated until no belief moves. A run can be stepped one match (or one drift) at a time, so the sweeps
 * can be watched converging.
 */

import { OmaiError } from '../../base/index.ts'
import { ndtri } from '../../numerics/special/index.ts'
import { item } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunStatus,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TraceTarget,
  traceTarget,
} from '../../trace/index.ts'
import { type CompiledGraph, compileGraph } from '../core/graph.ts'
import { gaussianPrior } from '../core/priors.ts'
import type { FactorSpec, VariableSpec } from '../core/types.ts'
import { beliefOf } from '../engine/cavity.ts'
import type { CustomOrder } from '../engine/schedules.ts'
import type { MpState } from '../engine/state.ts'
import { defaultOperators } from '../operators/registry.ts'
import { epAlgorithm } from './named.ts'

/** A match: teams of players (by index), their scores and when it was played. */
export interface SkillMatch {
  /** The teams, each a player or a list of players. */
  readonly teams: readonly (number | readonly number[])[]
  /** One score per team, higher better, equal scores a draw (default: the teams in the order they finished). */
  readonly scores?: readonly number[]
  /** When the match was played (default its index); the matches of one time share their players' skills. */
  readonly time?: number
}

/** A Gaussian belief about a skill. */
export interface SkillGaussian {
  readonly mean: number
  readonly sd: number
}

/** Options of TrueSkill through time (the defaults are those of the TrueSkill Through Time packages). */
export interface SkillHistoryOptions {
  /** The number of players (default one more than the largest index in the matches). */
  readonly players?: number
  /** The prior of every player's first skill, or one per player (default N(0, 6^2)). */
  readonly prior?: SkillGaussian | readonly SkillGaussian[]
  /** The standard deviation of a performance around the skill (default 1). */
  readonly beta?: number
  /** The standard deviation of the drift of a skill per unit of time (default 0.03). */
  readonly gamma?: number
  /** The probability of a draw between equal teams, which sets the draw margin (default 0: no draws). */
  readonly drawProbability?: number
  /** Stop when no belief moves by more than this over a sweep (default 1e-6). */
  readonly tol?: number
  /** The most sweeps, each a forward and a backward pass (default 100). */
  readonly maxSweeps?: number
}

/** The skill of a player in one period: the period's time and the variable of the factor graph. */
export interface SkillSlot {
  readonly player: number
  readonly time: number
  readonly variable: string
}

/** A step of the schedule: the factors of one match, or the prior or drift of one player's skill. */
export interface SkillBlock {
  readonly kind: 'match' | 'link'
  /** The match (for a match block), else -1. */
  readonly match: number
  /** The player (for a link block), else -1. */
  readonly player: number
  readonly time: number
  /** The factors, by index in the graph. */
  readonly factors: readonly number[]
}

/** The factor graph of a history of matches, with its skills and its schedule. */
export interface SkillHistoryGraph {
  readonly graph: CompiledGraph
  /** Every skill variable, in the order of the periods. */
  readonly skills: readonly SkillSlot[]
  /** The blocks of one sweep in order: the forward pass, then the backward pass. */
  readonly blocks: readonly SkillBlock[]
  /** How many of the blocks belong to the forward pass. */
  readonly forward: number
  /** The engine's custom order of a sweep, and the block each of its entries belongs to. */
  readonly order: CustomOrder
  readonly blockOf: readonly number[]
}

function teamOf(t: number | readonly number[]): readonly number[] {
  return typeof t === 'number' ? [t] : t
}

/**
 * The factor graph of a history of matches under TrueSkill through time, with the skills it estimates and the schedule
 * of a sweep (see the module summary). Matches are grouped into periods by time; a player who plays in several periods
 * has a skill in each, joined by drifts of variance gamma^2 times the time elapsed (with gamma = 0 one skill serves all
 * periods).
 *
 * @param matches - The matches.
 * @param options - Players, priors, beta, gamma and the draw probability.
 * @returns The compiled graph, its skills, the blocks of a sweep and the engine's order.
 * @throws OmaiError with code `value` for a match with fewer than two teams, an empty team, a player outside the
 *   range, scores of the wrong length, a draw when the draw probability is 0, or a parameter out of range.
 * @concept expectation-propagation
 * @example
 * ```ts
 * import { trueskillThroughTimeGraph } from 'omai-engine/message-passing'
 * const h = trueskillThroughTimeGraph([{ teams: [0, 1] }, { teams: [1, 2] }])
 * h.skills.map((s) => [s.player, s.time]) // => [[0, 0], [1, 0], [1, 1], [2, 1]]
 * ```
 */
export function trueskillThroughTimeGraph(
  matches: readonly SkillMatch[],
  options: SkillHistoryOptions = {},
): SkillHistoryGraph {
  const beta = options.beta ?? 1
  const gamma = options.gamma ?? 0.03
  const drawProbability = options.drawProbability ?? 0
  if (!(beta > 0)) throw new OmaiError('value', 'trueskillThroughTime: beta must be positive')
  if (!(gamma >= 0)) throw new OmaiError('value', 'trueskillThroughTime: gamma must not be negative')
  if (!(drawProbability >= 0 && drawProbability < 1))
    throw new OmaiError('value', 'trueskillThroughTime: the draw probability must lie in [0, 1)')
  const largest = matches.reduce((m, x) => Math.max(m, ...x.teams.flatMap((t) => [...teamOf(t)])), -1)
  const players = options.players ?? largest + 1
  const priorOf = (p: number): SkillGaussian => {
    const given = options.prior
    if (given === undefined) return { mean: 0, sd: 6 }
    if ('mean' in given) return given as SkillGaussian
    const own = (given as readonly SkillGaussian[])[p]
    if (own === undefined) throw new OmaiError('value', `trueskillThroughTime: no prior for player ${p}`)
    return own
  }
  for (const [m, x] of matches.entries()) {
    if (x.teams.length < 2) throw new OmaiError('value', `trueskillThroughTime: match ${m} has fewer than two teams`)
    for (const t of x.teams) {
      const team = teamOf(t)
      if (team.length === 0) throw new OmaiError('value', `trueskillThroughTime: match ${m} has an empty team`)
      for (const p of team)
        if (!(Number.isInteger(p) && p >= 0 && p < players))
          throw new OmaiError('value', `trueskillThroughTime: match ${m} names player ${p} of ${players}`)
    }
    if (x.scores !== undefined && x.scores.length !== x.teams.length)
      throw new OmaiError('value', `trueskillThroughTime: match ${m} needs one score per team`)
  }
  // Periods in order of time; the matches of a period in the order given.
  const timeOf = (m: number): number => matches[m]?.time ?? m
  const order = matches.map((_, m) => m).sort((a, b) => timeOf(a) - timeOf(b) || a - b)
  const periods: number[][] = []
  for (const m of order) {
    const last = periods.at(-1)
    if (last !== undefined && timeOf(last[0] as number) === timeOf(m)) last.push(m)
    else periods.push([m])
  }

  const variables: VariableSpec[] = []
  const factors: FactorSpec[] = []
  const skills: SkillSlot[] = []
  const blocks: SkillBlock[] = []
  const add = (f: FactorSpec): number => factors.push(f) - 1
  const gaussian = (name: string): void => {
    variables.push({ name, family: { kind: 'gaussian' } })
  }
  const current = new Map<number, { variable: string; time: number }>()
  const perfPrecision = 1 / (beta * beta)
  for (const period of periods) {
    const time = timeOf(period[0] as number)
    const here = [...new Set(period.flatMap((m) => (matches[m] as SkillMatch).teams.flatMap((t) => [...teamOf(t)])))]
    const skillOf = new Map<number, string>()
    for (const p of here) {
      const before = current.get(p)
      if (before !== undefined && gamma === 0) {
        skillOf.set(p, before.variable)
        continue
      }
      const variable = `skill[${p}]@${time}`
      gaussian(variable)
      skills.push({ player: p, time, variable })
      skillOf.set(p, variable)
      const prior = priorOf(p)
      const link =
        before === undefined
          ? add(gaussianPrior(variable, prior.mean, prior.sd * prior.sd))
          : add({
              operator: 'gaussian',
              args: [variable, before.variable],
              params: { precision: 1 / (gamma * gamma * (time - before.time)) },
              name: 'drift',
            })
      blocks.push({ kind: 'link', match: -1, player: p, time, factors: [link] })
      current.set(p, { variable, time })
    }
    for (const m of period) {
      const match = matches[m] as SkillMatch
      const teams = match.teams.map(teamOf)
      const scores = match.scores ?? teams.map((_, i) => teams.length - i)
      const perf: number[] = []
      const sums: number[] = []
      const diffs: number[] = []
      const outcomes: number[] = []
      const teamVariable = teams.map((team, j) => {
        const members = team.map((p, k) => {
          const name = `perf[${p}]#${m}.${j}.${k}`
          gaussian(name)
          perf.push(
            add({ operator: 'gaussian', args: [name, skillOf.get(p) as string], params: { precision: perfPrecision } }),
          )
          return name
        })
        if (members.length === 1) return members[0] as string
        const name = `team#${m}.${j}`
        gaussian(name)
        sums.push(add({ operator: 'sum', args: [name, ...members], params: { n: members.length } }))
        return name
      })
      // Teams by score, best first (ties in the order given), and each consecutive pair compared.
      const ranked = teams.map((_, j) => j).sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0) || a - b)
      for (let e = 0; e + 1 < ranked.length; e++) {
        const [a, b] = [ranked[e] as number, ranked[e + 1] as number]
        const draw = scores[a] === scores[b]
        if (draw && drawProbability === 0)
          throw new OmaiError('value', `trueskillThroughTime: match ${m} has a draw but the draw probability is 0`)
        const spread = Math.sqrt((teams[a]?.length ?? 0) + (teams[b]?.length ?? 0)) * beta
        const margin = drawProbability === 0 ? 0 : item(ndtri(0.5 + drawProbability / 2)) * spread
        const name = `diff#${m}.${e}`
        gaussian(name)
        diffs.push(add({ operator: 'difference', args: [name, teamVariable[a] as string, teamVariable[b] as string] }))
        outcomes.push(
          add(
            draw
              ? { operator: 'is-between', args: [{ const: 1 }, name], params: { lower: -margin, upper: margin } }
              : { operator: 'greater-than', args: [{ const: 1 }, name], params: { threshold: margin } },
          ),
        )
      }
      // A match is updated in full: out to the outcome and back to the skills.
      const out = [...perf, ...sums, ...diffs]
      blocks.push({ kind: 'match', match: m, player: -1, time, factors: [...out, ...outcomes, ...[...out].reverse()] })
    }
  }
  // The backward pass: the periods last to first, each period's matches last to first and then its priors and drifts (the
  // blocks of each period found in one pass over the forward ones).
  const blocksAt = new Map<number, SkillBlock[]>()
  for (const b of blocks) {
    const mine = blocksAt.get(b.time)
    if (mine === undefined) blocksAt.set(b.time, [b])
    else mine.push(b)
  }
  const backward = [...periods].reverse().flatMap((period) => {
    const mine = blocksAt.get(timeOf(period[0] as number)) ?? []
    return [...mine.filter((b) => b.kind === 'match').reverse(), ...mine.filter((b) => b.kind === 'link')]
  })
  const forward = blocks.length
  const sweep = [...blocks, ...backward]
  // The engine's order: each block's factors, a factor just sent dropped where the next block starts with it.
  const entries: [number, number][] = []
  for (const [b, block] of sweep.entries())
    for (const f of block.factors) if (entries.at(-1)?.[0] !== f) entries.push([f, b])
  const graph = compileGraph({ variables, factors }, defaultOperators())
  return {
    graph,
    skills,
    blocks: sweep,
    forward,
    order: entries.map(([f]) => [f, null] as const),
    blockOf: entries.map(([, b]) => b),
  }
}

/** A skill as the run currently believes it. */
export interface SkillEstimate extends SkillGaussian {
  readonly player: number
  readonly time: number
}

/** A state of {@link trueskillThroughTimeAlgorithm}. */
export interface SkillHistoryState {
  /** The engine's state: the message on every edge. */
  readonly mp: MpState
  /** Completed sweeps (a forward and a backward pass each). */
  readonly sweep: number
  /** The block of the sweep just updated (-1 before the first), and the pass it belongs to. */
  readonly position: number
  readonly direction: 'forward' | 'backward' | undefined
  /** The match just updated (-1 for a prior or drift, or before the first step), or the player whose link was. */
  readonly match: number
  readonly player: number
  /** Every skill as believed now, in the order of the periods (the graph's `skills`). */
  readonly skills: readonly SkillEstimate[]
  /** The largest change of a belief over the last completed sweep. */
  readonly change: number
  readonly converged: boolean
}

/** The belief of the `k`-th skill of the graph under the messages of a state. */
function estimateOf(h: SkillHistoryGraph, mp: MpState, k: number): SkillEstimate {
  const g = h.graph
  const s = h.skills[k] as SkillSlot
  const i = g.index.get(s.variable) as number
  const summary = (g.variables[i] as CompiledGraph['variables'][number]).family.summary(beliefOf(g, mp.messages, i))
  return {
    player: s.player,
    time: s.time,
    mean: summary['mean'] as number,
    sd: Math.sqrt(summary['variance'] as number),
  }
}

/** Every skill's belief under the messages of a state. */
function estimates(h: SkillHistoryGraph, mp: MpState): SkillEstimate[] {
  return h.skills.map((_, k) => estimateOf(h, mp, k))
}

/** What {@link trueskillThroughTimeAlgorithm} writes. */
export interface SkillHistoryChannels {
  readonly change: RealSteps
  readonly sweep: CountSteps
  readonly match: CountSteps
}

/**
 * The channels of {@link trueskillThroughTimeAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { skillHistoryChannels } from 'omai-engine/message-passing'
 * Object.keys(skillHistoryChannels) // => ['change', 'sweep', 'match']
 * ```
 */
export const skillHistoryChannels: ChannelTable<SkillHistoryChannels> = {
  change: stepChannels.real('the largest change of a belief over the last completed sweep', 'lower'),
  sweep: stepChannels.integer('completed sweeps (a forward and a backward pass each)'),
  match: stepChannels.integer('the match just updated (-1 for a prior or a drift)'),
}

/**
 * TrueSkill through time as an `Algorithm` that updates one block of the schedule per step: a match (its
 * performances, teams, differences and outcomes, out and back) or the prior or drift of one player's skill, through a
 * forward pass over the periods and a backward pass, sweep after sweep until no belief moves by more than `tol`. It is
 * the engine's expectation propagation (`epAlgorithm` with a custom order, one factor per inner step) on the graph of
 * {@link trueskillThroughTimeGraph}; the state carries every skill's current mean and standard deviation, the block,
 * match and sweep, so a player can show the first forward pass (TrueSkill's own estimates, each from the matches
 * before it) turning into the smoothed estimates of the whole history.
 *
 * @param matches - The matches.
 * @param options - Players, priors, beta, gamma, draw probability, tolerance and the sweep cap.
 * @returns The algorithm, with the graph it runs on.
 * @throws OmaiError with code `value` as {@link trueskillThroughTimeGraph}.
 * @concept expectation-propagation
 * @reference Dangauthier, Herbrich, Minka and Graepel (2007), TrueSkill through time: revisiting the history of chess,
 *   NeurIPS; Landfried and Mocskos (2025), TrueSkill Through Time: reliable initial skill estimates and historical
 *   comparability with Julia, Python and R (the `trueskillthroughtime` package).
 * @index algorithm TrueSkill through time: drifting skills over a match history by EP, one match per step.
 * @example
 * ```ts
 * import { trueskillThroughTimeAlgorithm } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const matches = [{ teams: [0, 1] }, { teams: [1, 2] }, { teams: [2, 0] }]
 * const alg = trueskillThroughTimeAlgorithm(matches, { gamma: 0 })
 * const { state } = runAlgorithm(alg, { maxSteps: 1000 })
 * state.converged // => true
 * state.skills.map((s) => s.sd.toFixed(3)) // => ['2.395', '2.395', '2.395']
 * ```
 */
export function trueskillThroughTimeAlgorithm(
  matches: readonly SkillMatch[],
  options: SkillHistoryOptions = {},
): Algorithm<SkillHistoryState, keyof SkillHistoryChannels> & { readonly history: SkillHistoryGraph } {
  const history = trueskillThroughTimeGraph(matches, options)
  const g = history.graph
  // Widened: each step runs the engine with the context of this run.
  const inner: Algorithm<MpState> = epAlgorithm(g, {
    schedule: 'custom',
    order: history.order,
    granularity: 'factor',
    tol: options.tol ?? 1e-6,
    maxSweeps: options.maxSweeps ?? 100,
  })
  // The skill each variable of the graph is, by variable index: a step recomputes only the skills whose messages it sent.
  const skillAt = new Map<number, number>()
  for (const [k, s] of history.skills.entries()) skillAt.set(g.index.get(s.variable) as number, k)
  // The verdict of each engine state a step made, so that `done` reads it instead of judging the same state again.
  const verdicts = new WeakMap<MpState, RunStatus | undefined>()
  const stateOf = (
    mp: MpState,
    position: number,
    status: RunStatus | undefined,
    skills: readonly SkillEstimate[],
  ): SkillHistoryState => {
    const block = position < 0 ? undefined : history.blocks[position]
    return {
      mp,
      sweep: mp.sweeps,
      position,
      direction: block === undefined ? undefined : position < history.forward ? 'forward' : 'backward',
      match: block?.match ?? -1,
      player: block?.player ?? -1,
      skills,
      change: mp.change,
      converged: status === 'converged',
    }
  }
  return {
    name: 'trueskill-through-time',
    config: {
      matches: matches.length,
      skills: history.skills.length,
      beta: options.beta ?? 1,
      gamma: options.gamma ?? 0.03,
      drawProbability: options.drawProbability ?? 0,
      tol: options.tol ?? 1e-6,
    },
    history,
    schema: channels({
      metrics: {
        change: {
          description: 'the largest change of a belief over the last completed sweep',
          direction: 'lower',
          quantity: 'change',
        },
        sweep: { description: 'completed sweeps (a forward and a backward pass each)' },
        match: { description: 'the match just updated (-1 for a prior or a drift)' },
      },
    }),
    init: (key) => {
      const mp = inner.init(key)
      return stateOf(mp, -1, undefined, estimates(history, mp))
    },
    step: (s, ctx) => {
      const block = history.blockOf[s.mp.cursor] as number
      let mp = s.mp
      // The skills whose messages the block sent (all of them after a restart, which sets every message back to its start).
      const moved = new Set<number>()
      let restarted = false
      do {
        const before = mp.restarts
        mp = inner.step(mp, ctx)
        if (mp.restarts !== before) restarted = true
        for (const e of mp.sent) {
          const k = skillAt.get((g.edges[e] as CompiledGraph['edges'][number]).variable)
          if (k !== undefined) moved.add(k)
        }
      } while (mp.cursor !== 0 && history.blockOf[mp.cursor] === block)
      let skills: readonly SkillEstimate[]
      if (restarted) skills = estimates(history, mp)
      else {
        const next = s.skills.slice()
        for (const k of moved) next[k] = estimateOf(history, mp, k)
        skills = next
      }
      const status = inner.done?.(mp, ctx.t + 1)
      verdicts.set(mp, status)
      return stateOf(mp, block, status, skills)
    },
    done: (s, t) => (verdicts.has(s.mp) ? verdicts.get(s.mp) : inner.done?.(s.mp, t)),
    reason: (s, t, status) => inner.reason?.(s.mp, t, status),
    observe: (s): ObservationOf<SkillHistoryChannels> => ({
      metrics: { sweep: s.sweep, match: s.match, ...(Number.isFinite(s.change) ? { change: s.change } : {}) },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as SkillHistoryState,
  }
}

/** The outcome of {@link trueskillThroughTime}. */
export interface SkillHistory {
  /** Every skill, in the order of the periods. */
  readonly skills: readonly SkillEstimate[]
  /** Each player's skills in time order (the learning curves). */
  readonly curves: readonly (readonly SkillEstimate[])[]
  /** Sweeps run, and how the run ended. */
  readonly sweeps: number
  readonly status: RunStatus
}

/**
 * Fit TrueSkill through time to a history of matches: expectation propagation on the graph of
 * {@link trueskillThroughTimeGraph} with the forward and backward passes of its schedule, a whole sweep per step,
 * until no belief moves by more than `tol`. Returns every skill and each player's learning curve.
 *
 * @param matches - The matches.
 * @param options - Players, priors, beta, gamma, draw probability, tolerance and the sweep cap, and where to trace the
 *   run (`tracer`, `policy`, `parent`).
 * @returns The skills, the learning curves, the sweeps and the status.
 * @throws OmaiError with code `value` as {@link trueskillThroughTimeGraph}.
 * @concept expectation-propagation
 * @reference Dangauthier, Herbrich, Minka and Graepel (2007), TrueSkill through time, NeurIPS.
 * @example
 * ```ts
 * import { trueskillThroughTime } from 'omai-engine/message-passing'
 * const h = trueskillThroughTime([{ teams: [0, 1] }, { teams: [0, 1] }, { teams: [0, 1] }])
 * h.status // => 'converged'
 * h.curves[0]?.map((s) => s.mean > 0) // => [true, true, true]
 * ```
 */
export function trueskillThroughTime(
  matches: readonly SkillMatch[],
  options: SkillHistoryOptions & TraceTarget = {},
): SkillHistory {
  const history = trueskillThroughTimeGraph(matches, options)
  const maxSweeps = options.maxSweeps ?? 100
  const alg = epAlgorithm(history.graph, {
    schedule: 'custom',
    order: history.order,
    granularity: 'sweep',
    tol: options.tol ?? 1e-6,
    maxSweeps,
  })
  const r = runAlgorithm(alg, { maxSteps: maxSweeps + 1, ...traceTarget(options) })
  const skills = estimates(history, r.state)
  const players = skills.reduce((m, s) => Math.max(m, s.player + 1), options.players ?? 0)
  // Each player's skills in the order of the periods, in one pass.
  const curves: SkillEstimate[][] = Array.from({ length: players }, () => [])
  for (const s of skills) curves[s.player]?.push(s)
  return { skills, curves, sweeps: r.state.sweeps, status: r.status }
}
