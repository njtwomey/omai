/**
 * Structured variational message passing: the mean-field factorisation of variational message passing with some Gaussian
 * variables kept together. A group of scalar Gaussian variables has one joint Gaussian belief instead of one belief per
 * variable, so the correlation between them survives the variational step (Saul and Jordan 1996, structured mean field; Winn and
 * Bishop 2005 for the messages). The groups are given as lists of variable names or found in the graph (the variables that
 * a `gaussian-joint` factor ties together). Each sweep sends the ordinary variational messages to every variable outside a
 * group, then updates each group at once: the joint information form of a group is the sum, over the factors that read its
 * variables, of the expected log factor under the beliefs of everything outside the group. The expected log of a factor that
 * reads several variables of one group is a quadratic in them, and its coefficients are read from the operator's own
 * variational rule by probing it (the message to a port is affine in the means of the other ports of the group, with slope
 * minus the cross precision), so any Gaussian operator that is quadratic in its group ports works, with no extra rule.
 * A factor that couples two variables of a group may read nothing else that is random outside the group: the message it would
 * send there needs the covariance of the two, which the mean-field rule of an operator does not take.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  decodeState,
  type Observation,
  type RealSteps,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../../trace/index.ts'
import { ParameterError } from '../core/errors.ts'
import type { CompiledGraph } from '../core/graph.ts'
import type { Arg, Eta } from '../core/types.ts'
import { argsOf, refreshDefined } from '../engine/_arguments.ts'
import { beliefOf } from '../engine/cavity.ts'
import { operatorMessage } from '../engine/dispatch.ts'
import type { CustomOrder, MpState } from '../engine/index.ts'
import { klqpProjection } from '../engine/projections.ts'
import { messagePassingAlgorithm, messagePassingChannels } from '../engine/run.ts'
import { zeroArray } from '../numerics/_arrays.ts'
import { spd } from '../numerics/_dense.ts'
import type { EdgeMessage, NonConvergence } from './alpha.ts'
import { type MessagePassingOptions, messagePassingSettings, vmpDefaults } from './named.ts'

/** The joint belief of one group: its variables and the information form `h`, `lambda` (row-major) of their joint Gaussian. */
export interface GroupBelief {
  readonly variables: readonly string[]
  /** The information vector: `lambda` times the mean. */
  readonly h: readonly number[]
  /** The precision matrix, row-major. */
  readonly lambda: readonly number[]
}

/** The state of {@link structuredVmpAlgorithm}: the engine's state (the messages carry the marginal of each group variable) and the joint belief of every group. */
export interface StructuredState extends MpState {
  readonly joint: readonly GroupBelief[]
}

/** The knobs of {@link structuredVmpAlgorithm}: those of variational message passing, minus the schedule, and the groups. */
export interface StructuredVmpOptions extends Omit<MessagePassingOptions, 'schedule' | 'order' | 'initial'> {
  /**
   * The groups of variables updated jointly, as lists of variable names of the graph (scalar Gaussian variables that are neither
   * observed nor defined), or `'joint'` (the default) for the blocks of variables that a `gaussian-joint` factor ties together
   * ({@link gaussianBlocks}). An empty list is plain variational message passing.
   */
  readonly groups?: readonly (readonly string[])[] | 'joint'
}

const portName = (g: CompiledGraph, f: CompiledGraph['factors'][number], k: number): string =>
  g.variables[f.ports[k]?.variable ?? -1]?.name ?? `port ${k}`

/** What one factor does to one group: the ports whose variable is in the group, and the index of each port's variable in the group. */
interface FactorUse {
  readonly factor: number
  readonly ports: readonly number[]
  readonly local: readonly number[]
}

interface GroupPlan {
  readonly names: readonly string[]
  readonly variables: readonly number[]
  readonly uses: readonly FactorUse[]
}

/**
 * The blocks of scalar Gaussian variables that `gaussian-joint` factors tie together: the connected components, over those
 * factors, of the variables that are neither observed nor defined. Each block has two or more variables.
 *
 * @param g - The compiled graph.
 * @returns The names of the variables of each block, in the graph's order.
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, gaussianBlocks } from 'omai-engine/message-passing'
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'a', family: { kind: 'gaussian' } }, { name: 'b', family: { kind: 'gaussian' } }, { name: 'c', family: { kind: 'gaussian' } }],
 *     factors: [{ operator: 'gaussian-joint', args: ['a', 'b'], params: { h: [0, 0], J: [2, -1, -1, 2] } }, { operator: 'prior', args: ['c'], params: { eta: [0, 1] } }],
 *   },
 *   defaultOperators(),
 * )
 * gaussianBlocks(g) // => [['a', 'b']]
 * ```
 */
export function gaussianBlocks(g: CompiledGraph): string[][] {
  const parent = g.variables.map((_, i) => i)
  const find = (i: number): number => {
    let r = i
    while (parent[r] !== r) r = parent[r] as number
    return r
  }
  const free = (i: number): boolean => {
    const v = g.variables[i] as CompiledGraph['variables'][number]
    return v.family.kind === 'gaussian' && v.observed === undefined && v.definer === undefined
  }
  const linked = new Set<number>()
  for (const f of g.factors) {
    if (f.operator.name !== 'gaussian-joint') continue
    const vs = f.ports.flatMap((p) => (p.variable !== undefined && p.edge >= 0 && free(p.variable) ? [p.variable] : []))
    for (const v of vs) linked.add(v)
    for (let k = 1; k < vs.length; k++) parent[find(vs[k] as number)] = find(vs[0] as number)
  }
  const blocks = new Map<number, string[]>()
  for (const i of [...linked].sort((a, b) => a - b)) {
    const r = find(i)
    blocks.set(r, [...(blocks.get(r) ?? []), (g.variables[i] as CompiledGraph['variables'][number]).name])
  }
  return [...blocks.values()].filter((b) => b.length >= 2)
}

function planOf(g: CompiledGraph, groups: readonly (readonly string[])[]): GroupPlan[] {
  const owner = new Map<number, number>()
  const plans: GroupPlan[] = groups.map((names, gi) => {
    const variables = names.map((name) => {
      const i = g.index.get(name)
      const v = i === undefined ? undefined : g.variables[i]
      if (i === undefined || v === undefined)
        throw new ParameterError(`structured vmp: the group names the unknown variable ${name}`)
      if (v.family.kind !== 'gaussian')
        throw new ParameterError(
          `structured vmp: ${name} is a ${v.family.kind} variable; a group takes scalar Gaussian variables`,
        )
      if (v.observed !== undefined)
        throw new ParameterError(`structured vmp: ${name} is observed, so it has no belief to group`)
      if (v.definer !== undefined)
        throw new ParameterError(
          `structured vmp: ${name} is defined by a deterministic factor, so it cannot be grouped`,
        )
      if (owner.has(i)) throw new ParameterError(`structured vmp: ${name} is in two groups`)
      owner.set(i, gi)
      return i
    })
    if (variables.length < 2) throw new ParameterError('structured vmp: a group needs two or more variables')
    return { names, variables, uses: [] }
  })
  // The factors that read a group's variables, and the rule that a factor tying two variables of one group reads nothing random outside it.
  const uses: FactorUse[][] = plans.map(() => [])
  for (const f of g.factors) {
    const byGroup = new Map<number, { ports: number[]; local: number[] }>()
    const random = f.ports.flatMap((p, k) => (p.edge >= 0 ? [k] : []))
    f.ports.forEach((p, k) => {
      const gi = p.variable === undefined || p.edge < 0 ? undefined : owner.get(p.variable)
      if (gi === undefined) return
      const entry = byGroup.get(gi) ?? { ports: [], local: [] }
      entry.ports.push(k)
      entry.local.push((plans[gi] as GroupPlan).variables.indexOf(p.variable as number))
      byGroup.set(gi, entry)
    })
    for (const [gi, e] of byGroup) {
      if (e.ports.length > 1) {
        const outside = random.filter((k) => !e.ports.includes(k))
        if (outside.length > 0)
          throw new ParameterError(
            `structured vmp: the factor ${f.id} (${f.operator.name}) ties ${e.ports.length} variables of one group and also reads ${outside.map((k) => portName(g, f, k)).join(', ')} outside it: its message there needs the covariance of the group's variables, which the mean-field rule does not take`,
          )
        if (f.operator.defines !== undefined)
          throw new ParameterError(
            `structured vmp: the factor ${f.id} (${f.operator.name}) defines a variable and ties variables of one group`,
          )
      }
      if (f.operator.vmp === undefined)
        throw new ParameterError(
          `structured vmp: the operator ${f.operator.name} of ${f.id} has no variational message rule`,
        )
      uses[gi]?.push({ factor: f.index, ports: e.ports, local: e.local })
    }
  }
  return plans.map((p, gi) => ({ ...p, uses: uses[gi] as FactorUse[] }))
}

/** The Gaussian argument of mean `m` and precision one: what a probed port is shown. */
const probed = (a: Arg, mean: number): Arg => ({ ...a, eta: [mean, 1], value: undefined })

const near = (a: number, b: number, scale: number): boolean => Math.abs(a - b) <= 1e-8 * (1 + scale)

/** The information form of a group from the factors that read it, under the current beliefs of everything else. */
function groupForm(
  g: CompiledGraph,
  messages: readonly (readonly number[])[],
  plan: GroupPlan,
): { readonly h: number[]; readonly lambda: number[] } {
  const m = plan.variables.length
  const h = zeroArray(m)
  const lambda = zeroArray(m * m)
  for (const use of plan.uses) {
    const f = g.factors[use.factor] as CompiledGraph['factors'][number]
    const base = argsOf(g, messages, use.factor, klqpProjection)
    if (use.ports.length === 1) {
      const p = operatorMessage(f, klqpProjection, use.ports[0] as number, base)
      if (p.kind !== 'message') continue
      const i = use.local[0] as number
      h[i] = (h[i] ?? 0) + (p.eta[0] ?? 0)
      lambda[i * m + i] = (lambda[i * m + i] ?? 0) + (p.eta[1] ?? 0)
      continue
    }
    // The cross precisions of the factor: the message to port a, with the other group ports at mean b, is affine in b.
    const at = (to: number, means: ReadonlyMap<number, number>): Eta | undefined => {
      const args = base.map((a, q) => (means.has(q) ? probed(a, means.get(q) as number) : a))
      const p = operatorMessage(f, klqpProjection, to, args)
      return p.kind === 'message' ? p.eta : undefined
    }
    const zero = new Map(use.ports.map((q) => [q, 0] as const))
    const own = use.ports.map((to, a) => ({ to, a, local: use.local[a] as number }))
    const cross = zeroArray(use.ports.length * use.ports.length)
    let complete = true
    for (const { to, a } of own) {
      const m0 = at(to, zero)
      if (m0 === undefined) {
        complete = false
        break
      }
      for (const { to: other, a: b } of own) {
        if (other === to) continue
        const m1 = at(to, new Map([...zero, [other, 1]]))
        const m2 = at(to, new Map([...zero, [other, 2]]))
        if (m1 === undefined || m2 === undefined) {
          complete = false
          break
        }
        const scale = Math.abs(m0[0] ?? 0) + Math.abs(m1[0] ?? 0) + Math.abs(m2[0] ?? 0)
        if (
          !near((m2[0] ?? 0) - 2 * (m1[0] ?? 0) + (m0[0] ?? 0), 0, scale) ||
          !near(m1[1] ?? 0, m0[1] ?? 0, Math.abs(m0[1] ?? 0))
        )
          throw new OmaiError(
            'value',
            `structured vmp: the message of ${f.id} (${f.operator.name}) to ${portName(g, f, to)} is not affine in the mean of another variable of its group, so the factor is not quadratic in them`,
          )
        cross[a * use.ports.length + b] = -((m1[0] ?? 0) - (m0[0] ?? 0))
      }
      if (!complete) break
      const i = use.local[a] as number
      h[i] = (h[i] ?? 0) + (m0[0] ?? 0)
      lambda[i * m + i] = (lambda[i * m + i] ?? 0) + (m0[1] ?? 0)
    }
    if (!complete) continue
    for (let a = 0; a < use.ports.length; a++)
      for (let b = 0; b < use.ports.length; b++) {
        if (a === b) continue
        const ab = cross[a * use.ports.length + b] ?? 0
        const ba = cross[b * use.ports.length + a] ?? 0
        if (!near(ab, ba, Math.abs(ab) + Math.abs(ba)))
          throw new OmaiError(
            'value',
            `structured vmp: the cross precision of ${f.id} (${f.operator.name}) is not symmetric (${ab} against ${ba})`,
          )
        const i = use.local[a] as number
        const j = use.local[b] as number
        lambda[i * m + j] = (lambda[i * m + j] ?? 0) + ab
      }
  }
  return { h, lambda }
}

/** The marginal of each group variable as a message on its first edge, and flat on the others, so the belief the engine reads is the marginal. */
function showMarginals(
  g: CompiledGraph,
  plan: GroupPlan,
  messages: (readonly number[])[],
  mean: ArrayLike<number>,
  variance: ArrayLike<number>,
): void {
  plan.variables.forEach((vi, i) => {
    const v = g.variables[vi] as CompiledGraph['variables'][number]
    const var_ = variance[i] as number
    v.edges.forEach((e, k) => {
      messages[e] = k === 0 ? [(mean[i] as number) / var_, 1 / var_] : v.family.flat
    })
  })
}

/** What {@link structuredVmpAlgorithm} writes. */
export interface StructuredVmpChannels {
  readonly change: RealSteps
  readonly sweeps: RealSteps
  readonly updates: CountSteps
  readonly improper: CountSteps
  readonly skipped: CountSteps
  readonly damped: CountSteps
  readonly reset: CountSteps
  readonly unresolved: CountSteps
  readonly repairs: Stepped<readonly Json[]>
  readonly restarts: RealSteps
  readonly message: Stepped<readonly EdgeMessage[]>
  readonly marginals: Stepped<readonly Json[]>
  readonly verdict: Stepped<readonly NonConvergence[]>
}

/**
 * The channels of {@link structuredVmpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { structuredVmpChannels } from 'omai-engine/message-passing/algorithms'
 * Object.keys(structuredVmpChannels).length // => 13
 * ```
 */
export const structuredVmpChannels: ChannelTable<StructuredVmpChannels> = {
  change: stepChannels.real('the largest change of a belief over the last completed sweep', 'lower'),
  sweeps: stepChannels.real('completed sweeps'),
  updates: stepChannels.integer('messages sent so far'),
  improper: stepChannels.integer('updates that would have made a belief improper, or failed'),
  skipped: stepChannels.integer('updates dropped by the improper policy'),
  damped: stepChannels.integer('updates shortened until the belief stayed proper'),
  reset: stepChannels.integer('messages reset to flat'),
  unresolved: stepChannels.integer(
    'updates of the last completed sweep that could not be computed (those messages were not recomputed)',
  ),
  repairs: messagePassingChannels.repairs,
  restarts: stepChannels.real('automatic restarts from the start messages with a stronger damping'),
  message: stepChannel(
    'a message from a factor to a variable (ids: the factor id and the variable name)',
    valueTypes.record({
      factor: valueTypes.integer(),
      variable: valueTypes.text(),
      operator: valueTypes.text(),
      eta: valueTypes.list(valueTypes.real()),
    }),
  ),
  marginals: stepChannel('the current marginal of every variable, by variable id', valueTypes.json()),
  verdict: stepChannel(
    'why a run that has ended did not converge (stalled, degenerate, diverged, completed)',
    valueTypes.record({ status: valueTypes.text(), reason: valueTypes.text() }),
  ),
}

/**
 * Variational message passing with groups of Gaussian variables updated jointly (structured mean field): the correlation inside
 * a group is kept, and the groups stay independent of one another and of every variable outside them. With the groups
 * `'joint'` (the default) the blocks of a `gaussian-joint` factor are the groups. On a correlated bivariate Gaussian, mean-field
 * message passing has the right means and standard deviations that are `sqrt(1 - rho^2)` of the true ones; with the two
 * variables in one group the covariance is exact. Each sweep sends the variational messages to the variables outside the
 * groups in factor order, then updates each group from its factors' expected logs ({@link StructuredState.joint}). There is
 * no lower bound on the tape: the expected log of an operator assumes independent ports, which is not so inside a group.
 *
 * @param g - The compiled graph.
 * @param options - The groups and the knobs of variational message passing (damping, improper policy, tolerance, sweep cap).
 * @returns The algorithm; its state is the engine's, with the joint belief of each group.
 * @throws ParameterError for a group with an unknown, observed, defined or non-Gaussian variable, a variable in two groups, a factor that ties two variables of a group and reads a random variable outside it, or an operator with no variational rule; OmaiError at run time when a factor is not quadratic in its group ports.
 * @concept variational-message-passing
 * @index algorithm Structured variational message passing: Gaussian groups updated jointly, keeping their correlation.
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, structuredMarginals, structuredVmpAlgorithm } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A Gaussian of unit variances and correlation 0.8: the precision is 1 / 0.36 times [1, -0.8; -0.8, 1].
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'a', family: { kind: 'gaussian' } }, { name: 'b', family: { kind: 'gaussian' } }],
 *     factors: [{ operator: 'gaussian-joint', args: ['a', 'b'], params: { h: [0, 0], J: [25 / 9, -20 / 9, -20 / 9, 25 / 9] } }],
 *   },
 *   defaultOperators(),
 * )
 * const r = runAlgorithm(structuredVmpAlgorithm(g), { maxSteps: 20 })
 * structuredMarginals(r.state)[0]?.covariance.map((v) => v.toFixed(3)) // => ['1.000', '0.800', '0.800', '1.000']
 * ```
 */
export function structuredVmpAlgorithm(
  g: CompiledGraph,
  options: StructuredVmpOptions = {},
): Algorithm<StructuredState, keyof StructuredVmpChannels> {
  const { groups = 'joint', ...rest } = options
  const found = groups === 'joint' ? gaussianBlocks(g) : groups
  const plans = planOf(g, found)
  const inGroup = new Set(plans.flatMap((p) => p.variables))
  const settings = messagePassingSettings(klqpProjection, vmpDefaults, rest)
  // The ordinary messages: every edge of a variable outside the groups, in factor order, one sweep per call.
  const order: CustomOrder = g.factors.flatMap((f) =>
    f.ports.flatMap((p, k): [number, number][] =>
      p.edge >= 0 && !inGroup.has(p.variable as number) ? [[f.index, k]] : [],
    ),
  )
  const { snapshot: _snapshot, ...base } = messagePassingAlgorithm(g, { ...settings, schedule: 'serial' })
  const pass =
    order.length === 0 ? undefined : messagePassingAlgorithm(g, { ...settings, schedule: 'custom', order, restarts: 0 })
  const marginalsOfGroups = (messages: readonly (readonly number[])[]): number[][] =>
    plans.flatMap((p) => p.variables.map((vi) => [...beliefOf(g, messages, vi)]))
  const beliefs = (messages: readonly (readonly number[])[]): number[][] =>
    g.variables.map((_, i) => [...beliefOf(g, messages, i)])
  const empty: readonly GroupBelief[] = plans.map((p) => ({
    variables: p.names,
    h: zeroArray(p.variables.length),
    lambda: zeroArray(p.variables.length ** 2),
  }))

  const updateGroups = (
    state: MpState,
    joint: readonly GroupBelief[],
  ): { messages: number[][]; joint: GroupBelief[]; moved: number } => {
    const messages = state.messages.map((m) => [...m])
    const before = marginalsOfGroups(messages)
    const next: GroupBelief[] = []
    plans.forEach((plan, gi) => {
      const form = groupForm(g, messages, plan)
      const m = plan.variables.length
      const factored = spd(form.lambda, m)
      if (factored === undefined) {
        next.push(joint[gi] as GroupBelief)
        return
      }
      const covariance = factored.inverse()
      const mean = factored.solve(form.h)
      const variance = zeroArray(m)
      for (let i = 0; i < m; i++) variance[i] = covariance[i * m + i] ?? 0
      showMarginals(g, plan, messages, mean, variance)
      refreshDefined(
        g,
        klqpProjection,
        messages,
        plan.variables.flatMap((vi) => (g.variables[vi] as CompiledGraph['variables'][number]).edges),
      )
      next.push({ variables: plan.names, h: form.h, lambda: form.lambda })
    })
    const after = marginalsOfGroups(messages)
    let moved = 0
    let k = 0
    for (const plan of plans)
      for (const vi of plan.variables) {
        const family = (g.variables[vi] as CompiledGraph['variables'][number]).family
        const b = before[k] as number[]
        const a = after[k] as number[]
        if (family.isProper(a))
          moved = Math.max(moved, family.isProper(b) ? family.change(b, a) : Number.POSITIVE_INFINITY)
        k++
      }
    return { messages, joint: next, moved }
  }

  // The joint blocks have no bound of their own, so the run neither declares nor records one.
  const { elbo: _declared, ...declared } = base.schema?.metrics ?? {}

  return {
    ...base,
    schema: channels({ ...base.schema, metrics: declared }),
    name: 'structured-vmp',
    config: { ...(base.config as Record<string, Json>), groups: found.map((p) => [...p]) } as Json,
    init: (key) => ({ ...base.init(key), joint: empty }),
    step: (s, ctx) => {
      const ran: MpState =
        pass === undefined ? { ...s, sweeps: s.sweeps + 1, updates: s.updates, unresolved: 0 } : pass.step(s, ctx)
      const { messages, joint, moved } = updateGroups(ran, s.joint)
      return {
        ...ran,
        messages,
        joint,
        start: beliefs(messages),
        change: Math.max(Number.isFinite(ran.change) ? ran.change : 0, moved),
      }
    },
    done: (s, t) => base.done?.(s, t),
    observe: (s, t): Observation => {
      const o = base.observe?.(s, t) as Observation
      const { elbo: _bound, ...metrics } = o.metrics ?? {}
      return { ...o, metrics }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (json) => ({
      ...(decodeState(base, json) as MpState),
      joint: (stateFromJson(json) as unknown as StructuredState).joint,
    }),
  }
}

/**
 * The joint Gaussian belief of every group at a state: its variables, mean vector and covariance matrix (row-major).
 *
 * @param state - A state of {@link structuredVmpAlgorithm}.
 * @returns One entry per group (empty for a group with no proper belief yet).
 * @concept variational-message-passing
 * @example
 * ```ts
 * import { compileGraph, defaultOperators, structuredMarginals, structuredVmpAlgorithm } from 'omai-engine/message-passing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const g = compileGraph(
 *   {
 *     variables: [{ name: 'a', family: { kind: 'gaussian' } }, { name: 'b', family: { kind: 'gaussian' } }],
 *     factors: [{ operator: 'gaussian-joint', args: ['a', 'b'], params: { h: [2, 1], J: [2, 0, 0, 1] } }],
 *   },
 *   defaultOperators(),
 * )
 * const r = runAlgorithm(structuredVmpAlgorithm(g), { maxSteps: 20 })
 * structuredMarginals(r.state)[0]?.mean // => [1, 1]
 * ```
 */
export function structuredMarginals(
  state: StructuredState,
): { readonly variables: readonly string[]; readonly mean: number[]; readonly covariance: number[] }[] {
  return state.joint.flatMap((b) => {
    const m = b.variables.length
    const factored = spd(b.lambda, m)
    return factored === undefined
      ? []
      : [{ variables: b.variables, mean: [...factored.solve(b.h)], covariance: [...factored.inverse()] }]
  })
}
