/**
 * Plate models, Bayes networks written as templates in plate notation (variables repeated over students, documents or
 * other objects, sharing their tables): construction and validation, grounding against a set of objects into an
 * ordinary network, grounding of observations, and maximum-likelihood fitting of the shared tables by pooling counts. A
 * variable may also depend on an aggregate of a variable that lives in more plates (the mean, mode or maximum of the
 * grades of a course, the number of students who failed, the noisy-OR of a set of causes): the grounding adds a
 * deterministic aggregate node per instance of the child, and the shared table is over the aggregate's value.
 */

import { OmaiError } from '../../base/index.ts'
import { mul, oneHot, pow, stack, sub, tensor, toFlat } from '../../tensor/index.ts'
import { topologicalOrder } from '../graphs.ts'
import { type BayesNet, type BayesNode, bayesNet } from './bayes-net.ts'

/** A template variable of a plate model: repeated once per element of each of its plates, with a shared CPT. */
export interface PlateVariable {
  readonly name: string
  readonly states: readonly string[]
  /** The plates the variable is indexed by. */
  readonly plates: readonly string[]
  /** Template parents; their plates must be among this variable's plates. */
  readonly parents: readonly string[]
  /**
   * The shared CPT over [...parents, ...aggregate values, node], row-major (the first parent slowest): the ordinary
   * parents first, then the value of each aggregate in the order of `aggregates`. Ignored (and may be empty) for a
   * variable with a `noisyOr` aggregate, whose table is derived.
   */
  readonly cpt: readonly number[]
  /**
   * Aggregates of variables in more plates than this one. For each instance of this variable the aggregate is taken over
   * the instances of the named variable that share this instance's plate elements.
   */
  readonly aggregates?: readonly PlateAggregate[]
}

/**
 * An aggregate parent of a plate variable. The aggregated variable's plates must include the child's; the group of an
 * instance is the aggregated variable's instances (those that exist in `relations`, when given) with the same elements
 * on the child's plates. The ground aggregate node is deterministic, `kind(node)[index]`, with a table of
 * `k^m` rows for a group of `m` instances of a `k`-state variable, so groups are meant to be small. An empty group gives
 * the first state (`mean`, `mode`, `max`) or zero (`count`).
 */
export type PlateAggregate =
  | {
      /** The nearest state to the mean of the group's numeric `values`. */
      readonly aggregate: 'mean' | 'max'
      readonly node: string
      /** A number for each state of `node` (default 0, 1, 2 ...). `max` is the state of the largest value. */
      readonly values?: readonly number[]
    }
  | {
      /** The most frequent state of the group (the lowest on a tie). */
      readonly aggregate: 'mode'
      readonly node: string
    }
  | {
      /** How many of the group are in `state` (default the last state), at most `cap` (default 3): states 0 .. cap. */
      readonly aggregate: 'count'
      readonly node: string
      readonly state?: string
      readonly cap?: number
    }
  | {
      /**
       * The child is a noisy-OR of the group: its second state is true if any active member (in state `active`, default
       * the last) fires, each independently with probability `strength`, or by the `leak`. The child must be binary and
       * have no other parents or aggregates; its table is derived and not fitted.
       */
      readonly aggregate: 'noisyOr'
      readonly node: string
      readonly strength: number
      readonly leak?: number
      readonly active?: string
    }

/** The names of an aggregate's states: those of the node, or 0..cap for a count. */
function aggregateStates(a: PlateAggregate, node: PlateVariable): readonly string[] {
  if (a.aggregate !== 'count') return node.states
  return Array.from({ length: (a.cap ?? 3) + 1 }, (_, i) => String(i))
}

const aggregateKey = (a: PlateAggregate): string => `${a.aggregate}(${a.node})`

/** The state index an aggregate takes for the given states (indices) of its group. */
function aggregateOutput(a: PlateAggregate, node: PlateVariable, group: readonly number[]): number {
  const k = node.states.length
  if (a.aggregate === 'count') {
    const target = a.state === undefined ? k - 1 : node.states.indexOf(a.state)
    return Math.min(a.cap ?? 3, group.filter((s) => s === target).length)
  }
  if (group.length === 0) return 0
  if (a.aggregate === 'mode') {
    const counts = Array.from({ length: k }, (_, s) => group.filter((g) => g === s).length)
    return counts.indexOf(Math.max(...counts))
  }
  if (a.aggregate === 'max' || a.aggregate === 'mean') {
    const values = a.values ?? node.states.map((_, i) => i)
    if (a.aggregate === 'max') {
      const best = Math.max(...group.map((s) => values[s] ?? 0))
      return group.find((s) => (values[s] ?? 0) === best) ?? 0
    }
    const mean = group.reduce((acc, s) => acc + (values[s] ?? 0), 0) / group.length
    const gaps = values.map((v) => Math.abs(v - mean))
    return gaps.indexOf(Math.min(...gaps))
  }
  throw new OmaiError('value', 'aggregateOutput: noisyOr is not a deterministic aggregate')
}

/** Every joint state of `m` variables of `k` states, the first slowest, as state indices. */
function jointStates(m: number, k: number): number[][] {
  let out: number[][] = [[]]
  for (let i = 0; i < m; i++) out = out.flatMap((t) => Array.from({ length: k }, (_, s) => [...t, s]))
  return out
}

const MAX_AGGREGATE_ROWS = 200_000

/**
 * A plate model (a template Bayes network in plate notation; Buntine 1994, Koller and Friedman chapter 6): template
 * variables indexed by plates (students, courses, documents ...) with CPTs shared by all their instances.
 *
 * @concept plate-models
 */
export interface PlateModel {
  readonly kind: 'plateModel'
  readonly plates: readonly string[]
  readonly variables: readonly PlateVariable[]
}

/**
 * Build and validate a plate model: parents must exist and sit in a subset of the child's plates, the template must be
 * acyclic, and CPT sizes must match.
 *
 * @param variables - The template variables.
 * @returns The model (variables in topological order, plates in first-use order).
 * @throws OmaiError with code `value` for unknown parents, parents outside the child's plates, cycles, or CPTs of
 * the wrong size.
 * @concept plate-models
 * @example
 * ```ts
 * import { plateModel } from 'omai-engine/pgm'
 * const m = plateModel([
 *   { name: 'skill', states: ['lo', 'hi'], plates: ['student'], parents: [], cpt: [0.5, 0.5] },
 *   { name: 'pass', states: ['no', 'yes'], plates: ['student', 'exam'], parents: ['skill'], cpt: [0.6, 0.4, 0.1, 0.9] },
 * ])
 * m.plates // => ['student', 'exam']
 * ```
 */
export function plateModel(variables: readonly PlateVariable[]): PlateModel {
  const byName = new Map(variables.map((v) => [v.name, v]))
  if (byName.size !== variables.length) throw new OmaiError('value', 'plateModel: variable names must be distinct')
  for (const v of variables) {
    for (const p of v.parents) {
      const parent = byName.get(p)
      if (parent === undefined) throw new OmaiError('value', `plateModel: ${v.name} has unknown parent ${p}`)
      for (const plate of parent.plates) {
        if (!v.plates.includes(plate))
          throw new OmaiError('value', `plateModel: parent ${p} is in plate ${plate}, which ${v.name} is not in`)
      }
    }
    const aggregates = v.aggregates ?? []
    const keys = new Set<string>()
    for (const a of aggregates) {
      const node = byName.get(a.node)
      if (node === undefined)
        throw new OmaiError('value', `plateModel: ${v.name} aggregates unknown variable ${a.node}`)
      for (const plate of v.plates)
        if (!node.plates.includes(plate))
          throw new OmaiError(
            'value',
            `plateModel: ${v.name} is in plate ${plate}, which the aggregated ${a.node} is not in`,
          )
      if (keys.has(aggregateKey(a)))
        throw new OmaiError('value', `plateModel: ${v.name} aggregates ${aggregateKey(a)} twice`)
      keys.add(aggregateKey(a))
      if (
        (a.aggregate === 'mean' || a.aggregate === 'max') &&
        a.values !== undefined &&
        a.values.length !== node.states.length
      )
        throw new OmaiError(
          'value',
          `plateModel: the values of ${aggregateKey(a)} need one number per state of ${a.node}`,
        )
      if (a.aggregate === 'count') {
        if (a.state !== undefined && !node.states.includes(a.state))
          throw new OmaiError('value', `plateModel: ${a.node} has no state ${a.state}`)
        if (!Number.isInteger(a.cap ?? 3) || (a.cap ?? 3) < 1)
          throw new OmaiError('value', 'plateModel: a count needs a cap of at least 1')
      }
      if (a.aggregate === 'noisyOr') {
        if (v.states.length !== 2 || v.parents.length > 0 || aggregates.length > 1)
          throw new OmaiError(
            'value',
            `plateModel: ${v.name} is a noisy-OR, so it must be binary with that aggregate as its only parent`,
          )
        if (!(a.strength >= 0 && a.strength <= 1) || !((a.leak ?? 0) >= 0 && (a.leak ?? 0) <= 1))
          throw new OmaiError('value', 'plateModel: noisy-OR strength and leak must be in [0, 1]')
        if (a.active !== undefined && !node.states.includes(a.active))
          throw new OmaiError('value', `plateModel: ${a.node} has no state ${a.active}`)
      }
    }
    if (aggregates.some((a) => a.aggregate === 'noisyOr')) continue
    const rows =
      v.parents.reduce((k, p) => k * (byName.get(p)?.states.length ?? 1), 1) *
      aggregates.reduce((k, a) => k * aggregateStates(a, byName.get(a.node) as PlateVariable).length, 1)
    if (v.cpt.length !== rows * v.states.length)
      throw new OmaiError('value', `plateModel: ${v.name} needs ${rows * v.states.length} CPT entries`)
  }
  let ordered: PlateVariable[]
  try {
    const dependencies = variables.map((v) => ({
      name: v.name,
      parents: [...v.parents, ...(v.aggregates ?? []).map((a) => a.node)],
    }))
    const order = topologicalOrder(dependencies).map((d) => d.name)
    ordered = order.map((name) => byName.get(name) as PlateVariable)
  } catch (e) {
    throw new OmaiError('value', `plateModel: ${(e as Error).message}`)
  }
  const plates = [...new Set(variables.flatMap((v) => v.plates))]
  return { kind: 'plateModel', plates, variables: ordered }
}

/**
 * The name of a ground instance of a template variable: `name[i1,i2]` with the indices in the variable's plate order
 * (just `name` for a variable in no plate).
 *
 * @param variable - The template variable.
 * @param index - The element of each plate.
 * @returns The ground name.
 * @example
 * ```ts
 * import { groundName } from 'omai-engine/pgm'
 * groundName({ name: 'grade', states: [], plates: ['student', 'course'], parents: [], cpt: [] }, { student: 'ann', course: 'cs1' }) // => 'grade[ann,cs1]'
 * ```
 */
export function groundName(variable: PlateVariable, index: Readonly<Record<string, string>>): string {
  if (variable.plates.length === 0) return variable.name
  return `${variable.name}[${variable.plates.map((p) => index[p] ?? '?').join(',')}]`
}

/** Options of {@link groundPlateModel}. */
export interface GroundingOptions {
  /**
   * For a variable whose plates form a relation, the index tuples that exist (in the variable's plate order), for
   * example which students took which courses; by default every combination exists.
   */
  readonly relations?: Readonly<Record<string, readonly (readonly string[])[]>>
}

/** Every index tuple of some plates. */
function product(
  plates: readonly string[],
  elements: Readonly<Record<string, readonly string[]>>,
): Record<string, string>[] {
  let out: Record<string, string>[] = [{}]
  for (const p of plates) {
    const es = elements[p]
    if (es === undefined) throw new OmaiError('value', `ground: no elements for plate ${p}`)
    out = out.flatMap((t) => es.map((e) => ({ ...t, [p]: e })))
  }
  return out
}

/** The instances' index tuples of a template variable: its relation when given, else every combination. */
function tuplesOf(
  v: PlateVariable,
  elements: Readonly<Record<string, readonly string[]>>,
  options: GroundingOptions,
): Record<string, string>[] {
  const relation = options.relations?.[v.name]
  if (relation === undefined) return product(v.plates, elements)
  return relation.map((t) => {
    if (t.length !== v.plates.length) throw new OmaiError('value', `ground: ${v.name} needs ${v.plates.length}-tuples`)
    return Object.fromEntries(v.plates.map((p, i) => [p, t[i] ?? '']))
  })
}

/** The key of an index on a variable's plates, for matching a child's instances with an aggregate's groups. */
const groupKey = (v: PlateVariable, index: Readonly<Record<string, string>>): string =>
  JSON.stringify(v.plates.map((p) => index[p] ?? '?'))

/** The instances of an aggregated variable by the elements of the child's plates they share. */
function groupsOf(
  child: PlateVariable,
  node: PlateVariable,
  elements: Readonly<Record<string, readonly string[]>>,
  options: GroundingOptions,
): Map<string, Record<string, string>[]> {
  const groups = new Map<string, Record<string, string>[]>()
  for (const t of tuplesOf(node, elements, options)) {
    const key = groupKey(child, t)
    groups.set(key, [...(groups.get(key) ?? []), t])
  }
  return groups
}

/**
 * Ground a plate model against a set of objects: one Bayes-network node per template variable and element of its
 * plates (or per tuple of a given relation), each sharing its template's CPT, with parents found by projecting the
 * child's index onto the parent's plates.
 *
 * @param model - The plate model.
 * @param elements - The elements of each plate.
 * @param options - Relations restricting which index tuples exist.
 * @returns The ground Bayes network.
 * @throws OmaiError with code `value` for plates without elements or relation tuples of the wrong length.
 * @concept plate-models
 * @example
 * ```ts
 * import { plateModel, groundPlateModel } from 'omai-engine/pgm'
 * const m = plateModel([
 *   { name: 'skill', states: ['lo', 'hi'], plates: ['student'], parents: [], cpt: [0.5, 0.5] },
 *   { name: 'pass', states: ['no', 'yes'], plates: ['student', 'exam'], parents: ['skill'], cpt: [0.6, 0.4, 0.1, 0.9] },
 * ])
 * groundPlateModel(m, { student: ['ann', 'bo'], exam: ['e1'] }).nodes.map((n) => n.name) // => ['skill[ann]', 'skill[bo]', 'pass[ann,e1]', 'pass[bo,e1]']
 *
 * // An aggregate parent: the exam's result depends on how many students passed it.
 * const r = plateModel([
 *   { name: 'pass', states: ['no', 'yes'], plates: ['student', 'exam'], parents: [], cpt: [0.4, 0.6] },
 *   { name: 'hard', states: ['no', 'yes'], plates: ['exam'], parents: [], cpt: [0.9, 0.1, 0.5, 0.5],
 *     aggregates: [{ aggregate: 'count', node: 'pass', state: 'yes', cap: 1 }] },
 * ])
 * groundPlateModel(r, { student: ['ann', 'bo'], exam: ['e1'] }).nodes.find((n) => n.name === 'hard[e1]')?.parents // => ['count(pass)[e1]']
 * ```
 */
export function groundPlateModel(
  model: PlateModel,
  elements: Readonly<Record<string, readonly string[]>>,
  options: GroundingOptions = {},
): BayesNet {
  const byName = new Map(model.variables.map((v) => [v.name, v]))
  const nodes: BayesNode[] = []
  for (const v of model.variables) {
    const aggregates = v.aggregates ?? []
    const groups = aggregates.map((a) => groupsOf(v, byName.get(a.node) as PlateVariable, elements, options))
    for (const index of tuplesOf(v, elements, options)) {
      const parents = v.parents.map((p) => groundName(byName.get(p) as PlateVariable, index))
      const key = groupKey(v, index)
      let cpt = v.cpt
      for (const [j, a] of aggregates.entries()) {
        const node = byName.get(a.node) as PlateVariable
        const members = ((groups[j] as Map<string, Record<string, string>[]>).get(key) ?? []).map((t) =>
          groundName(node, t),
        )
        const rows = node.states.length ** members.length
        if (rows > MAX_AGGREGATE_ROWS)
          throw new OmaiError(
            'value',
            `ground: ${groundName(v, index)} aggregates ${members.length} instances of ${a.node}, a table of ${rows} rows`,
          )
        const joint = jointStates(members.length, node.states.length)
        if (a.aggregate === 'noisyOr') {
          const active = a.active === undefined ? node.states.length - 1 : node.states.indexOf(a.active)
          const firing = tensor(joint.map((row) => row.filter((s) => s === active).length))
          const off = mul(1 - (a.leak ?? 0), pow(1 - a.strength, firing))
          cpt = toFlat(stack([off, sub(1, off)], 1))
          for (const v of members) parents.push(v)
          continue
        }
        const name = groundName({ ...v, name: aggregateKey(a) }, index)
        const states = aggregateStates(a, node)
        nodes.push({
          name,
          states,
          parents: members,
          cpt: toFlat(
            oneHot(
              joint.map((g) => aggregateOutput(a, node, g)),
              states.length,
            ),
          ),
        })
        parents.push(name)
      }
      nodes.push({ name: groundName(v, index), states: v.states, parents, cpt })
    }
  }
  return bayesNet(nodes)
}

/** One observation of a template variable: the plate elements it belongs to and the observed state. */
export interface PlateObservation {
  readonly variable: string
  readonly index: Readonly<Record<string, string>>
  readonly state: string
}

/**
 * Ground observations against a plate model: the evidence of the ground network, by ground name.
 *
 * @param model - The plate model.
 * @param observations - Observations of template variables at plate elements.
 * @returns Evidence (state names) by ground variable.
 * @throws OmaiError with code `value` for unknown variables or states.
 * @concept plate-models
 * @example
 * ```ts
 * import { plateModel, groundEvidence } from 'omai-engine/pgm'
 * const m = plateModel([{ name: 'skill', states: ['lo', 'hi'], plates: ['student'], parents: [], cpt: [0.5, 0.5] }])
 * groundEvidence(m, [{ variable: 'skill', index: { student: 'ann' }, state: 'hi' }]) // => { 'skill[ann]': 'hi' }
 * ```
 */
export function groundEvidence(model: PlateModel, observations: readonly PlateObservation[]): Record<string, string> {
  const out: Record<string, string> = {}
  for (const o of observations) {
    const v = model.variables.find((x) => x.name === o.variable)
    if (v === undefined) throw new OmaiError('value', `groundEvidence: unknown variable ${o.variable}`)
    if (!v.states.includes(o.state))
      throw new OmaiError('value', `groundEvidence: ${o.variable} has no state ${o.state}`)
    out[groundName(v, o.index)] = o.state
  }
  return out
}

/**
 * Maximum-likelihood estimates of a plate model's shared CPTs from fully observed ground data: the counts of every
 * instance of a template family are pooled (parameter sharing; an aggregate parent contributes its value computed from
 * the observed group), and unobserved parent configurations get uniform rows. A noisy-OR variable keeps its parameters.
 *
 * @param model - The plate model (its CPTs are replaced).
 * @param elements - The elements of each plate.
 * @param observations - Observations of every ground variable that is used.
 * @param options - Relations restricting which index tuples exist.
 * @returns The model with fitted CPTs.
 * @concept plate-models
 * @example
 * ```ts
 * import { plateModel, fitPlateModel } from 'omai-engine/pgm'
 * const m = plateModel([{ name: 'coin', states: ['h', 't'], plates: ['toss'], parents: [], cpt: [0.5, 0.5] }])
 * const obs = ['h', 'h', 't', 'h'].map((state, i) => ({ variable: 'coin', index: { toss: String(i) }, state }))
 * fitPlateModel(m, { toss: ['0', '1', '2', '3'] }, obs).variables[0]?.cpt // => [0.75, 0.25]
 * ```
 */
export function fitPlateModel(
  model: PlateModel,
  elements: Readonly<Record<string, readonly string[]>>,
  observations: readonly PlateObservation[],
  options: GroundingOptions = {},
): PlateModel {
  const evidence = groundEvidence(model, observations)
  const byName = new Map(model.variables.map((v) => [v.name, v]))
  const variables = model.variables.map((v) => {
    const aggregates = v.aggregates ?? []
    if (aggregates.some((a) => a.aggregate === 'noisyOr')) return v
    const k = v.states.length
    const sizes = [
      ...v.parents.map((p) => byName.get(p)?.states.length ?? 1),
      ...aggregates.map((a) => aggregateStates(a, byName.get(a.node) as PlateVariable).length),
    ]
    const rows = sizes.reduce((r, s) => r * s, 1)
    const counts = Array.from({ length: rows }, () => new Array<number>(k).fill(0))
    const groups = aggregates.map((a) => groupsOf(v, byName.get(a.node) as PlateVariable, elements, options))
    for (const index of tuplesOf(v, elements, options)) {
      const own = evidence[groundName(v, index)]
      if (own === undefined) continue
      let j = 0
      let complete = true
      for (const p of v.parents) {
        const pv = byName.get(p) as PlateVariable
        const s = evidence[groundName(pv, index)]
        if (s === undefined) {
          complete = false
          break
        }
        j = j * pv.states.length + pv.states.indexOf(s)
      }
      for (const [m, a] of aggregates.entries()) {
        if (!complete) break
        const node = byName.get(a.node) as PlateVariable
        const group: number[] = []
        for (const t of (groups[m] as Map<string, Record<string, string>[]>).get(groupKey(v, index)) ?? []) {
          const s = evidence[groundName(node, t)]
          if (s === undefined) {
            complete = false
            break
          }
          group.push(node.states.indexOf(s))
        }
        if (complete) j = j * aggregateStates(a, node).length + aggregateOutput(a, node, group)
      }
      if (!complete) continue
      const row = counts[j] as number[]
      const x = v.states.indexOf(own)
      row[x] = (row[x] ?? 0) + 1
    }
    const cpt = counts.flatMap((row) => {
      const n = row.reduce((a, b) => a + b, 0)
      return n > 0 ? row.map((c) => c / n) : row.map(() => 1 / k)
    })
    return { ...v, cpt }
  })
  return { ...model, variables }
}
