/**
 * The arguments of a factor's operator from the messages: the cavity (or the belief) of each variable and the value of
 * each observed one, with the variational cavity of a defined variable pulled from the messages its other factors would
 * send, and the refresh of the deterministic factors whose inputs moved. Internal to message passing.
 */

import type { CompiledGraph } from '../core/graph.ts'
import type { Arg, Eta } from '../core/types.ts'
import { beliefAndWithout } from './_cavities.ts'
import type { RunningSums } from './_sums.ts'
import { beliefOf } from './cavity.ts'
import { operatorMessage } from './dispatch.ts'
import type { Projection } from './projections.ts'

/**
 * What one update shares between reading its arguments and resolving its message: the edge it updates, and the belief of that edge's
 * variable without the edge's own message, which `argsOf` leaves here when it reads the belief of the variable in the same pass.
 */
export interface Reads {
  /** Whether the messages read are a frozen array (flooding's, which no step writes): a belief of it is added up once and kept, for every update of the sweep. */
  readonly frozen: boolean
  /** The running sums of the variables that keep one, for the messages the update reads (`undefined` where it reads others, or none is kept). */
  readonly sums: RunningSums | undefined
  /** The edge being updated (`-1`: none, so no argument is read in a pass of its own). */
  edge: number
  /** The belief without the message of `edge`, read from the same messages the resolution uses; `undefined` until `argsOf` has left it. */
  without: Eta | undefined
}

/** The beliefs of the variables, by variable, of the frozen arrays of messages read so far: a weak map, forgotten with the array. */
const frozenBeliefs = new WeakMap<object, Map<number, Eta>>()

/** The belief of a variable over a frozen array of messages, added up the first time and kept (a copy is returned: the kept one is never lent out). */
function frozenBelief(g: CompiledGraph, frozen: readonly (readonly number[])[], variable: number): Eta {
  let known = frozenBeliefs.get(frozen)
  if (known === undefined) {
    known = new Map()
    frozenBeliefs.set(frozen, known)
  }
  let belief = known.get(variable)
  if (belief === undefined) {
    belief = beliefOf(g, frozen, variable)
    known.set(variable, belief)
  }
  return belief.slice()
}

/** The belief of the variable at a port: when the port is the edge being updated (and the family adds), the pass also takes the belief without its message. */
function beliefAt(
  g: CompiledGraph,
  messages: readonly (readonly number[])[],
  p: CompiledGraph['factors'][number]['ports'][number],
  reads: Reads | undefined,
): Eta {
  const variable = p.variable as number
  if (reads !== undefined) {
    if (reads.frozen) return frozenBelief(g, messages, variable)
    const running = reads.sums?.belief(variable)
    if (running !== undefined) return running
    if (p.edge === reads.edge && (g.variables[variable]?.family.additive ?? false)) {
      const both = beliefAndWithout(g, messages, variable, p.edge)
      reads.without = both.without
      return both.belief
    }
  }
  return beliefOf(g, messages, variable)
}

/**
 * What the messages of a variable's other factors add up to, when the variable is defined by a deterministic factor and
 * the rule is the variational one: the messages those factors would send now (`pull`), summed. A defined variable keeps
 * no message from them (its belief is its definer's pushforward alone); the definer reads their sum as the cavity of its
 * output and passes it to its inputs.
 */
function pulledCavity(
  g: CompiledGraph,
  messages: readonly (readonly number[])[],
  variable: number,
  definer: number,
  projection: Projection,
): Eta {
  const v = g.variables[variable] as CompiledGraph['variables'][number]
  let acc: Eta = v.family.flat
  for (const e of v.edges) {
    if (e === definer) continue
    const edge = g.edges[e] as CompiledGraph['edges'][number]
    const f = g.factors[edge.factor] as CompiledGraph['factors'][number]
    const p = operatorMessage(f, projection, edge.port, argsOf(g, messages, edge.factor, projection))
    if (p.kind === 'message') acc = v.family.product(acc, p.eta)
  }
  return acc
}

/**
 * Re-send the output message of every deterministic factor whose inputs moved (and, transitively, the factors reading
 * the outputs that changed), so that under the variational rule a defined variable's belief is at all times the
 * pushforward of the current beliefs of its inputs, whatever the schedule. The message to a defined output depends on the
 * inputs' beliefs alone, so the output port is shown no cavity. Returns the edges whose message it wrote.
 */
export function refreshDefined(
  g: CompiledGraph,
  projection: Projection,
  messages: (readonly number[])[],
  edges: readonly number[],
  sums?: RunningSums,
): number[] {
  const written: number[] = []
  if (projection.hook !== 'vmp' || !g.hasDefined) return written
  const moved = new Set(edges.map((e) => (g.edges[e] as CompiledGraph['edges'][number]).variable))
  for (const f of g.factors) {
    const k = f.operator.defines
    const out = k === undefined ? undefined : f.ports[k]
    if (k === undefined || out === undefined || out.edge < 0) continue
    if (!f.ports.some((p, i) => i !== k && p.variable !== undefined && moved.has(p.variable))) continue
    const args = argsOf(
      g,
      messages,
      f.index,
      projection,
      true,
      sums === undefined ? undefined : { frozen: false, sums, edge: -1, without: undefined },
    )
    const proposal = operatorMessage(f, projection, k, args)
    if (proposal.kind === 'message') {
      const old = messages[out.edge] as Eta
      messages[out.edge] = proposal.eta
      sums?.moved(out.edge, old, proposal.eta)
      written.push(out.edge)
    }
    moved.add(out.variable as number)
  }
  return written
}

/**
 * The arguments of a factor's operator: the cavity or the belief of each variable, the value of each observed one. `reads`, for an update,
 * is where the belief without the updated edge is left when it is read with the belief (see {@link Reads}).
 */
export function argsOf(
  g: CompiledGraph,
  messages: readonly (readonly number[])[],
  factor: number,
  projection: Projection,
  forward = false,
  reads?: Reads,
): Arg[] {
  const f = g.factors[factor] as CompiledGraph['factors'][number]
  return f.ports.map((p, k): Arg => {
    if (p.edge < 0) return { family: p.family, eta: undefined, value: p.value }
    if (projection.hook === 'vmp' && f.operator.defines === k)
      return {
        family: p.family,
        eta: forward ? p.family.flat : pulledCavity(g, messages, p.variable as number, p.edge, projection),
        value: undefined,
      }
    const b = beliefAt(g, messages, p, reads)
    if (projection.arguments === 'belief') return { family: p.family, eta: b, value: undefined }
    const own = messages[p.edge] as Eta
    const eta = f.power === 1 ? p.family.quotient(b, own).eta : p.family.product(b, p.family.power(own, -f.power))
    return { family: p.family, eta, value: undefined }
  })
}
