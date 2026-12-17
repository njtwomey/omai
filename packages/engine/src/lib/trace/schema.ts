/**
 * Trace schemas, the algorithm's half of the trace contract: the metric, tensor and message channels an algorithm can
 * emit (tensors with their role and shape), declared with `channels`, serialised into the run event, and checked
 * against recorded events by `validateAgainstSchema`.
 */

import type { Json, MetricDirection } from '../base/index.ts'
import type { TensorRole, TraceEvent } from './events.ts'

/**
 * What a scalar metric is, from a small closed set, so a viewer or a test can ask for "the objective of this run" or
 * "its stop-test value" of any method without knowing what the method named it (`loss`, `cost`, `objective`, `primal`,
 * `deviance`...). A metric declares at most one quantity; it is a tag on the declaration, and the metric's name and the
 * values logged under it are not changed by it. A metric is tagged only where it is exactly the quantity, so a tag
 * can be relied on; one that is close but not exact (a smooth part, the best so far, a bound, a constraint violation) has none.
 * {@link metricsOfQuantity} lists the names that carry a quantity.
 *
 * | quantity | what the metric is |
 * | --- | --- |
 * | `objective` | the value of what the method minimises or maximises at its iterate: a loss, a penalised likelihood, a deviance, a cost |
 * | `stationarity` | how far the iterate is from a stationary point by the method's first-order stop test: the norm of the gradient (the norm is named in the description), of the projected gradient, or the largest KKT violation; not a constraint violation, a duality gap or a residual |
 * | `step` | the size of the step the method takes: the length of the accepted step, or what the method calls its step where it has no such length (a trust radius, a simplex size; the description says which) |
 * | `change` | how much the iterate, or the objective, changed since the previous step, as the stop test of a fixed-point or coordinate method reads it |
 * | `evaluations` | how many evaluations of the objective (or of its gradient) the run has used so far |
 * | `evidence` | the log evidence (the log marginal likelihood, or a bound on it) of the model given the data seen |
 * | `gap` | a certificate of how far the iterate is from optimal, zero at a solution: a duality gap, a Frank-Wolfe gap, an integrality gap, NashConv or exploitability |
 * | `residual` | how far the iterate is from solving the equations of the method: the norm of F at a root of F = 0, of b - A x, of a Ritz pair, of a boundary condition (the description says which, and how it is scaled) |
 * | `invariant` | what the system should conserve (an energy, a momentum, a total mass), or its drift from the start value |
 * | `progress` | how far the run is along its own axis: the time of a simulation, the fold, round, stage or draw of a study, the count of what has been worked through |
 *
 * @concept tracing
 */
export type MetricQuantity =
  | 'objective'
  | 'stationarity'
  | 'step'
  | 'change'
  | 'evaluations'
  | 'evidence'
  | 'gap'
  | 'residual'
  | 'invariant'
  | 'progress'

/** A metric channel an algorithm can emit. */
export interface MetricChannel {
  readonly description: string
  readonly unit?: string
  readonly direction?: MetricDirection
  /** What the metric is, where it is exactly one of the {@link MetricQuantity} set; absent otherwise. */
  readonly quantity?: MetricQuantity
}

/**
 * A tensor channel an algorithm can emit, with its role and optionally its shape (numbers are fixed sizes, strings name
 * sizes that vary, such as `'n'` or `'batch'`, and a last `'...'` stands for any further axes).
 */
export interface TensorChannel {
  readonly role: TensorRole
  readonly description: string
  readonly shape?: readonly (number | string)[]
}

/** A message kind an algorithm can emit, optionally describing its payload fields. */
export interface MessageChannel {
  readonly description: string
  readonly payload?: Readonly<Record<string, string>>
}

/**
 * What an algorithm can emit: the contract between an algorithm and anything that records, plots or checks its trace.
 * A {@link TracePolicy} chooses among these channels.
 *
 * @concept tracing
 */
export interface TraceSchema {
  readonly metrics: Readonly<Record<string, MetricChannel>>
  readonly tensors: Readonly<Record<string, TensorChannel>>
  readonly messages: Readonly<Record<string, MessageChannel>>
  readonly episodes: boolean
  readonly frames: boolean
}

/**
 * Declare an algorithm's channels; omitted parts are empty.
 *
 * @param spec - Metrics, tensors, messages, and whether episodes and frames are emitted.
 * @returns The schema.
 * @concept tracing
 * @example
 * ```ts
 * import { channels } from 'omai-engine/trace'
 * const s = channels({ metrics: { loss: { description: 'training loss', direction: 'lower' } } })
 * Object.keys(s.metrics) // => ['loss']
 * ```
 */
export function channels(spec: Partial<TraceSchema>): TraceSchema {
  return {
    metrics: spec.metrics ?? {},
    tensors: spec.tensors ?? {},
    messages: spec.messages ?? {},
    episodes: spec.episodes ?? false,
    frames: spec.frames ?? false,
  }
}

/**
 * The schema as JSON, for the `channels` field of a run event.
 *
 * @param schema - The schema.
 * @returns A JSON description.
 * @example
 * ```ts
 * import { channels, schemaToJson } from 'omai-engine/trace'
 * (schemaToJson(channels({})) as { episodes: boolean }).episodes // => false
 * ```
 */
export function schemaToJson(schema: TraceSchema): Json {
  return JSON.parse(JSON.stringify(schema)) as Json
}

function shapeMatches(declared: readonly (number | string)[], actual: readonly number[]): boolean {
  // A last '...' stands for any further axes: inputs of any rank behind a batch axis.
  const open = declared[declared.length - 1] === '...'
  const axes = open ? declared.length - 1 : declared.length
  if (open ? actual.length < axes : actual.length !== axes) return false
  const named = new Map<string, number>()
  for (let i = 0; i < axes; i++) {
    const d = declared[i]
    const a = actual[i] as number
    if (typeof d === 'number') {
      if (d !== a) return false
    } else if (d !== undefined) {
      // A named size must be the same wherever it appears in one shape.
      if ((named.get(d) ?? a) !== a) return false
      named.set(d, a)
    }
  }
  return true
}

/**
 * Check recorded events against a schema: every metric, tensor and message must be a declared channel, and tensors
 * must have their declared role and shape (named sizes match any size, but the same size wherever they repeat).
 *
 * @param events - The events.
 * @param schema - The declared channels.
 * @returns One message per problem (empty when the events conform).
 * @example
 * ```ts
 * import { channels, validateAgainstSchema } from 'omai-engine/trace'
 * validateAgainstSchema([{ type: 'metric', runId: 'r', step: 0, name: 'x', value: 1 }], channels({})) // => ['undeclared metric x']
 * const s = channels({ tensors: { w: { role: 'param', description: 'weights', shape: ['n', 2] } } })
 * validateAgainstSchema([{ type: 'tensor', runId: 'r', step: 0, name: 'w', role: 'param', shape: [3, 3] }], s) // => ['tensor w has shape [3,3], declared [n,2]']
 * ```
 */
export function validateAgainstSchema(events: readonly TraceEvent[], schema: TraceSchema): string[] {
  const problems = new Set<string>()
  for (const e of events) {
    if (e.type === 'metric' && !Object.hasOwn(schema.metrics, e.name)) problems.add(`undeclared metric ${e.name}`)
    if (e.type === 'tensor') {
      const declared = schema.tensors[e.name]
      if (declared === undefined) problems.add(`undeclared tensor ${e.name}`)
      else {
        if (declared.role !== e.role) problems.add(`tensor ${e.name} has role ${e.role}, declared ${declared.role}`)
        if (declared.shape !== undefined && !shapeMatches(declared.shape, e.shape)) {
          problems.add(`tensor ${e.name} has shape [${e.shape}], declared [${declared.shape}]`)
        }
      }
    }
    if (e.type === 'message' && !Object.hasOwn(schema.messages, e.kind)) problems.add(`undeclared message ${e.kind}`)
    if (e.type === 'episode' && !schema.episodes) problems.add('undeclared episodes')
    if (e.type === 'frame' && !schema.frames) problems.add('undeclared frames')
  }
  return [...problems]
}
