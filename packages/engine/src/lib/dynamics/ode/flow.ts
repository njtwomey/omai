/**
 * A flow as a stepped algorithm whose state serialises: a vector field integrated at a fixed step by an explicit
 * Runge-Kutta method, one step per algorithm step, with a hook for the quantities a system is watched by (an energy, a
 * Jacobi constant, an order parameter), logged in the same step. Unlike the
 * steppers of `solveIvp` (which keep the field in their state), the state here is plain numbers, so a run checkpoints,
 * seeks and resumes, and a session can fork it at any step.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import type { TensorLike } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type RealSteps,
  type RunStatus,
  type StepContext,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceSchema,
} from '../../trace/index.ts'
import { floatState, fromNumbers, numbersOf } from './_vec.ts'
import { type ButcherTableau, RK4, rkStep } from './explicit.ts'
import type { OdeVectorField } from './problem.ts'

/** The state of {@link flowAlgorithm}. */
export interface FlowState {
  readonly t: number
  /** Steps taken. */
  readonly step: number
  /** The state, flat. */
  readonly y: Float64Array
}

/** Options of {@link flowAlgorithm}. */
export interface FlowOptions<K extends string> {
  /** The step. */
  readonly dt: number
  /** The steps to take. */
  readonly steps: number
  /** The Runge-Kutta method (default RK4). */
  readonly method?: ButcherTableau
  /** The start time (default 0). */
  readonly t0?: number
  /** The shape of the state (default a vector). */
  readonly shape?: readonly number[]
  /** The name of the algorithm (default `flow`). */
  readonly name?: string
  /** The channels `observe` writes, for the run event (with no `observe` the time and state declare themselves). */
  readonly schema?: TraceSchema
  /** What the algorithm's configuration says, beside the step and method. */
  readonly config?: { readonly [key: string]: Json }
  /** Called after each step with the new time and state, to log the system's own paths. */
  readonly observe?: (t: number, y: Float64Array, ctx: StepContext<K>) => void
  /**
   * A status to stop with (a capture, an escape), or undefined to continue. It is asked of a state with an infinity too,
   * and what it answers stands; an infinite state it says nothing about, or one holding a NaN, ends the run `diverged`.
   */
  readonly stop?: (t: number, y: Float64Array) => RunStatus | undefined
}

/** What {@link flowAlgorithm} writes. */
export interface FlowChannels {
  readonly t: RealSteps
  readonly y: TensorSteps<'float64'>
}

/**
 * The channels of {@link flowAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { flowChannels } from 'omai-engine/dynamics/ode'
 * Object.keys(flowChannels) // => ['t', 'y']
 * ```
 */
export const flowChannels: ChannelTable<FlowChannels> = {
  t: stepChannels.real('the time reached'),
  y: stepChannels.float64('the state at t', 'n'),
}

/**
 * Integrate a vector field at a fixed step as a stepped algorithm: the state is flat numbers (so it serialises), each
 * step is one step of the Runge-Kutta method, and whatever `observe` logs goes on the tape (the paths are the caller's,
 * typed by `K`). With no `observe` the tape holds the time `t` and the state `y`.
 *
 * @param field - The vector field dy/dt = f(t, y).
 * @param y0 - The initial state.
 * @param options - Step, step count, method, the observer and a stopping rule.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for a non-positive step.
 * @concept runge-kutta
 * @index algorithm Integrate a vector field step by step.
 * @example
 * ```ts
 * import { flowAlgorithm } from 'omai-engine/dynamics/ode'
 * import { neg } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const alg = flowAlgorithm((_t, y) => neg(y), [1], { dt: 0.1, steps: 10 })
 * Math.abs((runAlgorithm(alg, { maxSteps: 100 }).state.y[0] ?? 0) - Math.exp(-1)) < 1e-6 // => true
 * ```
 */
export function flowAlgorithm<K extends string = string>(
  field: OdeVectorField,
  y0: TensorLike,
  options: FlowOptions<K>,
): Algorithm<FlowState, K> {
  const { dt, steps } = options
  if (!(dt > 0)) throw new OmaiError('value', 'flowAlgorithm: dt must be positive')
  const method = options.method ?? RK4
  const start = floatState(y0)
  const shape = options.shape ?? start.shape
  const t0 = options.t0 ?? 0
  return {
    name: options.name ?? 'flow',
    config: { ...(options.config ?? {}), dt, steps, method: method.name, t0 },
    // A caller that says what to log (`observe`) has its own paths; otherwise the time and state are the tape.
    ...(options.observe === undefined
      ? {
          schema: channels({
            metrics: { t: { description: flowChannels.t.description } },
            tensors: { y: { role: 'state' as const, description: flowChannels.y.description, shape: ['n'] } },
          }),
          observe: (s: FlowState) => ({
            metrics: { t: s.t },
            tensors: { y: { role: 'state' as const, value: s.y, shape: [s.y.length] } },
          }),
        }
      : options.schema === undefined
        ? {}
        : { schema: options.schema }),
    init: () => ({ t: t0, step: 0, y: numbersOf(start).slice() }),
    step: (s, ctx) => {
      const next = numbersOf(rkStep(field, s.t, fromNumbers(s.y, shape), dt, method)).slice()
      const step = s.step + 1
      const t = t0 + step * dt
      options.observe?.(t, next, ctx)
      return { t, step, y: next }
    },
    done: (s) => {
      const lost = divergedIfNotFinite(s.t, s.y)
      if (lost === undefined) return s.step >= steps ? 'completed' : options.stop?.(s.t, s.y)
      // An infinity may be what the caller's rule watches for (an escape, a log that ran out); a NaN never is.
      return s.y.some(Number.isNaN) ? lost : (options.stop?.(s.t, s.y) ?? lost)
    },
    reason: (_s, _t, status) => (status === 'completed' ? `the last of ${steps} steps was taken` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j: Json) => stateFromJson(j) as FlowState,
  }
}
