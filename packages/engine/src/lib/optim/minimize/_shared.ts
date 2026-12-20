// Shared machinery of the vector methods (not exported from the barrel): the common state, trace schema, observation
// and the runner that turns a final state into a MinimizeResult.
import { beats, type Json, OmaiError } from '../../base/index.ts'
import { dnrm2 } from '../../numerics/linalg/index.ts'
import {
  type Algorithm,
  type CandidateTally,
  channels,
  type MessageChannel,
  type MetricChannel,
  noneScored,
  type Observation,
  type ObservationOf,
  type RealSteps,
  type RunStatus,
  runAlgorithm,
  type StopReason,
  type TensorChannel,
  type TensorSteps,
  type TraceSchema,
  toleranceStop,
} from '../../trace/index.ts'
import type { LineSearchResult } from '../line-search.ts'
import type { LineSearchRecord } from './gradient.ts'
import type { CurvaturePair } from './lbfgsb.ts'
import { type FlatObjective, infNorm, type MinimizeResult, type VectorMethodOptions } from './objective.ts'

/** The state every vector method carries (extended by each method). */
export interface VectorState {
  readonly x: Float64Array
  readonly value: number
  /** The gradient at x (empty for derivative-free methods). */
  readonly grad: Float64Array
  readonly nfev: number
  readonly ngev: number
  readonly nhev: number
  /** The last accepted step length (or trust radius, or simplex size: what the method calls its step). */
  readonly step: number
  /**
   * Set when the method has decided to stop. `message` says why (it is `MinimizeResult.message` and the `reason` of the
   * end event); `value` and `tolerance` are the stop test's value and the tolerance it met, for a method whose test is
   * one (the end summary's `stopValue` and `stopTolerance`).
   */
  readonly stop?: {
    readonly status: 'converged' | 'completed' | 'failed' | 'diverged'
    readonly message: string
    readonly value?: number
    readonly tolerance?: number
    /** Set when the method stopped because no further step could be made (see {@link stallStop}). */
    readonly stalled?: true
  }
  /** For the global methods: the candidates evaluated, by whether their value was a number. */
  readonly tally?: CandidateTally
}

/** Whether `a` ranks above `b` when lower is better: a value that is not a number ranks after every number. */
export const lower = (a: number, b: number): boolean => beats(-a, -b)

/**
 * The `done` test of the global methods, which pass over a value that is not a number: a best point with no value does
 * not end the run, and a method that stops having met no value at all has `diverged`.
 */
export function globalDone(s: VectorState): ReturnType<typeof vectorDone> {
  if (s.stop !== undefined) return s.tally !== undefined && noneScored(s.tally) ? 'diverged' : s.stop.status
  return Number.isNaN(s.value) ? undefined : vectorDone(s)
}

/** The stop of a method whose gradient test passed: the infinity norm of the gradient at or below its tolerance. */
export function gradientStop(
  grad: ArrayLike<number>,
  tolerance: number,
  message = 'gradient norm below tolerance',
): NonNullable<VectorState['stop']> {
  return { status: 'converged', message, value: infNorm(grad), tolerance }
}

/** The infinity norm of the gradient at the start of a method. */
export const gradNormAtStart = (obj: FlatObjective): number => infNorm(obj.valueAndGrad(obj.x0).grad)

/**
 * Whether some component of the gradient is still far from flat where a method stops without passing its absolute test,
 * so that a small component (an intercept beside weights on a large scale) is not hidden under the largest one. A
 * component above the tolerance is left when it started with a gradient of 1 or more and has not come down to a tenth
 * of it, or started with less and its gradient times max(1, the parameter) is over a twentieth of max(1, |objective|).
 *
 * @param obj - The objective; its gradient at the start is evaluated only when a component is above the tolerance.
 * @param at - The iterate where the method stops, its objective value and gradient.
 * @param tolerance - The gradient tolerance of the method.
 * @returns Whether a component is left.
 */
export function componentLeft(
  obj: FlatObjective,
  at: Pick<VectorState, 'x' | 'value' | 'grad'>,
  tolerance: number,
): boolean {
  let start: Float64Array | undefined
  for (let i = 0; i < at.grad.length; i++) {
    const g = Math.abs(at.grad[i] as number)
    if (!(g > tolerance)) continue
    start ??= obj.valueAndGrad(obj.x0).grad
    const g0 = Math.abs(start[i] as number)
    const relative = (g * Math.max(1, Math.abs(at.x[i] as number))) / Math.max(1, Math.abs(at.value))
    if (g0 >= 1 ? g > 0.1 * g0 : relative > 0.05) return true
  }
  return false
}

/**
 * The stop of a method that can make no further step: its line search found nothing better, usually because the
 * objective cannot be told apart at this precision. An absolute gradient tolerance can be out of reach on a large
 * objective, so a gradient within the tolerance times max(1, the gradient norm at the start), with no component left
 * ({@link componentLeft}), is `converged`. Short of that the method has `completed` at the point it reached (its own
 * end, not a stop from outside: the end-status rule keeps `stopped` for that), or `failed` when it never left its
 * start. The point is the same in all three, and `stalled` marks the stop as a stall.
 *
 * @param s - The objective value at the iterate and the last accepted step (0 before the first).
 * @param gradNorm - The infinity norm of the gradient (the projected or pseudo-gradient where that is the stop test).
 * @param tolerance - The gradient tolerance of the method.
 * @param startGradNorm - The same norm at the start, evaluated only here.
 * @param message - What the line search said.
 * @param left - Whether a component of the gradient is left, asked only of a norm within the tolerance.
 * @returns The stop.
 */
export function stallStop(
  s: Pick<VectorState, 'value' | 'step'>,
  gradNorm: number,
  tolerance: number,
  startGradNorm: () => number,
  message: string,
  left: () => boolean = () => false,
): NonNullable<VectorState['stop']> {
  if (!Number.isFinite(s.value)) return { status: 'failed', message, stalled: true }
  const start = startGradNorm()
  const scaled = tolerance * Math.max(1, Number.isFinite(start) ? start : 1)
  if (gradNorm <= scaled && !left()) {
    return {
      status: 'converged',
      message: `gradient norm within the tolerance relative to the start, and no further step: ${message}`,
      value: gradNorm,
      tolerance: scaled,
      stalled: true,
    }
  }
  return { status: s.step > 0 ? 'completed' : 'failed', message, stalled: true }
}

/**
 * The schema of a vector method: loss, gradient norm and step, the iterate and gradient, plus extra channels. A method
 * that evaluates no gradient passes `gradient: false`, and declares neither the gradient nor its norm.
 */
export function vectorSchema(
  extra: {
    readonly gradient?: boolean
    readonly metrics?: Readonly<Record<string, MetricChannel>>
    readonly tensors?: Readonly<Record<string, TensorChannel>>
    readonly messages?: Readonly<Record<string, MessageChannel>>
  } = {},
): TraceSchema {
  const gradient = extra.gradient ?? true
  return channels({
    metrics: {
      loss: { description: 'objective value', direction: 'lower', quantity: 'objective' },
      ...(gradient
        ? {
            gradNorm: {
              description: 'infinity norm of the gradient',
              direction: 'lower' as const,
              quantity: 'stationarity' as const,
            },
          }
        : {}),
      step: { description: 'length of the last accepted step', quantity: 'step' },
      nfev: { description: 'objective evaluations so far', quantity: 'evaluations' },
      ...extra.metrics,
    },
    tensors: {
      x: { role: 'param', description: 'current iterate', shape: ['n'] },
      ...(gradient ? { grad: { role: 'grad' as const, description: 'gradient at the iterate', shape: ['n'] } } : {}),
      ...extra.tensors,
    },
    messages: extra.messages ?? {},
  })
}

/**
 * What every vector method with a channel table writes through {@link observeVector}. `gradNorm` and `grad` come with a
 * gradient, so a table lists them only when its method has one.
 */
export interface VectorObserved {
  readonly loss: RealSteps
  readonly step: RealSteps
  readonly nfev: RealSteps
  readonly x: TensorSteps<'float64'>
}

/**
 * The common observation of a vector state, with extra metrics, tensors and messages. With the table of the method as
 * the type argument, the extras are checked against it, and so are the types of what every method writes.
 */
export function observeVector(s: VectorState, extra?: Observation): Observation
export function observeVector<V extends VectorObserved>(
  s: VectorState,
  extra?: ObservationOf<NoInfer<V>>,
): ObservationOf<V>
export function observeVector(s: VectorState, extra: Observation = {}): Observation {
  const tensors: Record<string, { role: 'param' | 'grad' | 'state'; value: Float64Array }> = {
    x: { role: 'param', value: s.x },
  }
  if (s.grad.length > 0) tensors['grad'] = { role: 'grad', value: s.grad }
  return {
    metrics: {
      loss: s.value,
      ...(s.grad.length > 0 ? { gradNorm: infNorm(s.grad) } : {}),
      step: s.step,
      nfev: s.nfev,
      ...extra.metrics,
    },
    tensors: { ...tensors, ...extra.tensors },
    ...(extra.messages === undefined ? {} : { messages: extra.messages }),
  }
}

/**
 * The gradient tolerance a vector method stops at: `gradTol` (or the method's default), and with `gradTolRel` the
 * smaller of that and `gradTolRel` times the infinity norm of the gradient at the start. Without `gradTolRel` nothing
 * is evaluated and the result is the absolute tolerance.
 *
 * @param obj - The flat objective, whose gradient at the start is the reference.
 * @param options - The method's options.
 * @param fallback - The method's default absolute tolerance.
 * @returns The threshold the infinity norm of the gradient is compared with.
 * @throws OmaiError with code `value` unless `gradTolRel` is positive and finite.
 */
export function gradientThreshold(obj: FlatObjective, options: VectorMethodOptions, fallback: number): number {
  const absolute = options.gradTol ?? fallback
  const relative = options.gradTolRel
  if (relative === undefined) return absolute
  if (!(relative > 0) || !Number.isFinite(relative))
    throw new OmaiError('value', `gradTolRel must be positive and finite, got ${relative}`)
  const reference = gradNormAtStart(obj)
  return Number.isFinite(reference) ? Math.min(absolute, relative * reference) : absolute
}

/**
 * The result of a method over no parameters at all: nothing to minimise, so `converged` after no steps with the
 * objective's one value, the same answer the gradient-based methods give.
 *
 * @param obj - The flat objective, with `n === 0`.
 * @returns The result.
 */
export function noParametersResult(obj: FlatObjective): MinimizeResult {
  const empty = new Float64Array(0)
  return {
    x: obj.unravel(empty),
    fun: obj.value(empty),
    gradNorm: Number.NaN,
    steps: 0,
    nfev: 1,
    ngev: 0,
    nhev: 0,
    status: 'converged',
    converged: true,
    message: 'no parameters: nothing to minimise',
  }
}

/** The `done` test shared by the vector methods: a decided stop, or a non-finite objective. */
export function vectorDone(s: VectorState): 'converged' | 'completed' | 'failed' | 'diverged' | undefined {
  if (s.stop !== undefined) return s.stop.status
  return Number.isFinite(s.value) ? undefined : 'diverged'
}

/**
 * The `reason` shared by the vector methods, asked once when a run ends: the message of the stop the method decided on
 * (with the stop test's value and tolerance when it gave them), or the non-finite objective that diverged the run. A
 * run that ran out of iterations has none of its own: the runner says so.
 */
export function vectorReason(s: VectorState, _t: number, status: RunStatus): string | StopReason | undefined {
  const stop = s.stop
  if (stop !== undefined) {
    return stop.value === undefined || stop.tolerance === undefined
      ? stop.message
      : toleranceStop(stop.message, stop.value, stop.tolerance)
  }
  return status === 'diverged' ? `non-finite objective (${s.value})` : undefined
}

/** Run a vector method and shape its final state as a MinimizeResult. */
export function runVector<S extends VectorState>(
  algorithm: Algorithm<S>,
  objective: FlatObjective,
  options: VectorMethodOptions,
  defaultIterations: number,
): MinimizeResult {
  return runVectorState(algorithm, objective, options, defaultIterations).result
}

/** Run a vector method, returning the MinimizeResult and the final state (for method-specific extras). */
export function runVectorState<S extends VectorState>(
  algorithm: Algorithm<S>,
  objective: FlatObjective,
  options: VectorMethodOptions,
  defaultIterations: number,
): { readonly result: MinimizeResult; readonly state: S } {
  const { maxIterations, gradTol: _g, gradTolRel: _r, ...run } = options
  const budget = maxIterations ?? defaultIterations
  // The run event carries the budget in force as well as the options the method resolved itself.
  const configured = { ...algorithm, config: { ...(algorithm.config as Record<string, Json>), maxIterations: budget } }
  const out = runAlgorithm(configured, { ...run, maxSteps: budget })
  const s = out.state
  const hasGrad = s.grad.length > 0
  const result: MinimizeResult = {
    x: objective.unravel(s.x),
    fun: s.value,
    ...(hasGrad ? { grad: objective.unravel(s.grad) } : {}),
    gradNorm: hasGrad ? infNorm(s.grad) : Number.NaN,
    steps: out.steps,
    nfev: s.nfev,
    ngev: s.ngev,
    nhev: s.nhev,
    status: out.status,
    converged: out.status === 'converged',
    message:
      s.tally !== undefined && noneScored(s.tally)
        ? `no candidate gave a number (${s.tally.nan} tried)`
        : (s.stop?.message ??
          (out.status === 'completed' ? 'maximum number of iterations reached' : `stopped: ${out.status}`)),
    ...(s.tally === undefined ? {} : { tally: s.tally }),
  }
  return { result, state: s }
}

/** A line search as a trace message: the accepted step, its evaluations and every trial point. */
export function lineSearchMessage(r: LineSearchResult): {
  readonly kind: 'lineSearch'
  readonly payload: LineSearchRecord
} {
  return {
    kind: 'lineSearch',
    payload: {
      alpha: Number.isFinite(r.alpha) ? r.alpha : null,
      success: r.success,
      evaluations: r.evaluations,
      message: r.message,
      trials: r.trials.map((t) => [t.alpha, t.value, Number.isFinite(t.slope) ? t.slope : null]),
    },
  }
}

/** The channel of {@link lineSearchMessage}. */
export const LINE_SEARCH_CHANNEL: Readonly<Record<string, MessageChannel>> = {
  lineSearch: { description: 'the line search of the step: accepted step, evaluations and trial points' },
}

/** A curvature pair as a trace message: s'y, |s|, |y|, whether the update used it and the damping factor. */
export function curvatureMessage(
  sy: number,
  s: Float64Array,
  y: Float64Array,
  used: boolean,
  theta = 1,
): { readonly kind: 'curvature'; readonly payload: CurvaturePair } {
  return { kind: 'curvature', payload: { sy, s: dnrm2(s), y: dnrm2(y), used, theta } }
}

/** The channel of {@link curvatureMessage}. */
export const CURVATURE_CHANNEL: Readonly<Record<string, MessageChannel>> = {
  curvature: { description: "the curvature pair of the step: s'y, |s| and |y|, and whether it was used" },
}

/** A JSON configuration from options, dropping functions, tracers and undefined values. */
export function configOf(options: object): Json {
  const out: Record<string, Json> = {}
  for (const [k, v] of Object.entries(options)) {
    if (v === undefined || typeof v === 'function' || k === 'tracer' || k === 'policy' || k === 'parent' || k === 'key')
      continue
    if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean' || v === null) out[k] = v
    else if (Array.isArray(v) && v.every((e) => typeof e === 'number')) out[k] = v as number[]
  }
  return out
}
