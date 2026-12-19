/**
 * Tracing for code that is not an `Algorithm`: `instrument` wraps a function so every call becomes a run recording its
 * numeric inputs and output, and `traceCall` traces a single non-iterative computation (an elimination, a
 * factorisation, a pipeline step) that emits its own steps.
 */

import type { Json } from '../base/index.ts'
import { isTensor } from '../tensor/index.ts'
import { failRun } from './_end.ts'
import type { RunStatus, TensorRole } from './events.ts'
import { policies, type TracePolicy } from './policy.ts'
import { openRun, type TraceTarget } from './record.ts'
import { channels, type MetricChannel, type TraceSchema } from './schema.ts'
import { nullTracer, type RunHandle, startRun, type Tracer } from './tracer.ts'

/** Options for {@link instrument}. */
export interface InstrumentOptions {
  /** The run name (default the function's name, else `call`). */
  readonly name?: string
  readonly tracer?: Tracer
  /** What to record (default: metrics and `state` and `output` tensor summaries, every call). */
  readonly policy?: TracePolicy
  readonly config?: Json
  /**
   * A clock in milliseconds, injected by the caller. When given, each call's duration is logged at `debug` level; it
   * is never part of a run otherwise, since published code reads no clocks and traces stay deterministic.
   */
  readonly clock?: () => number
}

function recordValue(run: RunHandle, name: string, role: TensorRole, value: unknown): void {
  if (typeof value === 'number') run.metric(0, name, value)
  else if (typeof value === 'boolean') run.metric(0, name, value ? 1 : 0)
  else if (isTensor(value)) run.tensor(0, name, role, value)
  else if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    run.tensor(0, name, role, value as unknown as ArrayLike<number>)
  } else if (Array.isArray(value) && value.every((v) => typeof v === 'number')) {
    run.tensor(0, name, role, value as number[])
  }
}

/**
 * Trace every call of a function: each call is a run (named after the function, with ids `name#1`, `name#2`, ...)
 * that records its numeric inputs and output, numbers as metrics (`arg0`, `arg1`, ..., `output`) and tensors or
 * numeric arrays as `state` (inputs) and `output` tensors, summarised or in full as the policy says. Other arguments
 * are not recorded. A throwing call ends its run as `failed` and rethrows. Timing is excluded unless a clock is
 * injected (then it is a debug log line), so traces of the same calls are identical.
 *
 * @param fn - The function.
 * @param options - Run name, tracer, policy, configuration and an optional clock.
 * @returns A function with the same signature that records each call.
 * @concept tracing
 * @example
 * ```ts
 * import { instrument, metricSeries, recorder } from 'omai-engine/trace'
 * const rec = recorder()
 * const hyp = instrument((a: number, b: number) => Math.hypot(a, b), { name: 'hypot', tracer: rec })
 * hyp(3, 4) // => 5
 * metricSeries(rec.run(), 'output').values // => [5]
 * rec.events[0].runId // => 'hypot#1'
 * ```
 */
export function instrument<A extends readonly unknown[], R>(
  fn: (...args: A) => R,
  options: InstrumentOptions = {},
): (...args: A) => R {
  const name = options.name ?? (fn.name === '' ? 'call' : fn.name)
  const arity = Math.max(1, fn.length)
  const metrics: Record<string, { readonly description: string }> = {}
  const tensors: Record<string, { readonly role: TensorRole; readonly description: string }> = {}
  for (let i = 0; i < arity; i++) {
    metrics[`arg${i}`] = { description: `argument ${i}` }
    tensors[`arg${i}`] = { role: 'state', description: `argument ${i}` }
  }
  metrics['output'] = { description: 'return value' }
  tensors['output'] = { role: 'output', description: 'return value' }
  const schema = channels({ metrics, tensors })
  const policy = options.policy ?? { ...policies.minimal, tensors: true, roles: ['state', 'output'] }
  let calls = 0
  return (...args: A): R => {
    calls += 1
    const run = startRun(options.tracer ?? nullTracer, {
      name,
      runId: `${name}#${calls}`,
      seed: null,
      config: options.config ?? {},
      schema,
      policy,
    })
    const started = options.clock?.()
    if (run.enabled) for (const [i, a] of args.entries()) recordValue(run, `arg${i}`, 'state', a)
    try {
      const result = fn(...args)
      if (run.enabled) recordValue(run, 'output', 'output', result)
      if (options.clock !== undefined && started !== undefined) {
        run.log(0, 'debug', `duration ${options.clock() - started} ms`)
      }
      run.end('completed', 1)
      return result
    } catch (error) {
      failRun(run, 0, error)
      throw error
    }
  }
}

/**
 * Trace one call of a non-iterative computation (an elimination, a factorisation, a pipeline step): the function
 * receives a run handle and emits whatever steps it wants; the call is wrapped in `run` and `end` events.
 *
 * @param name - The run name.
 * @param fn - The computation, given the run handle.
 * @param options - Configuration, seed, tracer, policy and schema.
 * @returns The function's result.
 * @concept tracing
 * @example
 * ```ts
 * import { traceCall, recorder } from 'omai-engine/trace'
 * const rec = recorder()
 * traceCall('sum', (run) => { run.metric(0, 'partial', 1); return 1 }, { tracer: rec }) // => 1
 * rec.events.length // => 3
 * ```
 */
export function traceCall<T>(
  name: string,
  fn: (run: RunHandle) => T,
  options: {
    readonly config?: Json
    readonly seed?: number
    readonly tracer?: Tracer
    readonly policy?: TracePolicy
    readonly schema?: TraceSchema
    /** Why the run ended `completed`, where it has no iterations to say it (a run of one call). */
    readonly reason?: string
  } = {},
): T {
  const run = startRun(options.tracer ?? nullTracer, {
    name,
    seed: options.seed ?? null,
    config: options.config ?? {},
    ...(options.policy === undefined ? {} : { policy: options.policy }),
    ...(options.schema === undefined ? {} : { schema: options.schema }),
  })
  try {
    const result = fn(run)
    if (options.reason === undefined) run.end('completed', 1)
    else run.end('completed', 1, {}, options.reason)
    return result
  } catch (error) {
    failRun(run, 0, error)
    throw error
  }
}

/**
 * The tracer, policy and parent run of a call's options and nothing else, leaving out what was not given: what a
 * one-call function spreads into the run options of its algorithm.
 *
 * @param options - Any options that name a trace target, among other things.
 * @returns The trace target.
 * @concept tracing
 * @example
 * ```ts
 * import { recorder, traceTarget } from 'omai-engine/trace'
 * const rec = recorder()
 * Object.keys(traceTarget({ tracer: rec })) // => ['tracer']
 * traceTarget({}) // => {}
 * ```
 */
export function traceTarget({ tracer, policy, parent }: TraceTarget): TraceTarget {
  return {
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
  }
}

/**
 * A one-call procedure under the caller's tracer: a learn call (a Laplace approximation, a reservoir's readout, a
 * targeted estimate) that returns a result rather than a fitted model. An estimator's fit does not use it: a fit records
 * to its own tape and nests under the caller's run (`FitOptions.parent`). Such a call has no algorithm to record it, so
 * when it writes nothing itself the tape gets a run of its own, `<name>/fit`, with its end: a tape then says that the
 * call ran and how it ended. A call that does record (its solver runs under the tracer) is left as it is. With no
 * tracer, and as a child of a parent run, nothing is added.
 *
 * Its four users stay calls, each for its reason: `lastLayerLaplace` and `esnFit` (`nn`) are the procedures that the
 * estimators `lastLayerLaplaceEstimator` and `echoStateNetwork` (`learn`) run inside their fits, which open sessions;
 * `tmle` is one of the effect functions of `causal` (`ipw`, `aipw`, `doubleMachineLearning`, `matching`, ...), which
 * return an estimate of an effect on one dataset and have no verbs to predict with; `fitMultipleKernel` returns a
 * kernel, a hyperparameter of the kernel estimators, and its iterative criterion runs as the algorithm `mklAlgorithm`.
 *
 * @param name - The procedure.
 * @param options - The options of the fit; `fit` receives them with a tracer that notes whether anything is written.
 * @param fit - The fit.
 * @returns What the fit returned.
 * @concept tracing
 * @example
 * ```ts
 * import { recorder, traceFit } from 'omai-engine/trace'
 * const rec = recorder()
 * traceFit('mean', { tracer: rec }, () => 2) // => 2
 * rec.events.map((e) => e.type) // => ['run', 'end']
 * ```
 */
export function traceFit<O extends TraceTarget, T>(name: string, options: O, fit: (options: O) => T): T {
  const { tracer } = options
  if (tracer === undefined || !tracer.enabled || options.parent !== undefined) return fit(options)
  let recorded = false
  const watched: Tracer = {
    enabled: true,
    emit: (event) => {
      recorded = true
      tracer.emit(event)
    },
  }
  const close = (end: (run: RunHandle) => void): void => {
    if (!recorded) end(startRun(tracer, { name: `${name}/fit`, seed: null, config: {} }))
  }
  try {
    const result = fit({ ...options, tracer: watched })
    close((run) => run.end('completed', 1, {}, 'the fit is one call: it has no iterations to record'))
    return result
  } catch (error) {
    close((run) => failRun(run, 0, error))
    throw error
  }
}

/**
 * A grid of fits under the caller's tracer: one step per point of the grid, with the figures of that point as metrics,
 * written once the whole grid is fitted. With no tracer and no parent run it costs nothing.
 *
 * @param name - The run name.
 * @param options - The tracer and policy, or the parent run.
 * @param metrics - What is recorded at each point.
 * @param compute - Fit the grid.
 * @param series - The figures of the result: for each metric, one value per point of the grid.
 * @param end - How the run ended, for a computation that can stop short of its tolerance (default: completed, every
 * point fitted).
 * @returns What `compute` returned.
 * @concept tracing
 * @example
 * ```ts
 * import { metricSeries, recorder, traceGrid } from 'omai-engine/trace'
 * const rec = recorder()
 * traceGrid('squares', { tracer: rec }, { square: { description: 'k squared' } }, () => [1, 4], (r) => ({ square: r }))
 * metricSeries(rec.run(), 'square').values // => [1, 4]
 * ```
 */
export function traceGrid<T>(
  name: string,
  options: TraceTarget,
  metrics: Readonly<Record<string, MetricChannel>>,
  compute: () => T,
  series: (result: T) => Readonly<Record<string, ArrayLike<number>>>,
  end?: (result: T) => { readonly status: RunStatus; readonly reason: string },
): T {
  if (options.tracer === undefined && options.parent === undefined) return compute()
  const run = openRun(options, { name, seed: null, config: {}, schema: channels({ metrics }) })
  try {
    const result = compute()
    const values = Object.entries(series(result))
    const points = Math.max(0, ...values.map(([, v]) => v.length))
    for (let i = 0; i < points; i++)
      for (const [metric, v] of values) if (i < v.length) run.metric(i + 1, metric, v[i] as number)
    const ended = end?.(result) ?? { status: 'completed', reason: `every point of the grid is fitted (${points})` }
    run.end(ended.status, points, {}, ended.reason)
    return result
  } catch (error) {
    failRun(run, 0, error)
    throw error
  }
}
