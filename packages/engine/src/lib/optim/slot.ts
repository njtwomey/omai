/**
 * The solver slot of a model that minimises a smooth objective, for models outside `linear`: a model states its
 * objective as a `SmoothProblem`; {@link familySolvers} makes the table of ways to minimise it, the model's own
 * algorithm (Johansen's eigen-solve, EM, minorise-maximise) as named modes beside every generic solver of
 * `smoothSolvers`; {@link slotAlgorithm} wraps any mode of such a table as the model's `Algorithm`, with the model's
 * own state fields read off the solver's state, `solver/gradNorm` and `solver/step` beside the model's channels, and
 * the state serialisable so any solver can be stepped, resumed and sought.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { dnrm2 } from '../numerics/linalg/index.ts'
import type { Key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import { type TensorLike, toVector } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channelSources,
  channels,
  contractSchema,
  divergedIfNotFinite,
  type ModeSpec,
  type ModeTable,
  modes,
  type Observation,
  type ObservationOf,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TraceSchema,
  toleranceStop,
} from '../trace/index.ts'
import { analyticObjective } from './analytic.ts'
import { infNorm } from './minimize/objective.ts'
import {
  type SmoothProblem,
  type SolverReached,
  smoothSolverConfig,
  smoothSolvers,
  solverRecordOf,
  solverRecordSchema,
  type VectorParams,
} from './solvers.ts'

/** What a slotted model's state holds besides its own fields: the state of the solver. */
export interface SlotState {
  readonly solver: unknown
  /** The solver's steps so far (its iterations: a line search's trial evaluations are not steps). */
  readonly steps: number
}

/**
 * The Newton solver at a gradient tolerance: the default of the models whose goldens it reproduces.
 *
 * @param gradTol - The absolute gradient tolerance, on the infinity norm.
 * @returns A complete configuration of `smoothSolvers`: Newton with its other knobs at their defaults.
 * @example
 * ```ts
 * import { newtonAt } from 'omai-engine/optim'
 * newtonAt(1e-9) // => { modification: 'cholesky', beta: 0.001, gradTol: 1e-9, kind: 'newton' }
 * ```
 */
export const newtonAt = (gradTol: number): SpaceValue => smoothSolverConfig({ kind: 'newton', gradTol })

/**
 * The table of ways to minimise a model's objective: the model's own modes, then every generic solver of
 * `smoothSolvers` applied to the model's {@link SmoothProblem}. All of them yield the fitted vector.
 *
 * @param own - The model's own modes, by name (an eigen-solve, an EM or MM iteration).
 * @param toSmooth - The model's objective as a smooth problem.
 * @param options - Label, description and the default mode (the one that reproduces the reference).
 * @returns The table.
 * @index table Solver table: a model's own modes plus the smooth solvers.
 * @example
 * ```ts
 * import { analyticObjective, familySolvers } from 'omai-engine/optim'
 * const objective = analyticObjective({ value: (x) => (x[0] ?? 0) ** 2, gradient: (x) => [2 * (x[0] ?? 0)] })
 * familySolvers({}, () => ({ objective, x0: [1] }), { default: 'newton' }).names.includes('lbfgs') // => true
 * ```
 */
export function familySolvers<Problem>(
  // biome-ignore lint/suspicious/noExplicitAny: each own mode has a state type of its own; the table erases them
  own: Readonly<Record<string, ModeSpec<Problem, any, VectorParams>>>,
  toSmooth: (problem: Problem) => SmoothProblem,
  options: { readonly label?: string; readonly description?: string; readonly default?: string } = {},
): ModeTable<Problem, VectorParams> {
  const generic: Record<string, ModeSpec<Problem, unknown, VectorParams>> = {}
  for (const name of smoothSolvers.names) {
    const base = smoothSolvers.modeOf({ kind: name })
    generic[name] = {
      description: `${base.description ?? name}, on the model's objective`,
      space: base.space,
      make: (p, k, key) => base.make(toSmooth(p), k, key),
      params: base.params,
    }
  }
  return modes<Problem, VectorParams>(
    { ...own, ...generic },
    {
      label: options.label ?? 'solver',
      description: options.description ?? "how the model's objective is minimised",
      ...(options.default === undefined ? {} : { default: options.default }),
    },
  )
}

/** What a slotted model reports of its solver, beside its own channels. */
export interface SlotChannels {
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  /** The stochastic `gradient` solver alone has a learning rate. */
  readonly lr: RealSteps
}

/** The names a slotted model declares: its own and the solver's, or any name for a model without a table. */
export type SlotPath<V> = unknown extends V ? string : Extract<keyof V | keyof SlotChannels, string>

const SOLVER_CHANNELS: ChannelTable<SlotChannels> = {
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
  ),
  step: stepChannels.real('the length of the last step'),
  lr: onlyWhen('the gradient solver', stepChannels.real('the learning rate of the last step')),
}

/**
 * The table of a slotted model's run, for `observedRun`: the model's own channels and the solver's.
 *
 * @param own - The table given to {@link slotAlgorithm} or {@link slotted} as `channels`.
 * @returns That table with `gradNorm`, `step` and `lr`.
 * @example
 * ```ts
 * import { slotChannels } from 'omai-engine/optim'
 * Object.keys(slotChannels({})) // => ['gradNorm', 'step', 'lr']
 * ```
 */
export function slotChannels<V>(own: ChannelTable<V>): ChannelTable<V & SlotChannels> {
  return { ...own, ...SOLVER_CHANNELS } as ChannelTable<V & SlotChannels>
}

/** The model's channels, declared one way: as plain names, or as a typed table. */
interface Declared<V> {
  /** The model's channels by name; `solver/gradNorm` and `solver/step` are added. Not beside `channels`. */
  readonly schema?: Pick<TraceSchema, 'metrics' | 'tensors'>
  /**
   * The model's channels with their types, instead of `schema`: the algorithm's type then names them, and
   * `observedRun` reads them with {@link slotChannels}.
   */
  readonly channels?: ChannelTable<V>
}

const ownSchema = <V>(name: string, spec: Declared<V>): Pick<TraceSchema, 'metrics' | 'tensors'> => {
  if ((spec.schema === undefined) === (spec.channels === undefined))
    throw new OmaiError('value', `${name}: give the model's channels as schema or as channels, one of them`)
  return spec.schema ?? contractSchema(channelSources(spec.channels as ChannelTable<V>))
}

/** What {@link slotAlgorithm} takes. */
export interface SlotSpec<S extends SlotState, Problem = SmoothProblem, V = unknown> extends Declared<V> {
  readonly name: string
  readonly config: Json
  readonly problem: Problem
  /** The table the solver is a mode of (default `smoothSolvers`, for a `SmoothProblem`). */
  readonly table?: ModeTable<Problem, VectorParams>
  /** A value of the table's space. */
  readonly solver: SpaceValue
  readonly key?: Key
  /** Stop with `converged` once the largest gradient entry is at most this, whichever the solver. */
  readonly tol: number
  /**
   * Also declare and observe the minimiser's own records of each step (`stepFraction`, `lineSearch`, `pairs` and the
   * rest of `SolverRecord`), for a model whose fit channels have `solverRecordChannels`. Off by default.
   */
  readonly records?: boolean
  /** The model's state fields from the solver's channels; `evaluations` counts the solver's function evaluations. */
  view(r: SolverReached, evaluations: number, stalled: boolean): Omit<S, 'solver' | 'steps'>
  /** The model's observation of its state. */
  observe(s: S): unknown extends V ? Observation : ObservationOf<V>
}

/**
 * A model's algorithm over a solver of the slot.
 *
 * @param spec - The model's objective, solver, state view and channels.
 * @returns The algorithm, whose state is the model's fields and the solver's state. With `channels` (and the three type
 *   arguments, since the state type is given), its type names them for `observedRun`.
 * @example
 * ```ts
 * import { type SlotState, slotAlgorithm } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { square, sum, type Value } from 'omai-engine/tensor'
 * const algorithm = slotAlgorithm<SlotState>({
 *   name: 'bowl',
 *   config: {},
 *   schema: { metrics: {}, tensors: {} },
 *   problem: { objective: (x: Value) => sum(square(x)), x0: [3, 4] },
 *   solver: { kind: 'lbfgs' },
 *   tol: 1e-6,
 *   view: () => ({}),
 *   observe: () => ({ metrics: {} }),
 * })
 * [algorithm.name, runAlgorithm(algorithm, { seed: 0, maxSteps: 100 }).status] // => ['bowl', 'converged']
 * ```
 */
export function slotAlgorithm<S extends SlotState, Problem = SmoothProblem, V = unknown>(
  spec: SlotSpec<S, Problem, V>,
): Algorithm<S, SlotPath<V>> {
  const own = ownSchema(spec.name, spec)
  const table = (spec.table ?? smoothSolvers) as unknown as ModeTable<Problem, VectorParams>
  // A stall of the line search short of the gradient test ends the minimiser completed, with its message.
  const inner = table.make(spec.problem, spec.solver, resolveKey(spec, 'slotAlgorithm'))
  const reached = (s: SlotState): SolverReached => s.solver as SolverReached
  // The stochastic mode steps at a learning rate, which no other solver has: only its runs declare and report one.
  const rate = table.modeOf(spec.solver).name === 'gradient'
  const records = spec.records === true ? solverRecordSchema(inner.name) : undefined
  /** The minimiser's records of a state, split as an observation splits them. */
  const recorded = (solver: unknown, t: number): { readonly metrics: object; readonly messages: object[] } => {
    const record = solverRecordOf(inner.name, inner.observe?.(solver, t)) as Readonly<Record<string, unknown>>
    const has = (name: string): boolean => record[name] !== undefined
    return {
      metrics: Object.fromEntries(
        Object.keys(records?.metrics ?? {})
          .filter(has)
          .map((name) => [name, record[name]]),
      ),
      messages: Object.keys(records?.messages ?? {})
        .filter(has)
        .map((kind) => ({ kind, payload: record[kind] as Json })),
    }
  }
  const wrap = (solver: unknown, steps: number): S => {
    const r = solver as SolverReached & {
      readonly nfev?: number
      readonly stop?: { readonly status: string; readonly stalled?: true }
    }
    const stalled = r.stop?.stalled === true || r.stop?.status === 'failed'
    return { ...spec.view(r, r.nfev ?? 0, stalled), solver, steps } as S
  }
  return {
    name: spec.name,
    config: spec.config,
    schema: channels({
      metrics: {
        ...own.metrics,
        gradNorm: {
          description: 'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
          direction: 'lower',
          quantity: 'stationarity',
        },
        step: { description: 'the length of the last step', quantity: 'step' },
        ...(rate ? { lr: { description: 'the learning rate of the last step' } } : {}),
        ...records?.metrics,
      },
      tensors: own.tensors,
      ...(records === undefined ? {} : { messages: records.messages }),
    }),
    init: (k) => wrap(inner.init(k), 0),
    step: (s, ctx) => wrap(inner.step(s.solver, ctx), s.steps + 1),
    done: (s, t) => {
      if (!Number.isFinite(reached(s).value)) return 'diverged'
      const status = inner.done?.(s.solver, t)
      if (status !== undefined) return status
      return infNorm(reached(s).grad) <= spec.tol ? 'converged' : undefined
    },
    reason: (s, t, status) => {
      const own = inner.reason?.(s.solver, t, status)
      if (own !== undefined) return own
      const gradNorm = infNorm(reached(s).grad)
      return status === 'converged' && gradNorm <= spec.tol
        ? toleranceStop('gradient norm below tolerance', gradNorm, spec.tol)
        : undefined
    },
    observe: (s, t) => {
      const seen = spec.observe(s) as Observation
      const r = reached(s)
      const lr = rate && r.lr !== undefined ? { lr: r.lr } : {}
      const metrics = { ...seen.metrics, gradNorm: dnrm2(r.grad), step: r.step, ...lr }
      if (records === undefined) return { ...seen, metrics }
      const own = recorded(s.solver, t)
      return {
        ...seen,
        metrics: { ...metrics, ...own.metrics },
        messages: [...(seen.messages ?? []), ...(own.messages as NonNullable<Observation['messages']>)],
      }
    },
  }
}

/**
 * A solver of `smoothSolvers`, or a mode of the model's own: `'closed-form'` (one step to the solution of the normal
 * equations) or `'irls'` (iteratively reweighted least squares, one direct step per iteration).
 */
export type SolverChoice = SpaceValue | 'closed-form' | 'irls'

/** A smooth objective with its analytic derivatives, over plain numbers. */
export interface Smooth {
  value(x: ArrayLike<number>): number
  gradient(x: ArrayLike<number>): ArrayLike<number>
  hessian?(x: ArrayLike<number>): ArrayLike<number>
}

/**
 * The smooth problem of an analytic objective from a start.
 *
 * @param f - The value, gradient and (optionally) Hessian.
 * @param x0 - The starting point.
 * @returns The problem for the solvers of `smoothSolvers`.
 * @example
 * ```ts
 * import { problemOf } from 'omai-engine/optim'
 * problemOf({ value: (x) => (x[0] ?? 0) ** 2, gradient: (x) => [2 * (x[0] ?? 0)] }, [3]).x0 // => [3]
 * ```
 */
export function problemOf(f: Smooth, x0: TensorLike): SmoothProblem {
  const x0Flat = toVector(x0, 'problemOf')
  return {
    objective: analyticObjective({
      value: (x) => f.value(x),
      gradient: (x) => f.gradient(x),
      ...(f.hessian === undefined ? {} : { hessian: (x: ArrayLike<number>) => f.hessian?.(x) as ArrayLike<number> }),
    }),
    x0: Array.from(x0Flat),
  }
}

/** What {@link slotted} takes: a model's problem, solver choice and views of the point reached. */
export interface SlottedSpec<S extends SlotState, V = unknown> extends Declared<V> {
  readonly name: string
  readonly config: Json
  readonly problem: SmoothProblem
  readonly smooth: Smooth
  readonly solver: SolverChoice
  /** The model's own step from a point: a closed form ignores the point; IRLS improves it. */
  readonly direct?: (x: ArrayLike<number>) => ArrayLike<number>
  readonly key?: Key
  readonly tol: number
  /** As {@link SlotSpec.records}, for the solver modes; a direct step has no minimiser to record. */
  readonly records?: boolean
  view(r: SolverReached, evaluations: number, stalled: boolean): Omit<S, 'solver' | 'steps'>
  observe(s: S): unknown extends V ? Observation : ObservationOf<V>
}

/**
 * A model's algorithm over the slot: a solver of `smoothSolvers`, or one closed-form step.
 *
 * @param spec - The problem, the solver choice and the model's views.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { problemOf, type SlotState, slotted } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const smooth = { value: (x: ArrayLike<number>) => ((x[0] ?? 0) - 1) ** 2, gradient: (x: ArrayLike<number>) => [2 * ((x[0] ?? 0) - 1)] }
 * const algorithm = slotted<SlotState>({
 *   name: 'bowl',
 *   config: {},
 *   schema: { metrics: {}, tensors: {} },
 *   problem: problemOf(smooth, [5]),
 *   smooth,
 *   solver: 'closed-form',
 *   direct: () => [1],
 *   tol: 1e-9,
 *   view: () => ({}),
 *   observe: () => ({ metrics: {} }),
 * })
 * runAlgorithm(algorithm, { seed: 0, maxSteps: 5 }).status // => 'converged'
 * ```
 */
export function slotted<S extends SlotState, V = unknown>(spec: SlottedSpec<S, V>): Algorithm<S, SlotPath<V>> {
  const common = {
    name: spec.name,
    config: spec.config,
    ...(spec.schema === undefined ? {} : { schema: spec.schema }),
    ...(spec.channels === undefined ? {} : { channels: spec.channels }),
    problem: spec.problem,
    tol: spec.tol,
    ...(spec.key === undefined ? {} : { key: spec.key }),
    view: spec.view,
    observe: spec.observe,
  }
  if (spec.solver !== 'closed-form' && spec.solver !== 'irls') {
    const records = spec.records === undefined ? {} : { records: spec.records }
    return slotAlgorithm<S, SmoothProblem, V>({ ...common, ...records, solver: spec.solver })
  }
  const mode = spec.solver
  if (spec.direct === undefined) throw new Error(`${spec.name}: no ${mode} mode for this configuration`)
  const direct = spec.direct
  const base = slotAlgorithm<S, SmoothProblem, V>({ ...common, solver: { kind: 'newton' } })
  const reachedAt = (x: ArrayLike<number>, step: number): SolverReached => ({
    x: Float64Array.from(x),
    value: spec.smooth.value(x),
    grad: Float64Array.from(spec.smooth.gradient(x)),
    step,
  })
  const wrap = (r: SolverReached, steps: number): S => ({ ...spec.view(r, 1, false), solver: r, steps }) as S
  return {
    ...base,
    config: { ...(spec.config as object), solver: mode } as Json,
    init: () => wrap(reachedAt(spec.problem.x0 as ArrayLike<number>, 0), 0),
    step: (s) => {
      const r = s.solver as SolverReached
      const next = direct(r.x)
      let moved = 0
      for (let i = 0; i < next.length; i++) moved += ((next[i] ?? 0) - (r.x[i] ?? 0)) ** 2
      return wrap(reachedAt(next, Math.sqrt(moved)), s.steps + 1)
    },
    done: (s, t) =>
      divergedIfNotFinite((s.solver as SolverReached).value) ??
      ((mode === 'closed-form' ? t >= 1 : infNorm((s.solver as SolverReached).grad) <= spec.tol)
        ? 'converged'
        : undefined),
    reason: (s, _t, status) => {
      if (status !== 'converged') return undefined
      if (mode === 'closed-form') return 'closed-form solution: one step'
      return toleranceStop('gradient norm below tolerance', infNorm((s.solver as SolverReached).grad), spec.tol)
    },
  }
}
