/**
 * The trace event vocabulary and its schemas: a run starts with a `run` event (what ran, with which seed, version and
 * configuration) and ends with an `end` event, and between them records metrics, tensors (full or summarised),
 * structured messages, episodes, frames for animation, checkpoints and log lines. A `Run` is the unit that is exported,
 * replayed and visualised.
 *
 * `RunStatus` is also the one status vocabulary of the numeric routines (the failure convention, `docs/structure.md`
 * section 2). A routine that returns a result record reports how it ended in `status: RunStatus` and `converged:
 * boolean` (true exactly when the status is `converged`) and does not throw because it failed to converge; invalid
 * arguments throw `OmaiError('value')`; a routine that returns a bare value (a matrix function, a polynomial) has no
 * place for a status and throws `OmaiError('convergence')`, which its `@throws` says. Where a result already had a
 * `status` field with an older vocabulary (the mathematical-programming results) the older field stays and the
 * `RunStatus` is `runStatus` beside it; {@link runStatusOf} is the table of the older words:
 *
 * | `RunStatus` | meaning | older words |
 * | --- | --- | --- |
 * | `converged` | the convergence test was met, or the optimum was found | `optimal`, `converged` |
 * | `completed` | the iteration, evaluation or node budget ran out with no verdict, or the run reached its own end (an integration, a terminal event, a series, a step count, a stall short of the test) | `iteration limit`, `node limit`, `maximum iterations`, `success` and `event` (an ODE or PDE solve, an ODE terminal event) |
 * | `stopped` | something outside the run stopped it: a hook, a pruner, the caller | |
 * | `diverged` | the iterates left the finite numbers | |
 * | `failed` | no answer exists or the method cannot continue: infeasible, unbounded, singular, breakdown | `infeasible`, `unbounded`, `numerical difficulties`, `derivative was zero`, `sign error`, `failed` |
 */

import { z } from 'zod'
import type { Json } from '../base/index.ts'

/** How a run ended. */
export type RunStatus = 'completed' | 'converged' | 'diverged' | 'stopped' | 'failed'

/**
 * The words the older result types use for how a solve ended: the verdicts of the mathematical-programming solvers
 * (`optimal`, `infeasible`, `unbounded`, `iteration limit`, `node limit`, `numerical difficulties`), the flags of the
 * scalar root finders (`converged`, `maximum iterations`, `derivative was zero`, `sign error`) and the status of the
 * ODE and PDE solves (`success`, `event`, `failed`). They stay where they are public fields; {@link runStatusOf} maps
 * each onto a {@link RunStatus}.
 */
export type OutcomeWord =
  | 'optimal'
  | 'infeasible'
  | 'unbounded'
  | 'iteration limit'
  | 'node limit'
  | 'numerical difficulties'
  | 'converged'
  | 'maximum iterations'
  | 'derivative was zero'
  | 'sign error'
  | 'success'
  | 'event'
  | 'failed'

const OUTCOME_STATUS: Readonly<Record<OutcomeWord, RunStatus>> = {
  optimal: 'converged',
  converged: 'converged',
  'iteration limit': 'completed',
  'node limit': 'completed',
  'maximum iterations': 'completed',
  infeasible: 'failed',
  unbounded: 'failed',
  'numerical difficulties': 'failed',
  'derivative was zero': 'failed',
  'sign error': 'failed',
  success: 'completed',
  event: 'completed',
  failed: 'failed',
}

/**
 * The {@link RunStatus} of an older outcome word: the one table that says what `optimal`, `iteration limit`,
 * `infeasible`, `maximum iterations` and the rest mean in the one vocabulary (`converged`: `optimal`, `converged`;
 * `completed`: the budget words, `success` and `event`; `failed`: `infeasible`, `unbounded`,
 * `numerical difficulties`, `derivative was zero`, `sign error`, `failed`).
 *
 * @param word - The older word.
 * @returns The run status.
 * @example
 * ```ts
 * import { runStatusOf } from 'omai-engine/trace'
 * runStatusOf('optimal') // => 'converged'
 * runStatusOf('iteration limit') // => 'completed'
 * runStatusOf('infeasible') // => 'failed'
 * ```
 */
export function runStatusOf(word: OutcomeWord): RunStatus {
  return OUTCOME_STATUS[word]
}

/** What a recorded tensor is: a parameter, a gradient, an algorithm state, an activation or an output. */
export type TensorRole = 'param' | 'grad' | 'state' | 'activation' | 'output'

// What the schema's enums read; each is checked against its type (every member is one, and `events.test.ts` checks
// that none is missing), so the type text stays the plain union a reader sees.
const RUN_STATUSES = ['completed', 'converged', 'diverged', 'stopped', 'failed'] as const satisfies readonly RunStatus[]
const TENSOR_ROLES = ['param', 'grad', 'state', 'activation', 'output'] as const satisfies readonly TensorRole[]

/** Summary statistics recorded instead of full values at `summary` detail. */
export interface TensorSummary {
  readonly n: number
  readonly mean: number
  readonly std: number
  readonly min: number
  readonly max: number
  readonly norm: number
  readonly zeros: number
  readonly histogram: { readonly edges: readonly number[]; readonly counts: readonly number[] }
}

/** What a run was fed, so that a saved run can be read without the code that made it. */
export interface DataCard {
  /** The shape of each array by its name: `{ x: [150, 4], y: [150] }`. */
  readonly shape: Readonly<Record<string, readonly number[]>>
  /** The names of the columns of `x`. */
  readonly columns?: readonly string[]
  /** The names of the targets in `y`. */
  readonly targets?: readonly string[]
}

/** The first event of every run: what ran, with which seed, version, configuration and data. */
export interface RunEvent {
  readonly type: 'run'
  readonly runId: string
  readonly name: string
  /** The seed the run draws from; null when it has none (no seed was given, or its draws come from `key`). */
  readonly seed: number | null
  /** The words of the run's root key, when the run was given a key that is no seed's (`seek` reads it). */
  readonly key?: readonly [number, number]
  /** The state the run (or a run it was forked from) started from was changed by hand: its draws alone do not give it. */
  readonly edited?: boolean
  readonly version: string
  readonly config: Json
  /** The shape and names of the data the run was given, when it said them. */
  readonly data?: DataCard
  readonly parent?: string
  /**
   * The channels the algorithm declared (its `TraceSchema` as JSON): each metric with its description, and where it has
   * them its unit, direction and `quantity`. A tape recorded before quantities existed has none; `metricsOfQuantity`
   * reads them.
   */
  readonly channels?: Json
  /**
   * The message kinds the run's policy keeps, when it declares messages and the policy does not keep them all (empty:
   * none, as under `policies.minimal`, the policy of a run given none). `messages(run, kind)` refuses a kind left out,
   * so that a channel that was never recorded does not read as one where nothing happened.
   */
  readonly recordedMessages?: readonly string[]
}

/** A scalar measurement at a step. */
export interface MetricEvent {
  readonly type: 'metric'
  readonly runId: string
  readonly step: number
  readonly name: string
  readonly value: number
}

/** A tensor at a step: full values (row-major) or a summary, with its role. */
export interface TensorEvent {
  readonly type: 'tensor'
  readonly runId: string
  readonly step: number
  readonly name: string
  readonly role: TensorRole
  readonly shape: readonly number[]
  /** Full values (row-major), or with `indices` an evenly spaced subsample of them at those flat positions. */
  readonly values?: readonly number[]
  readonly indices?: readonly number[]
  readonly summary?: TensorSummary
}

/** A structured message: a message passed in inference, an eliminated variable, a split chosen, a solver note. */
export interface MessageEvent {
  readonly type: 'message'
  readonly runId: string
  readonly step: number
  readonly kind: string
  readonly from?: string
  readonly to?: string
  readonly payload: Json
}

/** The summary of one finished episode of an agent in an environment. */
export interface EpisodeEvent {
  readonly type: 'episode'
  readonly runId: string
  readonly episode: number
  readonly return: number
  readonly length: number
  readonly terminated: boolean
}

/** A picture of the state at a step (a scene or structure as JSON), for animations. */
export interface FrameEvent {
  readonly type: 'frame'
  readonly runId: string
  readonly step: number
  readonly frame: Json
}

/**
 * A serialised algorithm state from which the run can resume. A recorder may make the event before the state is encoded:
 * `state` is then read from a copy of the algorithm state the first time it is asked for (an export, a worker transfer, a
 * seek), and reads as the same JSON an eager encoding gives.
 */
export interface CheckpointEvent {
  readonly type: 'checkpoint'
  readonly runId: string
  readonly step: number
  readonly state: Json
}

/** A line of text (in place of console output). */
export interface LogEvent {
  readonly type: 'log'
  readonly runId: string
  readonly step: number
  readonly level: 'debug' | 'info' | 'warn'
  readonly text: string
}

/**
 * The last event of every run. `reason` says in words why the run ended (the test that fired and its value, the budget
 * that ran out, a non-finite value, what a hook stopped it for): it is optional, and tapes recorded before it existed
 * have none. `summary` holds numbers only; where a method has a stop test, its value and tolerance are in it as
 * `stopValue` and `stopTolerance`. `dropped` is how many events the run did not record because it reached its recording
 * budget (the policy's `maxEvents` or `maxBytes`), so the tape is not whole; it is absent when none were, and it says
 * nothing about `status`, which is how the algorithm ended.
 */
export interface EndEvent {
  readonly type: 'end'
  readonly runId: string
  readonly status: RunStatus
  readonly steps: number
  readonly summary: Readonly<Record<string, number>>
  readonly reason?: string
  readonly dropped?: number
}

/** Any trace event. */
export type TraceEvent =
  | RunEvent
  | MetricEvent
  | TensorEvent
  | MessageEvent
  | EpisodeEvent
  | FrameEvent
  | CheckpointEvent
  | LogEvent
  | EndEvent

/**
 * A recorded run: a versioned list of events, the unit that is exported, replayed and visualised. A run may contain
 * several runs (children carry their parent's id).
 *
 * @concept tracing
 */
export interface Run {
  readonly schema: 'omai.run/1'
  readonly events: readonly TraceEvent[]
}

const step = z.number().int()
const id = z.string()

// A number as a run holds it: a diverged run has NaN and the infinities, which `z.number()` refuses.
const number = z.unknown().refine((x): x is number => typeof x === 'number', { error: 'expected a number' })

// Any JSON of a run (configuration, payload, frame, state), with those numbers.
const json: z.ZodType<Json> = z.lazy(() =>
  z.union([z.null(), z.boolean(), number, z.string(), z.array(json), z.record(z.string(), json)]),
)

const SummarySchema = z.object({
  n: number,
  mean: number,
  std: number,
  min: number,
  max: number,
  norm: number,
  zeros: number,
  histogram: z.object({ edges: z.array(number), counts: z.array(number) }),
})

/**
 * Schema for one trace event, used to validate runs that cross a boundary (files, workers, network).
 *
 * @returns Parses one event.
 * @concept tracing
 * @example
 * ```ts
 * import { TraceEventSchema } from 'omai-engine/trace'
 * TraceEventSchema.parse({ type: 'metric', runId: 'r', step: 0, name: 'loss', value: 1 }).type // => 'metric'
 * ```
 */
export const TraceEventSchema: z.ZodType<TraceEvent> = z.discriminatedUnion('type', [
  z.object({
    type: z.literal('run'),
    runId: id,
    name: z.string(),
    seed: z.number().int().nullable(),
    key: z.tuple([z.number().int(), z.number().int()]).optional(),
    edited: z.boolean().optional(),
    version: z.string(),
    config: json,
    data: z
      .object({
        shape: z.record(z.string(), z.array(z.number().int())),
        columns: z.array(z.string()).optional(),
        targets: z.array(z.string()).optional(),
      })
      .optional(),
    parent: id.optional(),
    channels: json.optional(),
    recordedMessages: z.array(z.string()).optional(),
  }),
  z.object({ type: z.literal('metric'), runId: id, step, name: z.string(), value: number }),
  z.object({
    type: z.literal('tensor'),
    runId: id,
    step,
    name: z.string(),
    role: z.enum(TENSOR_ROLES),
    shape: z.array(z.number().int()),
    values: z.array(number).optional(),
    indices: z.array(z.number().int()).optional(),
    summary: SummarySchema.optional(),
  }),
  z.object({
    type: z.literal('message'),
    runId: id,
    step,
    kind: z.string(),
    from: z.string().optional(),
    to: z.string().optional(),
    payload: json,
  }),
  z.object({
    type: z.literal('episode'),
    runId: id,
    episode: z.number().int(),
    return: number,
    length: z.number().int(),
    terminated: z.boolean(),
  }),
  z.object({ type: z.literal('frame'), runId: id, step, frame: json }),
  z.object({ type: z.literal('checkpoint'), runId: id, step, state: json }),
  z.object({ type: z.literal('log'), runId: id, step, level: z.enum(['debug', 'info', 'warn']), text: z.string() }),
  z.object({
    type: z.literal('end'),
    runId: id,
    status: z.enum(RUN_STATUSES),
    steps: z.number().int(),
    summary: z.record(z.string(), number),
    reason: z.string().optional(),
    dropped: z.number().int().optional(),
  }),
  // The cast is for `exactOptionalPropertyTypes` (zod reads `parent?: string | undefined`); `events.test.ts` is what
  // checks that this schema and the interfaces above name the same fields, kinds, statuses and roles.
]) as z.ZodType<TraceEvent>

/**
 * Schema for a whole {@link Run}.
 *
 * @returns Parses a run.
 * @example
 * ```ts
 * import { RunSchema } from 'omai-engine/trace'
 * RunSchema.parse({ schema: 'omai.run/1', events: [] }).events.length // => 0
 * ```
 */
export const RunSchema: z.ZodType<Run> = z.object({
  schema: z.literal('omai.run/1'),
  events: z.array(TraceEventSchema),
})
