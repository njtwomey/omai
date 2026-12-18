/**
 * Resumable runs: a policy that stores the algorithm state every `n` steps, `resume` to continue a run exactly from a
 * checkpoint (with the same step keys), and `seek` to reconstruct the state at any step by re-running from the nearest
 * earlier checkpoint.
 */

import { OmaiError } from '../base/index.ts'
import { innerRunIds, latestCheckpoint, readerOf } from './_tape.ts'
import { type Algorithm, type RunOptions, type RunResult, runAlgorithm } from './algorithm.ts'
import type { CheckpointEvent, Run, RunEvent, TraceEvent } from './events.ts'
import { policies, type TracePolicy } from './policy.ts'

/**
 * A policy that also stores a checkpoint every `n` steps (from step 0), so that a recorded run can be resumed or
 * sought to any step by re-running at most `n - 1` steps. Only algorithms with `serialise` produce checkpoints.
 *
 * @param n - The interval in steps (a positive integer).
 * @param policy - The policy to extend (default `minimal`).
 * @returns The policy with checkpoints on.
 * @throws OmaiError with code `value` when `n` is not a positive integer.
 * @example
 * ```ts
 * import { checkpointEvery, recorder, runAlgorithm, type Algorithm } from 'omai-engine/trace'
 * const count: Algorithm<number> = {
 *   name: 'count', config: {}, init: () => 0, step: (s) => s + 1,
 *   serialise: (s) => s, deserialise: (j) => j as number,
 * }
 * const rec = recorder()
 * runAlgorithm(count, { maxSteps: 7, tracer: rec, policy: checkpointEvery(3) })
 * rec.events.filter((e) => e.type === 'checkpoint').map((e) => e.step) // => [0, 3, 6]
 * ```
 */
export function checkpointEvery(n: number, policy: TracePolicy = policies.minimal): TracePolicy {
  if (!(Number.isInteger(n) && n > 0)) throw new OmaiError('value', 'checkpointEvery: n must be a positive integer')
  return { ...policy, checkpoints: true, checkpointInterval: n }
}

/**
 * Continue a run from a checkpoint: the algorithm restarts from the stored state and step, with the same step keys, so
 * the continuation is exactly what the original run would have done.
 *
 * @param algorithm - The algorithm (it must implement `deserialise`).
 * @param checkpoint - A checkpoint event from a recorded run.
 * @param options - The original seed or key, and how many more steps to run.
 * @returns The continued run's result.
 * @throws OmaiError with code `value` when the algorithm cannot deserialise states.
 * @index function Continue a run exactly from a stored checkpoint.
 * @example
 * ```ts
 * import { resume, type Algorithm } from 'omai-engine/trace'
 * const count: Algorithm<number> = {
 *   name: 'count', config: {}, init: () => 0, step: (s) => s + 1,
 *   serialise: (s) => s, deserialise: (j) => j as number,
 * }
 * resume(count, { type: 'checkpoint', runId: 'r', step: 5, state: 5 }, { seed: 0, maxSteps: 2 }).state // => 7
 * ```
 */
export function resume<S>(
  algorithm: Algorithm<S>,
  checkpoint: CheckpointEvent,
  options: Omit<RunOptions, 'start'>,
): RunResult<S> {
  if (algorithm.deserialise === undefined) {
    throw new OmaiError('value', `resume: ${algorithm.name} does not deserialise states`)
  }
  return runAlgorithm(algorithm, {
    ...options,
    start: { state: checkpoint.state, step: checkpoint.step, serialised: true },
  })
}

/**
 * Reconstruct the state of a recorded run at any step: start from the nearest earlier checkpoint and re-run the
 * remaining steps with their original keys. A trace that holds inner runs too is sought from the outer run's
 * checkpoints, when it has any.
 *
 * @param algorithm - The algorithm that produced the run.
 * @param run - The recorded run (with checkpoints).
 * @param step - The step to reconstruct.
 * @param options - The original seed or key (default: what the run records in its `run` event).
 * @returns The state at `step`.
 * @throws OmaiError with code `value` when no checkpoint at or before `step` exists.
 * @index function Reconstruct the state of a recorded run at any step.
 * @example
 * ```ts
 * import { seek, type Algorithm } from 'omai-engine/trace'
 * const count: Algorithm<number> = {
 *   name: 'count', config: {}, init: () => 0, step: (s) => s + 1,
 *   serialise: (s) => s, deserialise: (j) => j as number,
 * }
 * const run = { schema: 'omai.run/1' as const, events: [{ type: 'checkpoint' as const, runId: 'r', step: 4, state: 4 }] }
 * seek(count, run, 6, { seed: 0 }) // => 6
 * ```
 */
export function seek<S>(
  algorithm: Algorithm<S>,
  run: Run,
  step: number,
  options: Pick<RunOptions, 'seed' | 'key'> = {},
): S {
  const view = readerOf(run)
  const checkpoints = (): CheckpointEvent[] => run.events.filter((e): e is CheckpointEvent => e.type === 'checkpoint')
  const best =
    view === undefined
      ? latestCheckpoint(checkpoints(), innerRunIds(run.events), step)
      : view.checkpointAtOrBefore(step)
  if (best === undefined) throw new OmaiError('value', `seek: no checkpoint at or before step ${step}`)
  const told = options.key !== undefined || options.seed !== undefined
  const draws = told ? options : recordedDraws(view?.runEvents() ?? run.events, best.runId)
  return resume(algorithm, best, { ...draws, maxSteps: step - best.step }).state
}

/** The key or seed a run's own `run` event records, for a `seek` given neither. */
function recordedDraws(events: readonly TraceEvent[], runId: string): Pick<RunOptions, 'seed' | 'key'> {
  const opened = events.find((e): e is RunEvent => e.type === 'run' && e.runId === runId)
  if (opened?.key !== undefined) return { key: { kind: 'key', words: opened.key } }
  return opened === undefined || opened.seed === null ? {} : { seed: opened.seed }
}
