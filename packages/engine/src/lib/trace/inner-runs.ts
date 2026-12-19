/**
 * The run a step is taken under, for the runs started inside it by code that is handed no step context. An agent
 * updates in `learn` and plans in `init`, which take no context, yet its update epochs and its solve are loops of their
 * own: the base that takes the step names its run here ({@link withParentRun}), and the loop inside runs as a child of
 * it ({@link innerRunOptions}), so the update and the plan are on the tape under the step, kept by the session's
 * `inner` policy. Outside any scope there is no parent and the loop runs on its own, as before.
 */

import type { RunHandle } from './tracer.ts'

// The scopes open now, innermost last: runs are synchronous, so a stack is the whole story.
const open: (RunHandle | undefined)[] = []

/**
 * Run `body` with `run` as the parent of the runs started inside it that are handed none. Scopes nest; the innermost
 * answers, and `undefined` closes the parent for what runs inside.
 *
 * @param run - The run of the step (or of `init`), or `undefined` for none.
 * @param body - What to run.
 * @returns What `body` returns.
 * @example
 * ```ts
 * import { parentRun, withParentRun } from 'omai-engine/trace'
 * withParentRun(undefined, () => parentRun()) // => undefined
 * ```
 */
export function withParentRun<T>(run: RunHandle | undefined, body: () => T): T {
  open.push(run)
  try {
    return body()
  } finally {
    open.pop()
  }
}

/**
 * The parent the innermost open scope names, if any.
 *
 * @returns The run, or `undefined` outside every scope.
 * @example
 * ```ts
 * import { parentRun } from 'omai-engine/trace'
 * parentRun() // => undefined
 * ```
 */
export function parentRun(): RunHandle | undefined {
  return open.at(-1)
}

/**
 * The run options of a loop started inside a step it was handed no context for: the open scope's run as its parent, or
 * nothing outside a scope.
 *
 * @returns `{ parent }`, or `{}`.
 * @example
 * ```ts
 * import { innerRunOptions } from 'omai-engine/trace'
 * innerRunOptions() // => {}
 * ```
 */
export function innerRunOptions(): { readonly parent?: RunHandle } {
  const run = parentRun()
  return run === undefined ? {} : { parent: run }
}
