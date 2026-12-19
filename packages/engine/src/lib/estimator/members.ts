/**
 * The fits a composite makes of its members, and how their ends make the composite's end. A member is fitted with a key
 * derived from the composite's and under the composite's run (`innerFitOptions`), so its run nests in the composite's
 * tape; the end of its run is read back from what it returns (`fittedEnd`); and the composite ends as the worst of its
 * members (`membersEnd`): a member that diverged makes it diverged, one that stopped short of converging makes it
 * completed with that member's reason, and it converged only when every member did. A member whose fit gives no numbers
 * at all is caught by `brokenFit`.
 */

import type { Json } from '../base/index.ts'
import type { Key } from '../random/index.ts'
import { asTensor, sliceAxis, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Algorithm, type RunOptions, type RunStatus, subRun } from '../trace/index.ts'
import type { Estimator, FitOptions } from './estimator.ts'

/**
 * The condition a channel that is written only on validation rows lists (`onlyWhen`): the `eval/` channels of a trainer.
 *
 * @example
 * ```ts
 * import { WITH_VALIDATION_ROWS } from 'omai-engine/estimator'
 * WITH_VALIDATION_ROWS // => 'with validation rows'
 * ```
 */
export const WITH_VALIDATION_ROWS = 'with validation rows'

/**
 * Whether an estimator watches validation rows (`FitOptions.validation`): some channel of its fit is written only on
 * them. A trainer does; a model with nothing to watch them with, or a composite that does not hand them on, does not.
 *
 * @param estimator - The estimator.
 * @returns `true` when a fit channel is listed `with validation rows`.
 * @example
 * ```ts
 * import { watchesValidation } from 'omai-engine/estimator'
 * import { mlpClassifier } from 'omai-engine/networks'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * ;[watchesValidation(mlpClassifier()), watchesValidation(decisionTreeClassifier())] // => [true, false]
 * ```
 */
export function watchesValidation(estimator: Pick<Estimator, 'channels'>): boolean {
  return Object.values(estimator.channels.fit).some((c) => c.when === WITH_VALIDATION_ROWS)
}

/** How a run ended: its status, and why. */
export interface MemberEnd {
  readonly status: RunStatus
  readonly reason?: string
}

/**
 * Fit options for the fit of a member of a composite: a derived key, nested under `parent` (or the caller's parent), and
 * fitted as a member (`member`): it records what its own estimator's `withObservables` switched on and nothing else
 * (its run and end always), so a model given `withObservables({ fit: { 'train/loss': true } })` brings its curve into
 * every fold, trial and ensemble it is fitted in. It builds no exposition records unless `explain` (a refit of the chosen
 * model keeps the caller's choice). With the caller's `members: 'off'` it is put under no run and keeps nothing.
 *
 * @param options - The caller's fit options.
 * @param key - The key of the inner fit.
 * @param parent - The run to nest under (default the caller's parent).
 * @param explain - Whether the inner fit keeps the caller's `explain` (default `false`: it builds no exposition).
 * @returns The options of the inner fit.
 * @example
 * ```ts
 * import { innerFitOptions } from 'omai-engine/estimator'
 * import { key } from 'omai-engine/random'
 * innerFitOptions({ explain: true }, key(1)).explain // => false
 * innerFitOptions({ explain: true }, key(1), undefined, true).explain // => true
 * innerFitOptions({}, key(1)).member // => true
 * innerFitOptions({ members: 'off' }, key(1)).logs // => 'off'
 * ```
 */
export function innerFitOptions(
  options: FitOptions,
  key: Key,
  parent: RunOptions['parent'] = options.parent,
  explain = false,
): FitOptions {
  const off = options.members === 'off'
  return {
    key,
    member: true,
    ...(explain ? (options.explain === undefined ? {} : { explain: options.explain }) : { explain: false }),
    ...(options.ctx === undefined ? {} : { ctx: options.ctx }),
    ...(off ? { logs: 'off' as const } : parent === undefined ? {} : { parent }),
  }
}

/**
 * How the fit of a model ended: the end of the root run on the tape it returns (`fitted.run`), or `undefined` when it
 * carries no tape (a hand-built fitted value).
 *
 * @param fitted - What a fit returned.
 * @returns The status and reason of its run's end.
 * @example
 * ```ts
 * import { fittedEnd } from 'omai-engine/estimator'
 * const run = {
 *   schema: 'omai.run/1',
 *   events: [
 *     { type: 'run', runId: 'm:0', name: 'm', seed: 0, config: {} },
 *     { type: 'end', runId: 'm:0', status: 'completed', steps: 3, summary: {}, reason: 'the budget is spent' },
 *   ],
 * }
 * fittedEnd({ run }) // => { status: 'completed', reason: 'the budget is spent' }
 * fittedEnd({ params: {} }) // => undefined
 * ```
 */
export function fittedEnd(fitted: unknown): MemberEnd | undefined {
  if (typeof fitted !== 'object' || fitted === null) return undefined
  const run = (fitted as { readonly run?: { readonly events?: unknown } }).run
  if (run === undefined || !Array.isArray(run.events)) return undefined
  const events = run.events as readonly { readonly type: string; readonly runId: string }[]
  const root = events.find((e) => e.type === 'run')?.runId
  const end = events.find((e) => e.type === 'end' && e.runId === root) as
    | { readonly status: RunStatus; readonly reason?: string }
    | undefined
  if (end === undefined) return undefined
  return end.reason === undefined ? { status: end.status } : { status: end.status, reason: end.reason }
}

// The order of the statuses from best to worst, for the worst of a composite's members.
const RANK: Readonly<Record<RunStatus, number>> = { converged: 0, completed: 1, stopped: 2, diverged: 3, failed: 4 }

/**
 * The end of a composite from the ends of its members, by the end-status rule: the worst of them (converged, then
 * completed, stopped, diverged, failed), with a reason that counts the members that ended so and gives the reason of the
 * first. Members with no end (a problem answered without a fit) are left out; with none left there is nothing to say.
 *
 * @param ends - The members' ends (`undefined` for a member with none).
 * @param what - What a member is called in the reason (default `member`).
 * @returns The composite's end, or `undefined` when no member has an end.
 * @example
 * ```ts
 * import { membersEnd } from 'omai-engine/estimator'
 * membersEnd([{ status: 'converged' }, { status: 'converged' }]) // => { status: 'converged', reason: 'every member converged (2)' }
 * membersEnd([{ status: 'converged' }, { status: 'completed', reason: 'the budget is spent' }]).status // => 'completed'
 * membersEnd([undefined]) // => undefined
 * ```
 */
export function membersEnd(ends: readonly (MemberEnd | undefined)[], what = 'member'): MemberEnd | undefined {
  const known = ends.filter((e): e is MemberEnd => e !== undefined)
  const first = known[0]
  if (first === undefined) return undefined
  const worst = known.reduce((a, b) => (RANK[b.status] > RANK[a.status] ? b : a), first)
  if (worst.status === 'converged') return { status: 'converged', reason: `every ${what} converged (${known.length})` }
  const count = known.filter((e) => e.status === worst.status).length
  const why = worst.reason === undefined ? '' : `: ${worst.reason}`
  return { status: worst.status, reason: `${count} of ${known.length} ${what}s ended ${worst.status}${why}` }
}

/**
 * The fault among a sequential composite's members: their fold ({@link membersEnd}) when a member diverged or failed,
 * otherwise `undefined`. A composite with a stop test or a count of its own (boosting) ends by it, and its members'
 * counts or verdicts do not lower that; a member that broke down does.
 *
 * @param ends - The members' ends (`undefined` or `null` for a member with none).
 * @param what - What a member is called in the reason (default `member`).
 * @returns The fold of the members when it is `diverged` or `failed`, else `undefined`.
 * @example
 * ```ts
 * import { membersFault } from 'omai-engine/estimator'
 * membersFault([{ status: 'completed', reason: 'no node is left to split' }]) // => undefined
 * membersFault([{ status: 'converged' }, { status: 'diverged', reason: 'the loss is not finite' }])?.status // => 'diverged'
 * ```
 */
export function membersFault(ends: readonly (MemberEnd | null | undefined)[], what = 'member'): MemberEnd | undefined {
  const fold = membersEnd(
    ends.map((e) => e ?? undefined),
    what,
  )
  return fold !== undefined && (fold.status === 'diverged' || fold.status === 'failed') ? fold : undefined
}

/**
 * The reason of a run that ends `diverged` because an inner fit of its base estimator did.
 *
 * @example
 * ```ts
 * import { BROKEN_BASE } from 'omai-engine/estimator'
 * BROKEN_BASE.startsWith('a fit of the base estimator') // => true
 * ```
 */
export const BROKEN_BASE = 'a fit of the base estimator gives values that are not numbers'

/**
 * Whether a fit of a base estimator broke down: its scores on the first few rows are all not numbers. An inner fit keeps
 * no run status (`explain: false`), and a network whose training diverged still returns parameters. One row without a
 * score (no neighbour in range, say) is not a broken fit.
 *
 * @param estimator - The base estimator.
 * @param params - The parameters of its fit.
 * @param x - Rows to score (the first 8 are read), in the form the caller gave them.
 * @returns Whether every score of those rows is NaN.
 * @example
 * ```ts
 * import { brokenFit, defineEstimator, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { tensor } from 'omai-engine/tensor'
 * const nan = defineEstimator(
 *   { name: 'nan', kind: 'regressor', channels: NOTHING_TO_OBSERVE, fit: () => ({}), methods: () => ({ predict: () => tensor([Number.NaN, Number.NaN]) }) },
 *   {},
 * )
 * brokenFit(nan, {}, [[1], [2]]) // => true
 * ```
 */
export function brokenFit(estimator: Estimator, params: Json, x: TensorLike): boolean {
  // The rows go to the base in the form the caller gave them.
  const head: TensorLike = Array.isArray(x)
    ? (x.slice(0, 8) as TensorLike)
    : (sliceAxis(x, 0, 0, Math.min(8, asTensor(x).shape[0] ?? 0)) as Tensor)
  const f = estimator.revive(params)
  const score = f.decisionFunction ?? f.predictProba ?? f.predict
  return score !== undefined && toFlat(asTensor(score(head) as TensorLike)).every(Number.isNaN)
}

/** The state of an algorithm after a warm start: its own, and the warm start's end state and how it ended. */
export type WarmStarted<S, W> = S & {
  readonly warm?: { readonly state: W; readonly end: MemberEnd }
}

/**
 * An algorithm whose start comes from another run: the first step runs the warm start as a child run under the step
 * (its trace nests under the outer run), and the algorithm made from its end state takes the steps after it. Before the
 * first step the state is that of `cold`, the algorithm from its own start. The end is the algorithm's own, unless the
 * warm start broke down (`membersFault`: it diverged or failed), which the end then says.
 *
 * @param cold - The algorithm from its own start: its schema, observation and state before the warm start.
 * @param warm - The warm start (a cheaper fit, Lloyd's iterations, the conditional sum of squares).
 * @param warmSteps - The warm start's budget of steps.
 * @param from - The algorithm started from the warm start's end state.
 * @returns The algorithm, one step for the warm start and one per step of the algorithm after it.
 * @example
 * ```ts
 * import { warmStarted } from 'omai-engine/estimator'
 * import { runAlgorithm, type Algorithm } from 'omai-engine/trace'
 * const count = (from: number, to: number): Algorithm<{ n: number }> => ({
 *   name: 'count', config: {}, init: () => ({ n: from }), step: (s) => ({ n: s.n + 1 }),
 *   done: (s) => (s.n >= to ? 'converged' : undefined),
 * })
 * const run = runAlgorithm(warmStarted(count(0, 10), count(5, 8), 9, (w) => count(w.n, 10)), { seed: 0, maxSteps: 20 })
 * run.state.warm?.state // => { n: 8 }
 * run.steps // => 3
 * ```
 */
export function warmStarted<S extends object, W>(
  cold: Algorithm<S>,
  warm: Algorithm<W>,
  warmSteps: number,
  from: (state: W) => Algorithm<S>,
): Algorithm<WarmStarted<S, W>> {
  // The algorithm after the warm start, made once for each warm end state (again after a state is revived).
  const made = new WeakMap<object, Algorithm<S>>()
  const after = (state: W): Algorithm<S> => {
    if (typeof state !== 'object' || state === null) return from(state)
    let algorithm = made.get(state)
    if (algorithm === undefined) {
      algorithm = from(state)
      made.set(state, algorithm)
    }
    return algorithm
  }
  const fault = (s: WarmStarted<S, W>, status: RunStatus | undefined): MemberEnd | undefined =>
    status === undefined || s.warm === undefined ? undefined : membersFault([s.warm.end, { status }], 'stage')
  return {
    name: cold.name,
    config: cold.config,
    ...(cold.schema === undefined ? {} : { schema: cold.schema }),
    init: (k) => cold.init(k),
    step: (s, ctx) => {
      if (s.warm !== undefined) return { ...after(s.warm.state).step(s, { ...ctx, t: ctx.t - 1 }), warm: s.warm }
      const run = subRun(ctx, warm, { maxSteps: warmSteps })
      const status = run.status ?? 'completed'
      const why = warm.reason?.(run.state, run.steps, status)
      const reason = typeof why === 'object' ? why.reason : why
      const end: MemberEnd = { status, ...(reason === undefined ? {} : { reason }) }
      return { ...after(run.state).init(ctx.key), warm: { state: run.state, end } }
    },
    done: (s, t) => {
      if (s.warm === undefined) return undefined
      const status = after(s.warm.state).done?.(s, t - 1)
      return fault(s, status)?.status ?? status
    },
    reason: (s, t, status) => {
      if (s.warm === undefined) return cold.reason?.(s, t, status)
      const own = after(s.warm.state).done?.(s, t - 1)
      return fault(s, own)?.reason ?? after(s.warm.state).reason?.(s, t - 1, status)
    },
    observe: (s, t) =>
      (s.warm === undefined ? cold.observe?.(s, t) : after(s.warm.state).observe?.(s, Math.max(0, t - 1))) ?? {},
  }
}
