/**
 * Nested runs: `subRun` runs an inner algorithm inside a step of an outer one, so the inner trace nests under the outer
 * run with the outer tracer and a policy derived from the outer one (a solver inside an optimiser, trials inside a
 * study), and `mountContext`, the step context of an inner method mounted under a prefix of the outer one's paths (its
 * contract is mounted with `prefixContract`; the types follow, `inner/` + each path). `logObservation` writes what a
 * mounted method's `observe` reports to those paths, for an outer loop that steps the method itself.
 */

import { foldIn } from '../random/index.ts'
import { fromVector, reshape } from '../tensor/index.ts'
import {
  type Algorithm,
  type Observation,
  type RunOptions,
  type RunResult,
  runAlgorithm,
  type StepContext,
} from './algorithm.ts'
import { type Concrete, type Contract, type LogValue, matchesPath, type Prefixed, type Source } from './contract.ts'

/**
 * Run an inner algorithm inside a step of an outer one, as a child run: its trace nests under the outer run, it uses the
 * outer run's tracer and the policy {@link childPolicy} derives from the outer one (unless `policy` is given), and its
 * key is derived from the outer step's key (so nesting stays reproducible). Read run trees back with `runTree`.
 *
 * @param ctx - The outer step's context.
 * @param algorithm - The inner algorithm.
 * @param options - Its step budget, and an index to tell several inner runs in one step apart.
 * @returns The inner run's result.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { recorder, runAlgorithm, subRun, type Algorithm } from 'omai-engine/trace'
 * const inner: Algorithm<number> = { name: 'inner', config: {}, init: () => 0, step: (s) => s + 1 }
 * const outer: Algorithm<number> = {
 *   name: 'outer', config: {}, init: () => 0,
 *   step: (s, ctx) => s + subRun(ctx, inner, { maxSteps: 3 }).state,
 * }
 * const rec = recorder()
 * runAlgorithm(outer, { seed: 0, maxSteps: 2, tracer: rec }).state // => 6
 * ```
 */
export function subRun<S>(
  ctx: Pick<StepContext, 't' | 'key' | 'run'>,
  algorithm: Algorithm<S>,
  options: Pick<RunOptions, 'maxSteps' | 'policy' | 'runId'> & { readonly index?: number },
): RunResult<S> {
  const { index = 0, ...rest } = options
  return runAlgorithm(algorithm, { ...rest, key: foldIn(ctx.key, index), parent: ctx.run })
}

/**
 * The step context of an inner method mounted under a prefix: whatever the inner algorithm logs, asks `wants` of,
 * emits or taps goes to the outer context under `prefix/`. The outer context's path type must hold the mounted paths
 * (`Prefixed<P, K>`, the type of {@link prefixContract}'s result); where the outer paths are computed at run time
 * (a variant's name in the prefix), they are `string` and the mount is unchecked.
 *
 * @param ctx - The outer step's context.
 * @param prefix - The prefix, without a trailing `/`.
 * @returns A context for the inner algorithm, whose paths are the inner ones.
 * @concept log-contract
 * @example
 * ```ts
 * import { mountContext, recorder, runAlgorithm, startRun, stepContext } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * const rec = recorder()
 * const run = startRun(rec, { name: 'x', seed: 0, config: {} })
 * mountContext(stepContext(2, key(0), run), 'inner').log('loss', 0.5)
 * rec.events.at(-1) // => { type: 'metric', runId: 'x:0', step: 2, name: 'inner/loss', value: 0.5 }
 * ```
 */
export function mountContext<P extends string, K extends string>(
  ctx: StepContext<Prefixed<P, K>>,
  prefix: P,
): StepContext<K> {
  const at = (path: string): Concrete<Prefixed<P, K>> => `${prefix}/${path}` as Concrete<Prefixed<P, K>>
  return {
    ...ctx,
    log: (path, value) => ctx.log(at(path), value),
    wants: (path) => ctx.wants(at(path)),
    emit: (path, context) => ctx.emit(at(path), context),
    taps: (name) => ctx.taps(`${prefix}/${name}`),
    span: (label, compute) => ctx.span(`${prefix}/${label}`, compute),
  }
}

/**
 * Write what an algorithm's `observe` reports to a step's log, each value at the path its contract gives it (the name
 * itself, or the path that renames it with `from`). Only what is subscribed and due is written; a name the contract
 * does not have is left out. An outer loop that steps a method itself (a race of variants) calls this with the
 * {@link mountContext} of the variant, so that what the variant observes is kept under its prefix.
 *
 * @param ctx - The context to log to.
 * @param contract - The contract of the algorithm that observed, without the prefix.
 * @param observation - What `observe` returned.
 * @index function Log what a mounted algorithm observes, at its contract's paths.
 * @example
 * ```ts
 * import { logObservation, mountContext, recorder, scalar, startRun, stepContext } from 'omai-engine/trace'
 * import { key } from 'omai-engine/random'
 * const rec = recorder()
 * const ctx = mountContext(stepContext(2, key(0), startRun(rec, { name: 'x', seed: 0, config: {} })), 'a')
 * logObservation(ctx, { 'k/inertia': scalar({ from: 'inertia' }) }, { metrics: { inertia: 7, other: 1 } })
 * rec.events.slice(1) // => [{ type: 'metric', runId: 'x:0', step: 2, name: 'a/k/inertia', value: 7 }]
 * ```
 */
export function logObservation<S, K extends string = string>(
  ctx: Pick<StepContext<K>, 'log' | 'wants'>,
  contract: Contract<S>,
  observation: Observation,
): void {
  const sources = Object.entries(contract) as (readonly [string, Source<S>])[]
  // The paths that take an observed name: those that rename it, or else the path of that name (or a pattern over it).
  const write = (kind: 'scalar' | 'tensor' | 'message', name: string, value: LogValue): void => {
    for (const [path, source] of sources) {
      if (source.kind !== kind) continue
      const { from } = source
      if (from === undefined ? !matchesPath(path, name) : from !== name) continue
      const at = (from === undefined ? name : path) as Concrete<K>
      if (ctx.wants(at)) ctx.log(at, value)
    }
  }
  for (const [name, value] of Object.entries(observation.metrics ?? {})) write('scalar', name, value)
  for (const [name, t] of Object.entries(observation.tensors ?? {})) {
    const flat = Array.isArray(t.value) || ArrayBuffer.isView(t.value)
    const value = flat && t.shape !== undefined ? reshape(fromVector(t.value as ArrayLike<number>), t.shape) : t.value
    write('tensor', name, value)
  }
  for (const m of observation.messages ?? []) write('message', m.kind, m.payload)
  const frame = sources.find(([, source]) => source.kind === 'frame')?.[0] as Concrete<K> | undefined
  if (frame !== undefined && observation.frame !== undefined && ctx.wants(frame)) ctx.log(frame, observation.frame)
}
