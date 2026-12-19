/**
 * How high-level functions pick their randomness and tracing: the `ContextOptions` they accept (`key`, `ctx`, tracer,
 * policy) and the resolvers that choose an explicit key first, then a key named from the given context, then one from
 * the default context.
 *
 * The rule of randomness (docs/structure.md 3.2): a missing key is resolved once, at the public edge, and nowhere
 * deeper. A call (an estimator's `fit` or `session`, a convenience function that draws) resolves it here, with
 * {@link resolveKey}; a run (`runAlgorithm`, `session`) draws from `key(seed)`, seed 0 when none is given. Below the
 * edge every key is passed: a run gives an algorithm one key to build with, one for its first state and one per step,
 * and a step draws only from its own.
 */

import { type Key, key as makeKey } from '../random/index.ts'
import type { TracePolicy, Tracer } from '../trace/index.ts'
import type { Context } from './context.ts'
import { defaultContext } from './default.ts'

/** The options every high-level function accepts for randomness and tracing. */
export interface ContextOptions {
  readonly key?: Key
  readonly ctx?: Context
  readonly tracer?: Tracer
  readonly policy?: TracePolicy
}

/** What {@link resolveKey} reads: an explicit key, a seed, a context (any of them may be missing). */
export interface KeyOptions {
  readonly key?: Key | undefined
  readonly seed?: number | undefined
  readonly ctx?: Context | undefined
}

/**
 * The key a call should use: the explicit `key`, else `key(seed)` of an explicit `seed`, else `ctx.key(name)`, else the
 * default context's key for the name. This is the one rule for a missing key in every high-level API, applied once, where
 * the caller's options come in; what the call runs below it is handed the key.
 *
 * @param options - The caller's options (a key, a seed, a context).
 * @param name - The function's name (its key namespace).
 * @returns The key.
 * @concept context
 * @index function The one rule for a missing key: explicit key, seed, context, default context.
 * @example
 * ```ts
 * import { resolveKey, createContext } from 'omai-engine/context'
 * import { key } from 'omai-engine/random'
 * const ctx = createContext({ seed: 3 })
 * resolveKey({ ctx }, 'kmeans').words[0] === ctx.key('kmeans').words[0] // => true
 * resolveKey({ seed: 5 }, 'kmeans').words // => [5, 0]
 * resolveKey({ key: key(2), seed: 5 }, 'kmeans').words // => [2, 0]
 * ```
 */
export function resolveKey(options: KeyOptions, name: string): Key {
  if (options.key !== undefined) return options.key
  if (options.seed !== undefined) return makeKey(options.seed)
  return (options.ctx ?? defaultContext()).key(name)
}

/**
 * The tracer a function should use: the explicit one, else the context's.
 *
 * @param options - The caller's options.
 * @returns The tracer.
 * @example
 * ```ts
 * import { resolveTracer } from 'omai-engine/context'
 * resolveTracer({}).enabled // => false
 * ```
 */
export function resolveTracer(options: ContextOptions): Tracer {
  return options.tracer ?? (options.ctx ?? defaultContext()).tracer
}

/**
 * The trace policy a function should use: the explicit one, else the context's.
 *
 * @param options - The caller's options.
 * @returns The policy.
 * @example
 * ```ts
 * import { resolvePolicy } from 'omai-engine/context'
 * resolvePolicy({}).detail // => 'summary'
 * ```
 */
export function resolvePolicy(options: ContextOptions): TracePolicy {
  return options.policy ?? (options.ctx ?? defaultContext()).policy
}
