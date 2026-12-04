/**
 * The arena of small tensors: while a transform call runs (`grad`, `valueAndGrad`, `jvp`, the Jacobians, `hessian`, `vmap`), the
 * small arrays its operations allocate are views on fresh 4 KB chunks, not typed arrays of their own, and the call copies
 * out of the chunks whatever it returns. This module holds the scope the transforms open ({@link inArena}), the way a
 * function keeps a temporary past its call ({@link retain}), and the switch ({@link configureArena}, or `OMAI_ARENA=off` in
 * the environment). A chunk is never reused, so a tensor that escapes a call is still correct and only keeps its chunk
 * alive; the storage itself is in `_arena.ts`.
 */

import { arenaIsEnabled, closeScope, openScope, scopeIsOpen, servingChunks, setArenaSettings } from './_arena.ts'
import { clone, isTensor } from './tensor.ts'

/** The settings of the arena. */
export interface ArenaSettings {
  /** Whether a transform call opens an arena (default true; `OMAI_ARENA=off` in the environment turns it off). */
  readonly enabled: boolean
  /** Whether a chunk is filled with 0xFF bytes (NaN as a float64 or float32, -1 as an int32) when its call ends (default false). */
  readonly poison: boolean
}

/** Options of the transforms that run inside an arena. */
export interface ArenaOptions {
  /**
   * Whether the call may run inside an arena (default true). Only the outermost call decides: a call inside another one
   * shares its arena (or its lack of one). `OMAI_ARENA=off` in the environment turns every arena off.
   */
  readonly arena?: boolean
}

/** Containers nested deeper than this are not entered by the copy-out (a result is never this deep; a cycle must end). */
const MAX_DEPTH = 64

/** Whether a buffer is one of `chunks`: a scan for the few a small call takes, a set for the many a long one does. */
function ownedBy(chunks: readonly ArrayBuffer[]): (buffer: ArrayBufferLike) => boolean {
  if (chunks.length <= 8) return (buffer) => chunks.includes(buffer as ArrayBuffer)
  const set = new Set<ArrayBufferLike>(chunks)
  return (buffer) => set.has(buffer)
}

/**
 * The value with every tensor or typed array that lives in one of `chunks` copied into storage of its own. A container
 * (an array, a plain object) is rebuilt only when something below it was copied; a traced value, a class instance and a
 * function are returned as they are.
 */
function detach(x: unknown, owns: (buffer: ArrayBufferLike) => boolean, depth: number): unknown {
  if (typeof x !== 'object' || x === null) return x
  if (isTensor(x)) return owns(x.data.buffer) ? clone(x) : x
  if (ArrayBuffer.isView(x)) {
    return x instanceof DataView || !owns(x.buffer) ? x : (x as Float64Array).slice()
  }
  if (depth >= MAX_DEPTH) return x
  if (Array.isArray(x)) {
    let out: unknown[] | null = null
    for (let i = 0; i < x.length; i++) {
      const child = detach(x[i], owns, depth + 1)
      if (child !== x[i] && out === null) out = x.slice()
      if (out !== null) out[i] = child
    }
    return out ?? x
  }
  const proto = Object.getPrototypeOf(x) as unknown
  if (proto !== Object.prototype && proto !== null) return x
  let out: Record<string, unknown> | null = null
  for (const key of Object.keys(x)) {
    const value = (x as Record<string, unknown>)[key]
    const child = detach(value, owns, depth + 1)
    if (child !== value && out === null) out = proto === null ? Object.assign(Object.create(null), x) : { ...x }
    if (out !== null) out[key] = child
  }
  return out ?? x
}

/**
 * Run a call that finishes before it returns inside an arena: the small arrays its operations allocate (65 to 1,024 bytes,
 * up to 4 MB) are views on fresh 4 KB chunks, which saves the 0.35 to 1.8 us a typed array costs, and everything the call
 * returns that lives in a chunk is copied into storage of its own, so the caller's values never share a chunk. A tensor a
 * function keeps by other means (an outer variable, a class instance) stays correct and keeps its chunk alive; see
 * {@link retain}. A call inside an open arena shares it, and only the outermost call copies out. The transforms call this
 * for you; call it yourself only around a function that finishes before it returns and returns plain tensors, arrays and
 * records.
 *
 * @param fn - The call.
 * @param options - `arena: false` runs `fn` with no arena, and keeps a call inside it from opening one.
 * @returns What `fn` returned, with arena-backed tensors and typed arrays copied out (also inside arrays and plain
 *   objects; a class instance or a function is not entered).
 * @example
 * ```ts
 * import { inArena, mul, ones } from 'omai-engine/tensor'
 * const y = inArena(() => mul(ones([100]), 2))
 * y.data.buffer.byteLength // => 800
 * ```
 */
export function inArena<T>(fn: () => T, options: ArenaOptions = {}): T {
  if (scopeIsOpen()) return fn()
  const scope = openScope(options.arena !== false && arenaIsEnabled())
  try {
    const result = fn()
    return scope === null || scope.chunks.length === 0 ? result : (detach(result, ownedBy(scope.chunks), 0) as T)
  } finally {
    closeScope(scope)
  }
}

/**
 * Keep a value past the call that made it. Inside a transform's arena, the arrays a function computes are views on the
 * call's chunks; a value that the function stores (in a variable outside it, a history, a class instance) is still correct
 * but pins its whole 4 KB chunk. `retain` copies what is arena-backed into storage of its own and returns everything else
 * as it is, so it costs nothing outside an arena and on values that are not temporaries.
 *
 * @param x - A tensor, a typed array, or arrays and plain objects of them. A traced value is returned as it is.
 * @returns `x`, or a copy of `x` where something in it lives in the open arena.
 * @example
 * ```ts
 * import { valueAndGrad } from 'omai-engine/autodiff'
 * import { item, mul, ones, retain, sum, type Tensor, type Value } from 'omai-engine/tensor'
 * const kept: Tensor[] = []
 * const f = valueAndGrad((x: Value) => {
 *   const scaled = mul(ones([100]), 2) as Tensor
 *   kept.push(retain(scaled))
 *   return sum(mul(x, scaled))
 * })
 * item(f(ones([100])).value) // => 200
 * kept[0]?.data.buffer.byteLength // => 800
 * ```
 */
export function retain<T>(x: T): T {
  const chunks = servingChunks()
  return chunks === null ? x : (detach(x, ownedBy(chunks), 0) as T)
}

/**
 * Read or change whether the transforms run inside an arena. The settings are module state, shared by every transform in
 * the process: `enabled` starts true unless the environment says `OMAI_ARENA=off` (where there is an environment: not in a
 * browser), and `poison` starts false unless it says `OMAI_ARENA_POISON=1`. A poisoned arena fills each chunk with 0xFF
 * bytes when its call ends (NaN in float64 and float32, -1 in int32), so a tensor that escaped its call shows wrong numbers
 * where it is used, instead of staying correct and pinning its chunk: a test mode that finds functions which keep a
 * temporary.
 *
 * @param options - The settings to change; the others stay.
 * @returns The settings from before, so a caller can put them back.
 * @example
 * ```ts
 * import { configureArena } from 'omai-engine/tensor'
 * const before = configureArena({ enabled: false })
 * configureArena(before).enabled // => false
 * ```
 */
export function configureArena(options: Partial<ArenaSettings>): ArenaSettings {
  return setArenaSettings(options)
}
