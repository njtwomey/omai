/**
 * The chunks behind the arena of small tensors: while a transform call is open, a typed array of 65 to 1,024 bytes is a view
 * on a fresh 4 KB chunk instead of a typed array of its own (a typed array of more than 64 bytes costs 0.35 to 1.8 us to
 * allocate, a view 25 ns). A chunk is never reused: a tensor that outlives its call keeps its chunk alive and is never
 * overwritten, so the worst a leak does is hold 4 KB. The chunk is small because its price is paid whole however little of it
 * a call uses: 32 KB cost about 3 us, which is what ten views save, and 4 KB costs about 0.4 us. This module holds the state
 * and the allocation, and imports nothing of the tensor library, so `allocate` can ask it for storage; the scope and the
 * copy-out are in `arena.ts`.
 */

/** The smallest array served: one of 64 bytes or fewer already lives on the V8 heap, at about 25 ns, so a view gains nothing. */
const MIN_BYTES = 65

/**
 * The largest array served: a quarter of a chunk, so that at most a quarter of a chunk is left unused when an array does not fit
 * in the rest of it. A wider array is allocated as always, where its own allocation is a small part of its cost.
 */
const MAX_BYTES = 1024

/** The size of a chunk (an ArrayBuffer of this size costs about 0.4 us). */
export const CHUNK_BYTES = 4096

/** The most chunks one call takes: 4 MB. Past it the heap serves the rest, so a long loop inside one call cannot hold more. */
export const CAP_CHUNKS = 1024

/** One open call: its current chunk, the next free byte in it, and every chunk it has taken. */
export interface ArenaScope {
  chunk: ArrayBuffer | null
  offset: number
  readonly chunks: ArrayBuffer[]
}

/** What the environment says: `OMAI_ARENA=off` turns the arena off, `OMAI_ARENA_POISON=1` poisons the chunks. Absent in a browser. */
const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env

let enabled = env?.['OMAI_ARENA'] !== 'off'
let poison = env?.['OMAI_ARENA_POISON'] === '1'
/** The scope whose chunks serve allocations (null when none is open, or when the open one serves nothing). */
let serving: ArenaScope | null = null
/** Whether any scope is open, serving or not: a call inside it joins and does not open another. */
let open = false

/** The settings of the arena. */
export interface ArenaSettings {
  /** Whether a transform call opens an arena (default true; `OMAI_ARENA=off` in the environment turns it off). */
  readonly enabled: boolean
  /** Whether a chunk is filled with 0xFF bytes (NaN as a float64 or float32, -1 as an int32) when its call ends (default false). */
  readonly poison: boolean
}

/**
 * Read or change the settings of the arena, which are module state shared by every transform.
 *
 * @param options - The settings to change; the others stay.
 * @returns The settings from before the change, so a caller can put them back.
 * @internal
 */
export function setArenaSettings(options: Partial<ArenaSettings>): ArenaSettings {
  const before = { enabled, poison }
  if (options.enabled !== undefined) enabled = options.enabled
  if (options.poison !== undefined) poison = options.poison
  return before
}

/** Whether a scope is open now (serving or not). */
export function scopeIsOpen(): boolean {
  return open
}

/** Whether new calls open an arena at all. */
export function arenaIsEnabled(): boolean {
  return enabled
}

/**
 * Open a scope. A scope that serves hands out views on fresh chunks; one that does not (the call asked for `arena: false`)
 * only marks that a call is open, so a transform inside it does not open an arena of its own.
 */
export function openScope(serve: boolean): ArenaScope | null {
  open = true
  serving = serve ? { chunk: null, offset: 0, chunks: [] } : null
  return serving
}

/** Close the open scope, poisoning its chunks when asked, and forget it. */
export function closeScope(scope: ArenaScope | null): void {
  open = false
  serving = null
  if (poison && scope !== null) for (const chunk of scope.chunks) new Uint8Array(chunk).fill(0xff)
}

/** The chunks of the arena that serves now, or null: what a copy-out checks a result against. */
export function servingChunks(): readonly ArrayBuffer[] | null {
  return serving === null ? null : serving.chunks
}

/** The first byte of `bytes` reserved in the open scope (a multiple of 8 into `scope.chunk`), or -1 when the call's 4 MB are used. */
function reserve(scope: ArenaScope, bytes: number): number {
  const padded = (bytes + 7) & ~7
  let at = scope.offset
  if (scope.chunk === null || at + padded > CHUNK_BYTES) {
    if (scope.chunks.length >= CAP_CHUNKS) return -1
    scope.chunk = new ArrayBuffer(CHUNK_BYTES)
    scope.chunks.push(scope.chunk)
    at = 0
  }
  scope.offset = at + padded
  return at
}

/** A zeroed float64 array of `length` elements from the open arena, or undefined when the heap should serve it. */
export function arenaFloat64(length: number): Float64Array | undefined {
  const scope = serving
  if (scope === null) return undefined
  const bytes = length * 8
  if (bytes < MIN_BYTES || bytes > MAX_BYTES) return undefined
  const at = reserve(scope, bytes)
  return at < 0 ? undefined : new Float64Array(scope.chunk as ArrayBuffer, at, length)
}

/** A zeroed float32 array of `length` elements from the open arena, or undefined when the heap should serve it. */
export function arenaFloat32(length: number): Float32Array | undefined {
  const scope = serving
  if (scope === null) return undefined
  const bytes = length * 4
  if (bytes < MIN_BYTES || bytes > MAX_BYTES) return undefined
  const at = reserve(scope, bytes)
  return at < 0 ? undefined : new Float32Array(scope.chunk as ArrayBuffer, at, length)
}

/** A zeroed int32 array of `length` elements from the open arena, or undefined when the heap should serve it. */
export function arenaInt32(length: number): Int32Array | undefined {
  const scope = serving
  if (scope === null) return undefined
  const bytes = length * 4
  if (bytes < MIN_BYTES || bytes > MAX_BYTES) return undefined
  const at = reserve(scope, bytes)
  return at < 0 ? undefined : new Int32Array(scope.chunk as ArrayBuffer, at, length)
}

/** A zeroed uint8 array (bool storage) of `length` elements from the open arena, or undefined when the heap should serve it. */
export function arenaUint8(length: number): Uint8Array | undefined {
  const scope = serving
  if (scope === null) return undefined
  if (length < MIN_BYTES || length > MAX_BYTES) return undefined
  const at = reserve(scope, length)
  return at < 0 ? undefined : new Uint8Array(scope.chunk as ArrayBuffer, at, length)
}
