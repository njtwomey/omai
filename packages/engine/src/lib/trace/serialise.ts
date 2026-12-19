/**
 * Generic state serialisation for checkpoints: `stateToJson` turns an algorithm state made of plain objects, arrays,
 * numbers, strings, keys, tensors and typed arrays into JSON, and `stateFromJson` turns it back. It is the default codec
 * of every algorithm: `encodeState` and `decodeState` use it for an algorithm that gives no `serialise` and
 * `deserialise` of its own, so an algorithm whose state it accepts needs neither. Maps, sets, functions and class
 * instances are refused. The codec is the engine's one, `toJson` and `fromJson` of `base/json.ts` (non-finite numbers and -0 survive a trip through JSON
 * text, typed arrays are `{ $typed, values }`); the only thing added here is the tensor, which `base` does not know.
 */

import { decodeNumber, type Encodable, encodeNumber, fromJson, type Json, OmaiError, toJson } from '../base/index.ts'
import { isTensor, type TensorJson, type TensorLike, tensorFromJson, toVector } from '../tensor/index.ts'

function isPlain(x: unknown): x is Readonly<Record<string, unknown>> {
  if (typeof x !== 'object' || x === null) return false
  const proto = Object.getPrototypeOf(x) as object | null
  return proto === null || proto === Object.prototype
}

const isTag = (x: unknown): boolean => isPlain(x) && Object.keys(x).length === 1 && Object.hasOwn(x, '$tensor')

/** Whether a state holds a `$tensor` object anywhere: a walk that allocates nothing. */
function holds(x: unknown, found: (x: unknown) => boolean): boolean {
  if (found(x)) return true
  if (Array.isArray(x)) return x.some((v) => holds(v, found))
  return isPlain(x) && Object.values(x).some((v) => holds(v, found))
}

/**
 * A tensor's JSON in a state, written in one loop over its storage: exactly what `toJson` makes of
 * `{ $tensor: tensorToJson(t) }` (the object is carried under `$object` for its `$` key, a non-finite element is the
 * string of `encodeNumber`, and -0 is tagged), without the intermediate copies; other objects are left to `toJson`.
 */
function tensorTag(x: object): Json | undefined {
  if (!isTensor(x)) return undefined
  const storage = x.data
  const data: Json[] = []
  for (let i = 0; i < storage.length; i++) {
    const v = storage[i] as number
    data.push(Number.isFinite(v) ? (Object.is(v, -0) ? { $number: '-0' } : v) : encodeNumber(v))
  }
  return { $object: { $tensor: { dtype: x.dtype, shape: [...x.shape], data } } }
}

/**
 * An array that holds `undefined` (a slot not filled yet: the unexpanded children of a search node), which JSON would
 * turn into `null`: written as `{ $holes: [...] }` under `$object`, each `undefined` as `{ $undefined: true }`.
 */
function holesTag(x: object): Json | undefined {
  if (!Array.isArray(x) || !(x as readonly unknown[]).includes(undefined)) return undefined
  const items = (x as readonly unknown[]).map((v) =>
    v === undefined ? { $object: { $undefined: true } } : stateToJson(v),
  )
  return { $object: { $holes: items } }
}

const isHoles = (x: unknown): boolean =>
  isPlain(x) && Object.keys(x).length === 1 && Array.isArray((x as { readonly $holes?: unknown }).$holes)

const isUndefinedTag = (x: unknown): boolean =>
  isPlain(x) && Object.keys(x).length === 1 && (x as { readonly $undefined?: unknown }).$undefined === true

/** What the codec writes for an object of its own: a tensor, or an array with `undefined` in it. */
const stateTag = (x: object): Json | undefined => tensorTag(x) ?? holesTag(x)

/** The inverse of the tags {@link stateTag} writes, over what `fromJson` returns. */
function tagsToTensors(x: unknown): unknown {
  if (isTag(x)) return tensorFromJson((x as { readonly $tensor: TensorJson }).$tensor)
  if (isHoles(x))
    return (x as { readonly $holes: readonly unknown[] }).$holes.map((v) =>
      isUndefinedTag(v) ? undefined : tagsToTensors(v),
    )
  if (Array.isArray(x)) return x.map(tagsToTensors)
  if (isPlain(x)) return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, tagsToTensors(v)]))
  return x
}

/**
 * An algorithm state as JSON, in the encoding of `toJson`: non-finite numbers and -0 are tagged, typed arrays become
 * `{ $typed, values }`, plain objects and arrays recurse, `undefined` fields are dropped, tensors become
 * `{ $tensor: ... }` objects (carried, like any object with a `$` key, under `$object`), and an array that holds
 * `undefined` becomes `{ $holes: [...] }` with `{ $undefined: true }` in those places, so it comes back as it was.
 *
 * @param x - The state.
 * @returns Its JSON.
 * @throws OmaiError with code `value` for a map, set, function or class instance.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { stateToJson } from 'omai-engine/trace'
 * stateToJson({ n: 2, q: Float64Array.of(1, 2) }) // => { n: 2, q: { $typed: 'Float64Array', values: [1, 2] } }
 * ```
 */
export function stateToJson(x: unknown): Json {
  // One walk: `toJson` asks `stateTag` about every object it meets and writes the tensors as it goes.
  return toJson(x as Encodable, stateTag)
}

/** The typed-array classes the codec knows (`base/json.ts` encodes exactly these), for the copy of a state. */
const TYPED_ARRAYS: readonly (new (from: ArrayLike<number>) => ArrayLike<number>)[] = [
  Float64Array,
  Float32Array,
  Int32Array,
  Int16Array,
  Int8Array,
  Uint32Array,
  Uint16Array,
  Uint8Array,
  Uint8ClampedArray,
]

/** How deep `copyState` goes before it takes a structure for a cycle (a cyclic state would never end). */
const COPY_DEPTH = 1000

function copyOf(v: unknown, depth: number): unknown {
  if (v === null || v === undefined) return v
  const type = typeof v
  if (type === 'boolean' || type === 'string' || type === 'number' || type === 'bigint') return v
  if (type !== 'object') throw new OmaiError('value', `copyState: cannot copy a ${type}`)
  const o = v as object
  // Tensors are immutable by contract (no operation writes into one), so a copy shares them.
  if (isTensor(o)) return o
  if (depth > COPY_DEPTH) throw new OmaiError('value', 'copyState: cannot copy a cyclic or very deep structure')
  if (Array.isArray(o)) return (o as readonly unknown[]).map((item) => copyOf(item, depth + 1))
  if (ArrayBuffer.isView(o)) {
    for (const T of TYPED_ARRAYS) if (o instanceof T) return new T(o as unknown as ArrayLike<number>)
  }
  const proto = Object.getPrototypeOf(o) as unknown
  if (proto !== Object.prototype && proto !== null)
    throw new OmaiError('value', 'copyState: cannot copy a class instance')
  const out: Record<string, unknown> = proto === null ? Object.create(null) : {}
  for (const [k, item] of Object.entries(o)) {
    const copy = copyOf(item, depth + 1)
    // An own-property write, so a '__proto__' key is data rather than a prototype change.
    if (k === '__proto__')
      Object.defineProperty(out, k, { value: copy, enumerable: true, writable: true, configurable: true })
    else out[k] = copy
  }
  return out
}

/**
 * A copy of an algorithm state that later steps cannot change, for the states `stateToJson` accepts: numbers, strings,
 * booleans, `undefined` and `null`, plain objects and arrays rebuilt, typed arrays copied, tensors shared (they are
 * immutable by contract). The copy encodes to the same JSON as the state does. It is what a checkpoint keeps until
 * someone reads its `state`.
 *
 * @param x - The state.
 * @returns A copy of it.
 * @throws OmaiError with code `value` for what `stateToJson` refuses (a map, a set, a function, a class instance) and for a
 *   cyclic structure.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { copyState } from 'omai-engine/trace'
 * const state = { n: 2, q: Float64Array.of(1, 2) }
 * const copy = copyState(state)
 * state.q[0] = 9
 * copy.q[0] // => 1
 * ;[copy === state, copy.n] // => [false, 2]
 * ```
 */
export function copyState<T>(x: T): T {
  return copyOf(x, 0) as T
}

/**
 * The inverse of {@link stateToJson}.
 *
 * @param json - The JSON.
 * @returns The state.
 * @throws OmaiError with code `schema` for a malformed tag.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { stateFromJson, stateToJson } from 'omai-engine/trace'
 * const back = stateFromJson(stateToJson({ q: Float64Array.of(1, 2) })) as { q: Float64Array }
 * back.q instanceof Float64Array // => true
 * stateFromJson(JSON.parse(JSON.stringify(stateToJson([1, undefined])))) // => [1, undefined]
 * ```
 */
export function stateFromJson(json: Json): unknown {
  const state = fromJson(hasLegacy(json) ? fromLegacy(json) : json)
  return holds(state, (v) => isTag(v) || isHoles(v)) ? tagsToTensors(state) : state
}

/** The part of an algorithm that encodes its states, for {@link encodeState} and {@link decodeState}. */
export interface StateCodec<S> {
  readonly name: string
  serialise?(state: S): Json
  deserialise?(json: Json): S
}

/**
 * A state as a checkpoint holds it: the algorithm's own `serialise` when it gives one, else the generic codec
 * ({@link stateToJson}), which is the default of every algorithm. Code that reads a state's JSON goes through this rather
 * than `algorithm.serialise`, which is absent on most algorithms.
 *
 * @param algorithm - The algorithm the state belongs to.
 * @param state - The state.
 * @returns Its JSON.
 * @throws OmaiError with code `value` when the algorithm has no codec of its own and its state holds what the generic one
 *   refuses (a map, a set, a function, a class instance).
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { encodeState } from 'omai-engine/trace'
 * const count = { name: 'count', config: {}, init: () => ({ n: 0 }), step: (s: { n: number }) => ({ n: s.n + 1 }) }
 * encodeState(count, { n: 3 }) // => { n: 3 }
 * ```
 */
export function encodeState<S>(algorithm: StateCodec<S>, state: S): Json {
  return algorithm.serialise === undefined ? stateToJson(state) : algorithm.serialise(state)
}

/**
 * The inverse of {@link encodeState}: the algorithm's own `deserialise` when it gives one, else the generic codec
 * ({@link stateFromJson}).
 *
 * @param algorithm - The algorithm the state belongs to.
 * @param json - What {@link encodeState} made.
 * @returns The state.
 * @throws OmaiError with code `value` when the algorithm serialises its states its own way and gives no `deserialise`.
 * @concept algorithm-protocol
 * @example
 * ```ts
 * import { decodeState, encodeState } from 'omai-engine/trace'
 * const walk = { name: 'walk', config: {}, init: () => ({ x: Float64Array.of(0) }), step: (s: { x: Float64Array }) => s }
 * decodeState(walk, encodeState(walk, { x: Float64Array.of(2) })).x // => Float64Array.of(2)
 * ```
 */
export function decodeState<S>(algorithm: StateCodec<S>, json: Json): S {
  if (algorithm.deserialise !== undefined) return algorithm.deserialise(json)
  if (algorithm.serialise !== undefined)
    throw new OmaiError('value', `${algorithm.name} serialises its states its own way and does not deserialise them`)
  return stateFromJson(json) as S
}

type JsonObject = { readonly [key: string]: Json }

/** Whether a JSON holds a state written before the codec was shared: a bare `{ $tensor }` or `{ $typed, data }`. */
function hasLegacy(j: Json): boolean {
  if (j === null || typeof j !== 'object') return false
  if (Array.isArray(j)) return j.some(hasLegacy)
  const o = j as JsonObject
  const keys = Object.keys(o)
  if (keys.length === 1 && keys[0] === '$object') return false
  if (keys.length === 1 && keys[0] === '$tensor') return true
  if (keys.length === 2 && '$typed' in o && 'data' in o) return true
  return Object.values(o).some(hasLegacy)
}

/** The current spelling of a state written before the codec was shared (tapes saved earlier still load). */
function fromLegacy(j: Json): Json {
  if (j === null || typeof j !== 'object') return j
  if (Array.isArray(j)) return j.map(fromLegacy)
  const o = j as JsonObject
  const keys = Object.keys(o)
  if (keys.length === 1 && keys[0] === '$object') return o
  if (keys.length === 1 && keys[0] === '$tensor') return { $object: o }
  if (keys.length === 2 && '$typed' in o && 'data' in o)
    return { $typed: o['$typed'] as Json, values: o['data'] as Json }
  return Object.fromEntries(Object.entries(o).map(([k, v]) => [k, fromLegacy(v)]))
}

/**
 * A number as JSON that survives a round trip through `JSON.stringify`: finite numbers stay numbers, `NaN` and the
 * infinities become the strings of `encodeNumber` (`'nan'`, `'inf'`, `'-inf'`; plain `JSON.stringify` turns all three
 * into `null`). For the fields of an algorithm state that may be unset or unbounded.
 *
 * @param x - The number.
 * @returns A number or one of the three strings.
 * @example
 * ```ts
 * import { numberToJson } from 'omai-engine/trace'
 * [numberToJson(1.5), numberToJson(Number.NaN), numberToJson(-Infinity)] // => [1.5, 'nan', '-inf']
 * ```
 */
export function numberToJson(x: number): Json {
  return encodeNumber(x)
}

/**
 * The inverse of {@link numberToJson}; `null` (what a plain `JSON.stringify` makes of `NaN`) reads as `NaN`, and the
 * spellings `'Infinity'`, `'-Infinity'` and `'NaN'`, which some states still write themselves, read as what they say.
 *
 * @param j - A number, one of the strings, or `null`.
 * @returns The number.
 * @example
 * ```ts
 * import { numberFromJson } from 'omai-engine/trace'
 * [numberFromJson('inf'), numberFromJson(2), Number.isNaN(numberFromJson(null))] // => [Infinity, 2, true]
 * ```
 */
export function numberFromJson(j: Json | undefined): number {
  if (typeof j === 'number') return j
  if (j === null || j === undefined) return Number.NaN
  return j === 'inf' || j === '-inf' || j === 'nan' ? decodeNumber(j) : Number(j)
}

/**
 * A list of numbers as JSON with {@link numberToJson} applied to each.
 *
 * @param xs - The numbers.
 * @returns The JSON array.
 * @example
 * ```ts
 * import { numbersToJson } from 'omai-engine/trace'
 * numbersToJson([1, Infinity]) // => [1, 'inf']
 * ```
 */
export function numbersToJson(xs: TensorLike): Json {
  const xsFlat = toVector(xs, 'numbersToJson')
  return Array.from(xsFlat, numberToJson)
}

/**
 * The inverse of {@link numbersToJson}.
 *
 * @param j - The JSON array.
 * @returns The numbers.
 * @example
 * ```ts
 * import { numbersFromJson } from 'omai-engine/trace'
 * numbersFromJson([1, 'inf']) // => [1, Infinity]
 * ```
 */
export function numbersFromJson(j: Json | undefined): number[] {
  return Array.isArray(j) ? j.map((v) => numberFromJson(v)) : []
}
