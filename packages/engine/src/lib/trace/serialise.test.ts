import { describe, expect, it } from 'vitest'
import { type Encodable, encodeNumber, fromJson, type Json, toJson } from '../base/index.ts'
import { isTensor, tensor, tensorToJson, toArray, zeros } from '../tensor/index.ts'
import {
  numberFromJson,
  numbersFromJson,
  numbersToJson,
  numberToJson,
  stateFromJson,
  stateToJson,
} from './serialise.ts'

// What a stored checkpoint goes through: JSON text and back.
const viaText = (x: unknown): unknown => stateFromJson(JSON.parse(JSON.stringify(stateToJson(x))) as Json)

describe('state serialisation', () => {
  const states: readonly [string, unknown][] = [
    ['plain nesting', { n: 2, s: 'x', b: true, z: null, a: [1, [2, { k: 3 }]] }],
    [
      'typed arrays',
      { f: Float64Array.of(1, 2.5), i: Int32Array.of(-3, 4), u: Uint8Array.of(7), c: Uint8ClampedArray.of(9) },
    ],
    [
      'non-finite numbers',
      { a: Number.NaN, b: Infinity, c: -Infinity, d: [Number.NaN, 1], e: Float64Array.of(Infinity, Number.NaN) },
    ],
    ['negative zero', { z: -0, t: Float64Array.of(-0, 1) }],
    ['keys that look like tags', { $number: 1, $typed: 'x', $tensor: [1], $object: {} }],
  ]
  it.each(states)('%s survive a round trip through JSON text', (_name, state) => {
    expect(viaText(state)).toEqual(state)
  })

  it('tensors keep dtype, shape and non-finite values, nested anywhere', () => {
    const t = tensor([
      [1, Infinity],
      [Number.NaN, -2],
    ])
    const back = viaText({ w: [t, { u: t }] }) as { w: [typeof t, { u: typeof t }] }
    for (const b of [back.w[0], back.w[1].u]) {
      expect(b.shape).toEqual([2, 2])
      expect(b.dtype).toBe('float64')
      expect(toArray(b)).toEqual(toArray(t))
    }
  })

  it('has no codec of its own: tensor-free states are exactly base toJson, and numbers use encodeNumber', () => {
    const state = { f: Float64Array.of(1, Number.NaN), x: Infinity, y: undefined, a: [null, 1] }
    expect(stateToJson(state)).toEqual(toJson(state))
    expect(fromJson(stateToJson(state))).toEqual({ f: Float64Array.of(1, Number.NaN), x: Infinity, a: [null, 1] })
    expect(stateToJson(undefined)).toBeNull()
    expect([Number.NaN, Infinity, -Infinity].map(numberToJson)).toEqual(
      [Number.NaN, Infinity, -Infinity].map(encodeNumber),
    )
  })

  it('keeps the empty places of an array, which base toJson would turn into null', () => {
    // The unexpanded children of a search tree are `undefined`: a state rebuilt with `null` there is another tree.
    const state = { children: [undefined, { children: [undefined, undefined], visits: 1 }], n: 2 }
    const back = stateFromJson(JSON.parse(JSON.stringify(stateToJson(state))) as Json) as typeof state
    expect(back).toEqual(state)
    expect(back.children[0]).toBeUndefined()
    expect(back.children.indexOf(undefined)).toBe(0)
  })

  it('writes a state in one pass, to exactly the JSON of tagging its tensors first and then encoding it', () => {
    // The encoding before it was one pass: tensors replaced by `{ $tensor: tensorToJson(t) }` anywhere, then `toJson`.
    const tagged = (x: unknown): unknown => {
      if (isTensor(x)) return { $tensor: tensorToJson(x) }
      if (Array.isArray(x)) return x.map(tagged)
      if (typeof x === 'object' && x !== null && Object.getPrototypeOf(x) === Object.prototype)
        return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, tagged(v)]))
      return x
    }
    const state = {
      w: tensor([
        [1, Infinity],
        [Number.NaN, -0],
      ]),
      f32: tensor([0.1, -Infinity], { dtype: 'float32' }),
      i: tensor([3, -4], { dtype: 'int32' }),
      mask: tensor([1, 0, 1], { dtype: 'bool' }),
      scalar: tensor(-2.5),
      empty: zeros([0, 3]),
      nested: [tensor([7]), { $odd: tensor([8]), u: undefined }, [[tensor([9])]]],
      typed: Float64Array.of(-0, Number.NaN),
      n: -0,
      s: 'text',
    }
    const once = stateToJson(state)
    expect(once).toStrictEqual(toJson(tagged(state) as Encodable))
    expect(JSON.stringify(once)).toBe(JSON.stringify(toJson(tagged(state) as Encodable)))
    expect(JSON.stringify(stateToJson([tensor([1, 2]), 3]))).toBe(
      JSON.stringify(toJson(tagged([tensor([1, 2]), 3]) as Encodable)),
    )
  })

  it('refuses what it cannot restore', () => {
    for (const bad of [
      new Map(),
      new Set(),
      () => 1,
      new (class A {})(),
      new DataView(new ArrayBuffer(2)),
      Symbol('s'),
    ]) {
      expect(() => stateToJson({ bad })).toThrow(expect.objectContaining({ code: 'value' }))
    }
  })

  it('reads the spellings written before the codec was shared, so tapes saved earlier still load', () => {
    const t = tensor([[1, 2]], { dtype: 'float64' })
    const old: Json = {
      n: 2,
      q: { $typed: 'Float64Array', data: [1, 2] },
      w: { $tensor: tensorToJson(t) as unknown as Json },
      nested: [{ $typed: 'Int32Array', data: [3] }],
    }
    const back = stateFromJson(old) as { n: number; q: Float64Array; w: typeof t; nested: [Int32Array] }
    expect([back.n, Array.from(back.q), toArray(back.w), Array.from(back.nested[0])]).toEqual([
      2,
      [1, 2],
      [[1, 2]],
      [3],
    ])
    expect(back.q).toBeInstanceOf(Float64Array)
    // The current spelling is untouched.
    expect(viaText({ q: Float64Array.of(1, 2), w: t })).toEqual(
      stateFromJson(stateToJson({ q: Float64Array.of(1, 2), w: t })),
    )
  })

  it('numbers: finite stay numbers, the three non-finite ones are strings, the earlier spellings and null still read', () => {
    expect(numbersFromJson(numbersToJson([1.5, Number.NaN, Infinity, -Infinity]))).toEqual([
      1.5,
      Number.NaN,
      Infinity,
      -Infinity,
    ])
    expect(numbersToJson([1.5, 2])).toEqual([1.5, 2])
    expect(JSON.parse(JSON.stringify(numbersToJson([Infinity, Number.NaN])))).toEqual(
      numbersToJson([Infinity, Number.NaN]),
    )
    expect(['Infinity', '-Infinity', 'NaN', null, undefined, 3].map(numberFromJson)).toEqual([
      Infinity,
      -Infinity,
      Number.NaN,
      Number.NaN,
      Number.NaN,
      3,
    ])
    expect(numbersFromJson('not a list')).toEqual([])
  })
})
