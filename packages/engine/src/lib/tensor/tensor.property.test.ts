import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { toBool, toInt32 } from './dtype.ts'
import { type NestedArray, tensor } from './tensor.ts'

// `tensor()` writes nested arrays straight into storage, the last two levels in one loop. Its values and its errors are
// pinned here against the plain recursive flattening it replaces (a list of numbers, then a copy into the dtype), with
// Object.is on every element and the same message for every ragged input.

function shapeOf(values: NestedArray): number[] {
  const shape: number[] = []
  let level: NestedArray = values
  while (Array.isArray(level)) {
    shape.push(level.length)
    level = (level as readonly NestedArray[])[0] ?? 0
  }
  return shape
}

/** The flattening before: a depth-first walk that pushes every leaf, with the same checks. */
function flattenBefore(values: NestedArray, shape: readonly number[], depth: number, out: number[]): void {
  if (depth === shape.length) {
    if (typeof values === 'number') out.push(values)
    else if (typeof values === 'boolean') out.push(values ? 1 : 0)
    else throw new OmaiError('shape', 'ragged nested array: expected a number')
    return
  }
  if (!Array.isArray(values) || values.length !== shape[depth]) {
    throw new OmaiError('shape', `ragged nested array at depth ${depth}: expected length ${shape[depth]}`)
  }
  for (const v of values as readonly NestedArray[]) flattenBefore(v, shape, depth + 1, out)
}

function before(values: NestedArray, dtype: 'float64' | 'float32' | 'int32' | 'bool'): number[] | string {
  const flat: number[] = []
  try {
    flattenBefore(values, shapeOf(values), 0, flat)
  } catch (e) {
    return (e as Error).message
  }
  if (dtype === 'int32') return flat.map(toInt32)
  if (dtype === 'bool') return flat.map(toBool)
  if (dtype === 'float32') return Array.from(Float32Array.from(flat))
  return flat
}

function after(values: NestedArray, dtype: 'float64' | 'float32' | 'int32' | 'bool'): number[] | string {
  try {
    return Array.from(tensor(values, { dtype }).data)
  } catch (e) {
    return (e as Error).message
  }
}

const LEAVES: NestedArray[] = [0, -0, 1.5, -2, Number.NaN, Infinity, 1e40, 3e9, true, false]

/** A nested array of a random shape, sometimes made ragged (a short row, a missing level, a list where a number goes). */
const nested = fc
  .array(fc.integer({ min: 0, max: 4 }), { minLength: 1, maxLength: 4 })
  .chain((shape) =>
    fc.record({
      shape: fc.constant(shape),
      leaves: fc.array(fc.nat(LEAVES.length - 1), { minLength: 1, maxLength: 30 }),
      flaw: fc.nat(6),
      at: fc.nat(50),
    }),
  )
  .map(({ shape, leaves, flaw, at }) => {
    let k = 0
    const build = (depth: number): NestedArray => {
      if (depth === shape.length) return LEAVES[leaves[k++ % leaves.length] ?? 0] ?? 0
      const row: NestedArray[] = []
      for (let i = 0; i < (shape[depth] ?? 0); i++) row.push(build(depth + 1))
      return row
    }
    const value = build(0)
    // Break it in one place: drop the last element of some row, or put a list or a number where the other kind belongs.
    let seen = 0
    const breakIt = (v: NestedArray, depth: number): NestedArray => {
      if (!Array.isArray(v)) return flaw === 4 && seen++ === at % 7 ? [1] : v
      const items = (v as NestedArray[]).map((u) => breakIt(u, depth + 1))
      if (seen++ === at && depth > 0) {
        if (flaw === 1) return items.slice(0, -1)
        if (flaw === 2) return 3
        if (flaw === 3) return [...items, items[0] ?? 0]
      }
      return items
    }
    return flaw === 0 || flaw >= 5 ? value : breakIt(value, 0)
  })

describe('tensor() against the plain recursive flattening', () => {
  for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
    it(`${dtype}: the same values, and the same error for ragged input`, () => {
      fc.assert(
        fc.property(nested, (values) => {
          const got = after(values, dtype)
          const want = before(values, dtype)
          if (typeof want === 'string') expect(got).toBe(want)
          else {
            expect(typeof got).toBe('object')
            const g = got as number[]
            expect(g.length).toBe(want.length)
            for (let i = 0; i < want.length; i++)
              if (!Object.is(g[i], want[i])) expect.fail(`element ${i} is ${g[i]}, before ${want[i]}`)
          }
        }),
        { numRuns: 400 },
      )
    })
  }

  it('reports a short row of a matrix at the depth of the rows', () => {
    expect(() => tensor([[1, 2], [3]])).toThrow('ragged nested array at depth 1: expected length 2')
    expect(() => tensor([[1, 2], 3] as NestedArray)).toThrow('ragged nested array at depth 1: expected length 2')
    expect(() =>
      tensor([
        [[1], [2]],
        [[3], [4, 5]],
      ]),
    ).toThrow('ragged nested array at depth 2: expected length 1')
    expect(() => tensor([[1, [2]]] as NestedArray)).toThrow('ragged nested array: expected a number')
  })
})
