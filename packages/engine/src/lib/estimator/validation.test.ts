import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { type Tensor, tensor, zeros } from '../tensor/index.ts'
import { type MatrixCheckOptions, matrixView } from './validation.ts'

/** The earlier check, entry by entry: the message of the first entry the options refuse, or undefined. */
function reference(data: ArrayLike<number>, d: number, who: string, options: MatrixCheckOptions): string | undefined {
  for (let i = 0; i < data.length; i++) {
    const v = data[i] ?? 0
    if (Number.isNaN(v) && options.allowNaN !== true)
      return `${who}: NaN at row ${Math.floor(i / d)}, column ${i % d} (impute first)`
    if (!Number.isNaN(v) && !Number.isFinite(v) && options.allowInfinite !== true)
      return `${who}: infinite value at row ${Math.floor(i / d)}, column ${i % d}`
  }
  return undefined
}

/** The message matrixView throws for a value error, or undefined when it returns. */
function message(x: Tensor, options: MatrixCheckOptions): string | undefined {
  try {
    matrixView(x, 'check', options)
    return undefined
  } catch (e) {
    if (e instanceof OmaiError && e.code === 'value') return e.message
    throw e
  }
}

const OPTIONS: MatrixCheckOptions[] = [
  {},
  { allowNaN: true },
  { allowInfinite: true },
  { allowNaN: true, allowInfinite: true },
]

describe('matrixView', () => {
  it('reads a matrix as a view of its storage, with its rows and columns', () => {
    const t = tensor([
      [1, 2, 3],
      [4, 5, 6],
    ])
    const v = matrixView(t, 'demo')
    expect([v.n, v.d]).toEqual([2, 3])
    expect(v.data).toBe(t.data)
    // Another dtype is read as a float64 copy.
    const ints = tensor([[1, 2]], { dtype: 'int32' })
    const w = matrixView(ints, 'demo')
    expect(w.data).toBeInstanceOf(Float64Array)
    expect(Array.from(w.data)).toEqual([1, 2])
  })

  it('checks the shape before the values', () => {
    expect(() => matrixView(tensor([1, Number.NaN]), 'demo')).toThrow(/2-D/)
    expect(() => matrixView(tensor([[1, Number.NaN]]), 'demo', { nFeatures: 3 })).toThrow(/3 features/)
    expect(() => matrixView(zeros([0, 2]), 'demo')).toThrow(/at least 1 samples/)
  })

  it('names the first entry the options refuse, in a small and in a large matrix', () => {
    for (const rows of [3, 100]) {
      const d = 4
      const t = zeros([rows, d]) as Tensor<'float64'>
      // An infinity at entry 7 and a NaN at entry 9 (and later ones of each).
      t.data[7] = Number.POSITIVE_INFINITY
      t.data[9] = Number.NaN
      t.data[11] = Number.NEGATIVE_INFINITY
      expect(message(t, {})).toBe('check: infinite value at row 1, column 3')
      expect(message(t, { allowInfinite: true })).toBe('check: NaN at row 2, column 1 (impute first)')
      expect(message(t, { allowNaN: true })).toBe('check: infinite value at row 1, column 3')
      expect(message(t, { allowNaN: true, allowInfinite: true })).toBeUndefined()
      // The same tensor again, in another order of options: what was found the first time serves them all.
      expect(message(t, { allowInfinite: true })).toBe('check: NaN at row 2, column 1 (impute first)')
      expect(message(t, {})).toBe('check: infinite value at row 1, column 3')
    }
  })

  it('agrees with the entry-by-entry check on random matrices, on the first call and on repeats', () => {
    let state = 99
    const next = (): number => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0
      return state / 4294967296
    }
    for (let trial = 0; trial < 60; trial++) {
      const n = 2 + Math.floor(next() * 150)
      const d = 1 + Math.floor(next() * 5)
      const t = zeros([n, d]) as Tensor<'float64'>
      for (let i = 0; i < n * d; i++) t.data[i] = next()
      // Some matrices are clean; the others get a few NaNs and infinities at random places.
      const spoiled = trial % 3 === 0 ? 0 : 1 + Math.floor(next() * 3)
      for (let s = 0; s < spoiled; s++) {
        t.data[Math.floor(next() * n * d)] =
          next() < 0.5 ? Number.NaN : next() < 0.5 ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY
      }
      for (const options of [...OPTIONS, ...OPTIONS]) {
        expect(message(t, options)).toBe(reference(t.data, d, 'check', options))
      }
    }
  })

  it('looks at a tensor again only when it is another tensor', () => {
    const t = zeros([40, 10]) as Tensor<'float64'>
    expect(message(t, {})).toBeUndefined()
    // A different tensor with the same numbers but one bad entry is checked on its own.
    const u = zeros([40, 10]) as Tensor<'float64'>
    u.data[399] = Number.NaN
    expect(message(u, {})).toBe('check: NaN at row 39, column 9 (impute first)')
    expect(message(t, {})).toBeUndefined()
  })
})
