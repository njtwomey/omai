import { describe, expect, it } from 'vitest'
import { matmul, mean, sub, tensor, toArray, toFlat, transpose, type Value } from '../tensor/index.ts'
import { coralTransform } from './feature-alignment.ts'

const source = [
  [1, 0.5],
  [-1, 0.2],
  [2, 1.4],
  [-2, -1.1],
  [0.5, 0.1],
  [-0.5, -0.3],
]
const target = [
  [3, 1],
  [-3, 2],
  [1, -1],
  [-1, 1.5],
  [2, 3.5],
  [-2, -2],
  [0, 0.5],
]

const rowsOf = (t: Value): number[][] => toArray(t) as number[][]

const covarianceOf = (rows: Value): number[][] => {
  const centred = sub(rows, mean(rows, 0, true))
  const c = matmul(transpose(centred), centred)
  return rowsOf(c).map((row) => row.map((v) => v / ((rows.shape[0] ?? 1) - 1)))
}

describe('coralTransform', () => {
  it('maps a single row once fitted', () => {
    // Scatter matrices 2 diag(4, 1) and 2 [[2, 1], [1, 2]] over four rows each.
    const a = Math.sqrt(1.5)
    const b = Math.sqrt(0.5)
    const fit = coralTransform(
      [
        [2, 0],
        [-2, 0],
        [0, 1],
        [0, -1],
      ],
      [
        [a, a],
        [-a, -a],
        [b, -b],
        [-b, b],
      ],
      { eps: 0 },
    )
    const [row] = toArray(fit.apply([[2, 1]])) as number[][]
    expect(row?.[0]).toBeCloseTo(Math.sqrt(3), 12)
    expect(row?.[1]).toBeCloseTo(Math.sqrt(3), 12)
    expect(() => fit.apply([[1, 2, 3]])).toThrow(/features/)
  })

  it('gives the aligned source the covariance of the target (eps zero)', () => {
    const { transformed } = coralTransform(source, target, { eps: 0 })
    const got = covarianceOf(transformed)
    const want = covarianceOf(tensor(target))
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) expect(got[i]?.[j]).toBeCloseTo(want[i]?.[j] ?? 0, 9)
  })

  it('is the ratio of standard deviations in one dimension', () => {
    const { transformed, matrix } = coralTransform([[1], [-1], [3], [-3]], [[2], [-2], [6], [-6]], { eps: 0 })
    expect(rowsOf(matrix)[0]?.[0]).toBeCloseTo(2, 12)
    const got = toFlat(transformed)
    const want = [2, -2, 6, -6]
    for (let i = 0; i < want.length; i++) expect(got[i]).toBeCloseTo(want[i] ?? 0, 12)
  })

  it('moves a source that already has the target covariance by the identity', () => {
    const m = rowsOf(coralTransform(target, target).matrix)
    expect(m[0]?.[0]).toBeCloseTo(1, 10)
    expect(m[0]?.[1]).toBeCloseTo(0, 10)
    expect(m[1]?.[1]).toBeCloseTo(1, 10)
  })

  it('shrinks the whitening with the ridge: the default eps 1 changes the result from eps 0', () => {
    const exact = rowsOf(coralTransform(source, target, { eps: 0 }).matrix)
    const ridge = rowsOf(coralTransform(source, target).matrix)
    expect(Math.abs((exact[0]?.[0] ?? 0) - (ridge[0]?.[0] ?? 0))).toBeGreaterThan(1e-3)
  })

  it('aligns means too on request, and aligns new source rows with the same matrix', () => {
    const plain = coralTransform(source, target, { eps: 0 })
    const moved = coralTransform(source, target, { eps: 0, matchMean: true })
    const movedMean = toFlat(mean(moved.transformed, 0))
    const targetMean = toFlat(mean(tensor(target), 0))
    for (let i = 0; i < 2; i++) expect(movedMean[i]).toBeCloseTo(targetMean[i] ?? 0, 10)
    expect(rowsOf(plain.apply(source))).toEqual(rowsOf(plain.transformed))
    expect(
      rowsOf(
        plain.apply([
          [1, 1],
          [2, 0],
        ]),
      ).length,
    ).toBe(2)
  })

  it('refuses a negative ridge and rows of a different width', () => {
    expect(() => coralTransform(source, target, { eps: -1 })).toThrow(/non-negative/)
    expect(() => coralTransform(source, [[1], [2], [3]])).toThrow(/2 features, target 1/)
  })
})
