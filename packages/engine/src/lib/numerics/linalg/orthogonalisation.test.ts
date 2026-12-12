import { describe, expect, it } from 'vitest'
import { toArray, toFlat } from '../../tensor/index.ts'
import { orth, subspaceAngles } from './orthogonalisation.ts'

const angles = (a: number[][], b: number[][]): number[] => Array.from(toFlat(subspaceAngles(a, b)))

describe('subspaceAngles', () => {
  it('gives the angle between two lines in the plane', () => {
    const t = 0.3
    expect(angles([[1], [0]], [[Math.cos(t)], [Math.sin(t)]])[0]).toBeCloseTo(t, 14)
  })

  it('keeps the relative accuracy of a tiny angle, which the arccosine of the cosine loses', () => {
    const t = 1e-9
    const got = angles([[1], [0]], [[Math.cos(t)], [Math.sin(t)]])[0] as number
    expect(Math.abs(got / t - 1)).toBeLessThan(1e-6)
    // The cosine of 1e-9 rounds to 1, so the arccosine route returns 0 or about 1.5e-8.
    expect(Math.acos(Math.min(1, Math.cos(t)))).not.toBeCloseTo(t, 12)
  })

  it('finds a pair of rotations between two planes of R^4, largest first', () => {
    const [a, b] = [0.2, 0.9]
    const e = [
      [1, 0],
      [0, 1],
      [0, 0],
      [0, 0],
    ]
    const rotated = [
      [Math.cos(a), 0],
      [0, Math.cos(b)],
      [Math.sin(a), 0],
      [0, Math.sin(b)],
    ]
    const got = angles(e, rotated)
    expect(got[0]).toBeCloseTo(b, 13)
    expect(got[1]).toBeCloseTo(a, 13)
  })

  it('does not depend on the basis, the order of the arguments or a repeated column', () => {
    const a = [
      [1, 2],
      [0, 1],
      [3, 0],
      [1, 1],
    ]
    const b = [
      [0, 1],
      [1, 1],
      [1, 0],
      [2, -1],
    ]
    const mixed = a.map(([p, q]) => [(p as number) + 2 * (q as number), 3 * (q as number) - (p as number)])
    const repeated = a.map(([p, q]) => [p as number, q as number, p as number])
    const reference = angles(a, b)
    for (const other of [angles(mixed, b), angles(b, a), angles(repeated, b)])
      for (const [i, v] of reference.entries()) expect(other[i]).toBeCloseTo(v, 12)
  })

  it('returns the cosines of the singular values of Qa^T Qb when the angles are not small', () => {
    const a = [
      [1, 0],
      [0, 1],
      [1, 1],
      [0, 2],
      [1, 0],
    ]
    const b = [
      [0, 1],
      [1, -1],
      [2, 0],
      [0, 0],
      [1, 3],
    ]
    const qa = toArray(orth(a)) as number[][]
    const qb = toArray(orth(b)) as number[][]
    // The 2 x 2 matrix Qa^T Qb written out; the singular values of a 2 x 2 matrix from its Frobenius norm and determinant.
    const m = [0, 1].map((i) =>
      [0, 1].map((j) => qa.reduce((s, row, r) => s + (row[i] as number) * ((qb[r] as number[])[j] as number), 0)),
    )
    const frob = m.flat().reduce((s, v) => s + v * v, 0)
    const det = (m[0]?.[0] as number) * (m[1]?.[1] as number) - (m[0]?.[1] as number) * (m[1]?.[0] as number)
    const disc = Math.sqrt(Math.max(0, frob * frob - 4 * det * det))
    const cosines = [Math.sqrt((frob + disc) / 2), Math.sqrt((frob - disc) / 2)]
    const got = angles(a, b)
    expect(got[0]).toBeCloseTo(Math.acos(cosines[1] as number), 10)
    expect(got[1]).toBeCloseTo(Math.acos(cosines[0] as number), 10)
  })

  it('is zero between a line and a plane that contains it, and a right angle between orthogonal spaces', () => {
    expect(
      angles(
        [[1], [0], [0]],
        [
          [1, 0],
          [0, 1],
          [0, 0],
        ],
      ),
    ).toEqual([0])
    expect(
      angles(
        [[1], [0], [0]],
        [
          [0, 0],
          [1, 0],
          [0, 1],
        ],
      )[0],
    ).toBeCloseTo(Math.PI / 2, 15)
  })

  it('rejects matrices with different numbers of rows', () => {
    expect(() => subspaceAngles([[1], [0]], [[1], [0], [0]])).toThrow(/rows/)
  })
})
