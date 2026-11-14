import { describe, expect, it } from 'vitest'
import { grad, hessian, jvp } from '../../autodiff/index.ts'
import { sum, tensor, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { det, norm } from './basics.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
function expectClose(got: readonly number[], want: readonly number[], tol = 1e-12): void {
  expect(got.length).toBe(want.length)
  want.forEach((w, i) => {
    expect(Math.abs((got[i] ?? Number.NaN) - w)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(w)))
  })
}
const gradDet = (a: Value): Value => grad((m: Value) => sum(det(m)))(a)

describe('the gradient of det at a singular matrix is the cofactor matrix', () => {
  it('the review reproduction: [[1, 2], [2, 4]] gives [[4, -2], [-2, 1]]', () => {
    expectClose(
      flat(
        gradDet(
          tensor([
            [1, 2],
            [2, 4],
          ]),
        ),
      ),
      [4, -2, -2, 1],
    )
    expectClose(
      flat(
        det(
          tensor([
            [1, 2],
            [2, 4],
          ]),
        ),
      ),
      [0],
    )
  })

  it('a rank n-1 matrix of order 3 has the closed-form cofactors, a rank n-2 matrix a zero gradient', () => {
    const rank2 = tensor([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ])
    expectClose(flat(gradDet(rank2)), [-3, 6, -3, 6, -12, 6, -3, 6, -3])
    const rank1 = tensor([
      [1, 2, 3],
      [2, 4, 6],
      [3, 6, 9],
    ])
    expectClose(flat(gradDet(rank1)), [0, 0, 0, 0, 0, 0, 0, 0, 0])
    expectClose(flat(gradDet(tensor([[0]]))), [1])
    expectClose(
      flat(
        gradDet(
          tensor([
            [0, 0],
            [0, 0],
          ]),
        ),
      ),
      [0, 0, 0, 0],
    )
  })

  it('a batch with one singular matrix does not fail the others', () => {
    const batch = tensor([
      [
        [2, 1],
        [1, 3],
      ],
      [
        [1, 2],
        [2, 4],
      ],
      [
        [4, 0],
        [0, 0.5],
      ],
    ])
    expectClose(flat(det(batch)), [5, 0, 2])
    // det 5 with A^-T = [[3, -1], [-1, 2]] / 5; the second is singular; the third is diagonal
    expectClose(flat(gradDet(batch)), [3, -1, -1, 2, 4, -2, -2, 1, 0.5, 0, 0, 4])
  })

  it('has the forward-mode derivative <cofactors, t> and the Hessian of ad - bc', () => {
    const a = tensor([
      [1, 2],
      [2, 4],
    ])
    expectClose(
      flat(
        jvp(
          (m: Value) => det(m),
          a,
          tensor([
            [1, 0],
            [0, 1],
          ]),
        ).tangent,
      ),
      [4 + 1],
    )
    expectClose(flat(hessian((m: Value) => sum(det(m)))(a)), [0, 0, 0, 1, 0, 0, -1, 0, 0, -1, 0, 0, 1, 0, 0, 0])
  })

  it('leaves the non-singular gradient as the cofactors det A * A^{-T}', () => {
    const a = tensor([
      [2, 1, 0],
      [1, 3, 1],
      [0, 1, 4],
    ])
    // det = 2 (12 - 1) - 1 (4 - 0) = 18; cofactors of a symmetric matrix are symmetric
    expectClose(flat(gradDet(a)), [11, -4, 1, -4, 8, -2, 1, -2, 5])
  })
})

describe('the Frobenius norm at the zero matrix', () => {
  it('has the subgradient 0, as the tensor norm does, and a finite gradient at scale', () => {
    expectClose(flat(grad((m: Value) => norm(m, 'fro'))(zeros([2, 2]))), [0, 0, 0, 0])
    expectClose(flat(grad((m: Value) => norm(m))(zeros([2, 2]))), [0, 0, 0, 0])
    const big = tensor([
      [3e200, 0],
      [0, 4e200],
    ])
    expectClose(flat(grad((m: Value) => norm(m, 'fro'))(big)), [0.6, 0, 0, 0.8])
  })
})
