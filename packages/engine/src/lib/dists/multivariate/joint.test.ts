import { describe, expect, it } from 'vitest'
import { det, eigh } from '../../numerics/linalg/index.ts'
import { key } from '../../random/index.ts'
import {
  abs,
  add,
  diagonal,
  eye,
  item,
  matmul,
  max,
  mean,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { multivariateHypergeometric, normalInverseGamma } from './joint.ts'
import { randomCorrelation, randomOrthogonal, randomRotation, randomTable, randomUnitary } from './random-matrices.ts'
import { matrixStudentT, multivariateStudentT } from './student-t.ts'

const worst = (a: Value, b: Value): number => item(max(abs(sub(a, b))))

describe('multivariate and matrix Student t', () => {
  const shape = [
    [2, 0.6, 0.3],
    [0.6, 1.5, -0.2],
    [0.3, -0.2, 1],
  ]
  const t = multivariateStudentT(7, [1, -1, 0], { shape })

  it('splits into the marginal and the conditional', () => {
    const x = [0.4, 0.2, -1.3]
    const joint = item(t.logProb(x))
    const marginal = item(t.marginal([2]).logProb([-1.3]))
    const conditional = item(t.condition([2], [-1.3]).logProb([0.4, 0.2]))
    expect(joint).toBeCloseTo(marginal + conditional, 10)
  })

  it('draws with the covariance it claims', () => {
    const x = t.sample(key(1), [60_000]) as Tensor
    const centred = sub(x, mean(x, 0))
    const covariance = matmul(swapaxes(centred, 0, 1), centred)
    expect(worst(mean(x, 0), t.mean())).toBeLessThan(0.05)
    expect(worst(tensor(toFlat(covariance).map((v) => v / 60_000)), tensor(toFlat(t.covariance())))).toBeLessThan(0.15)
  })

  it('draws matrices with the entry variances it claims', () => {
    const law = matrixStudentT(
      9,
      [
        [1, 2],
        [3, 4],
      ],
      {
        row: [
          [2, 0.5],
          [0.5, 1],
        ],
        column: [
          [1, 0.3],
          [0.3, 2],
        ],
      },
    )
    const x = law.sample(key(2), [40_000]) as Tensor
    const m = mean(x, 0)
    expect(worst(m, law.mean())).toBeLessThan(0.05)
    expect(worst(mean(square(sub(x, m)), 0), law.variance())).toBeLessThan(0.05)
  })
})

describe('urns, tables and the normal-inverse-gamma', () => {
  it('draws colours that add up to the draws', () => {
    const urn = multivariateHypergeometric([5, 3, 2], 4)
    const x = urn.sample(key(3), [4000]) as Tensor
    expect(toFlat(sum(x, 1)).every((v) => v === 4)).toBe(true)
    expect(worst(mean(x, 0), urn.mean())).toBeLessThan(0.05)
  })

  it('draws tables with the margins given', () => {
    const law = randomTable([3, 5], [2, 4, 2])
    const x = law.sample(key(4), [3000]) as Tensor
    expect(worst(sum(x, 2), tensor([3, 5]))).toBe(0)
    expect(worst(sum(x, 1), tensor([2, 4, 2]))).toBe(0)
    expect(worst(mean(x, 0), law.mean())).toBeLessThan(0.06)
  })

  it('draws a mean and a variance together', () => {
    const law = normalInverseGamma(1, 2, 6, 5)
    const x = law.sample(key(5), [40_000]) as Tensor
    expect(worst(mean(x, 0), law.mean())).toBeLessThan(0.02)
  })
})

describe('random matrices', () => {
  it('is orthogonal, and a rotation has determinant one', () => {
    const q = randomOrthogonal(key(6), 4, [3]) as Tensor
    expect(q.shape).toEqual([3, 4, 4])
    expect(worst(matmul(swapaxes(q, -1, -2), q), eye(4))).toBeLessThan(1e-12)
    for (let k = 0; k < 8; k++) expect(item(det(randomRotation(key(k), 3)))).toBeCloseTo(1, 10)
    // Uniform on the group: every entry has mean square 1 / d and no preferred sign.
    const many = randomOrthogonal(key(7), 3, [2000]) as Tensor
    expect(worst(mean(square(many), 0), tensor(1 / 3))).toBeLessThan(0.03)
    expect(worst(mean(many, 0), tensor(0))).toBeLessThan(0.05)
  })

  it('is unitary', () => {
    const { re, im } = randomUnitary(key(8), 4)
    const real = add(matmul(swapaxes(re, 0, 1), re), matmul(swapaxes(im, 0, 1), im))
    const imaginary = sub(matmul(swapaxes(re, 0, 1), im), matmul(swapaxes(im, 0, 1), re))
    expect(worst(real, eye(4))).toBeLessThan(1e-12)
    expect(worst(imaginary, tensor(0))).toBeLessThan(1e-12)
  })

  it('keeps the spectrum of a random correlation matrix', () => {
    const spectrum = [0.1, 0.4, 0.9, 1.6, 2]
    for (let k = 0; k < 10; k++) {
      const c = randomCorrelation(key(k), spectrum)
      expect(worst(diagonal(c), tensor(1))).toBeLessThan(1e-12)
      expect(worst(c, swapaxes(c, 0, 1))).toBeLessThan(1e-12)
      expect(worst(eigh(c).eigenvalues, tensor(spectrum))).toBeLessThan(1e-9)
    }
    expect(() => randomCorrelation(key(0), [1, 2])).toThrow('sum')
  })
})
