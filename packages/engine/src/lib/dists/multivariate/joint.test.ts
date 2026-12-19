import { describe, expect, it } from 'vitest'
import { det, eigh, haarOrthogonal } from '../../numerics/linalg/index.ts'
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
import { bijectorForSupport } from '../bijectors/unconstrain.ts'
import { inSupport } from '../distribution.ts'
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

describe('the support of the normal-inverse-gamma', () => {
  it('is a (real, positive) pair: a sampler moves the variance on its log', () => {
    const law = normalInverseGamma(0, 1, 2, 3)
    expect(law.support.kind).toBe('product')
    expect(
      toFlat(
        inSupport(law.support, [
          [0, 1],
          [-4, 0.5],
          [0, -1],
          [0, 0],
        ]),
      ),
    ).toEqual([1, 1, 0, 0])
    expect(toFlat(law.logProb([0, -1]))).toEqual([Number.NEGATIVE_INFINITY])
    const b = bijectorForSupport(law.support)
    // Any unconstrained pair maps to a positive variance, and back.
    const y = b.forward([
      [3, -2],
      [-1, 4],
    ])
    expect(toFlat(y)[1]).toBeGreaterThan(0)
    expect(
      worst(
        b.inverse(y),
        tensor([
          [3, -2],
          [-1, 4],
        ]),
      ),
    ).toBeLessThan(1e-12)
    // The log-determinant is that of exp on the second coordinate.
    expect(
      toFlat(
        b.forwardLogDetJacobian([
          [3, -2],
          [-1, 4],
        ]),
      ),
    ).toEqual([-2, 4])
  })
})

describe('the random matrices share one shape and one sampler', () => {
  it('take a sample shape, every one of them', () => {
    expect(randomOrthogonal(key(1), 3, [2]).shape).toEqual([2, 3, 3])
    expect(randomRotation(key(1), 3, [2]).shape).toEqual([2, 3, 3])
    const u = randomUnitary(key(1), 3, [4, 2])
    expect([u.re.shape, u.im.shape]).toEqual([
      [4, 2, 3, 3],
      [4, 2, 3, 3],
    ])
    const c = randomCorrelation(key(2), [2, 0.7, 0.3], [5])
    expect(c.shape).toEqual([5, 3, 3])
    expect(toFlat(diagonal(c, 0, -2, -1)).every((v) => Math.abs(v - 1) < 1e-12)).toBe(true)
  })

  it('draw the Haar orthogonal matrix of numerics/linalg', () => {
    expect(worst(randomOrthogonal(key(7), 4), haarOrthogonal(key(7), 4))).toBe(0)
  })
})

describe('the multivariate hypergeometric sampler', () => {
  it('draws colour by colour, with the right mean and every row summing to the draws', () => {
    const law = multivariateHypergeometric([5, 10, 3], 6)
    const s = law.sample(key(2), [20000])
    expect(toFlat(sum(s, -1)).every((v) => v === 6)).toBe(true)
    expect(worst(mean(s, 0), law.mean())).toBeLessThan(0.03)
    // A large urn costs the draws, not the balls.
    expect(multivariateHypergeometric([1e6, 2e6], 10).sample(key(4), [100]).shape).toEqual([100, 2])
  })
})
