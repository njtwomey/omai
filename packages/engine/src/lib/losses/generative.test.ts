import { describe, expect, it } from 'vitest'
import { expectConformant } from '../../testing/check.ts'
import { grad } from '../autodiff/index.ts'
import { key } from '../random/index.ts'
import {
  add,
  item,
  matmul,
  mean,
  mul,
  relu,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  tanh,
  tensor,
  toArray,
  type Value,
} from '../tensor/index.ts'
import * as L from './index.ts'

const real = tensor([0.3, -1.2, 2, 0.7])
const fake = tensor([0.5, 0.15, -0.7, 1.9])

describe('generative-model losses', () => {
  for (const objective of ['minimax', 'non-saturating', 'wasserstein', 'hinge', 'least-squares'] as const) {
    it(`differentiates the ${objective} objectives`, () => {
      expectConformant((r: Value, f: Value) => L.discriminatorLoss(r, f, { objective }), [real, fake])
      expectConformant((f: Value) => L.generatorLoss(f, { objective }), [fake])
    })
  }

  it('differentiates the gradient penalties in the critic parameters (second order)', () => {
    const xr = tensor([
      [0.2, -0.5],
      [1, 0.3],
      [-0.4, 0.8],
    ])
    const xf = tensor([
      [0.9, 0.1],
      [-1, 0.2],
      [0.3, -0.6],
    ])
    const w = tensor([
      [0.5, -1, 0.3],
      [0.2, 0.8, -0.4],
    ])
    const v = tensor([1, -0.5, 0.7])
    const critic = (ww: Value) => (x: Value) => matmul(tanh(matmul(x, ww)), v)
    expectConformant((ww: Value) => L.gradientPenalty(critic(ww), xr, xf, { alpha: [0.2, 0.5, 0.9] }), [w])
    expectConformant((ww: Value) => L.r1Penalty(critic(ww), xr), [w])
    // With a key, the interpolation is reproducible.
    const a = item(L.gradientPenalty(critic(w), xr, xf, { key: key(3) }))
    expect(item(L.gradientPenalty(critic(w), xr, xf, { key: key(3) }))).toBe(a)
    expect(() => L.gradientPenalty(critic(w), xr, xf)).toThrow()
  })

  it('has a finite gradient where the input gradient of the critic is zero at every interpolate', () => {
    // A ReLU critic whose units are all off at the interpolates: its input gradient is exactly zero, so the penalty is
    // weight (0 - 1)^2 and the derivative of a norm at zero is the subgradient 0, not 0 times infinity.
    const xr = tensor([
      [0.2, 0.5],
      [1, 0.3],
    ])
    const xf = tensor([
      [0.9, 0.1],
      [0.4, 0.6],
    ])
    const dead = (w: Value) => (x: Value) => sum(relu(matmul(x, w)), 1)
    const w = tensor([
      [-1, -0.5],
      [-0.3, -1],
    ])
    expect(item(L.gradientPenalty(dead(w), xr, xf, { alpha: [0.3, 0.8] }))).toBe(10)
    const g = grad((ww: Value) => L.gradientPenalty(dead(ww), xr, xf, { alpha: [0.3, 0.8] }))(w)
    expect(toArray(g)).toEqual([
      [0, 0],
      [0, 0],
    ])
  })

  it('is the old penalty, value and gradient, wherever the input gradient is not zero', () => {
    const xr = tensor([
      [0.2, -0.5],
      [1, 0.3],
      [-0.4, 0.8],
    ])
    const xf = tensor([
      [0.9, 0.1],
      [-1, 0.2],
      [0.3, -0.6],
    ])
    const w = tensor([
      [0.5, -1, 0.3],
      [0.2, 0.8, -0.4],
    ])
    const v = tensor([1, -0.5, 0.7])
    const critic = (ww: Value) => (x: Value) => matmul(tanh(matmul(x, ww)), v)
    const alpha = tensor([0.2, 0.5, 0.9])
    // The penalty as it was written: the square root of the squared input-gradient norms.
    const before = (ww: Value): Value => {
      const a = reshape(alpha, [3, 1])
      const x = add(mul(a, xr), mul(sub(1, a), xf))
      const g = reshape(grad((u: Value) => sum(critic(ww)(u)))(x), [3, -1])
      return mul(mean(square(sub(sqrt(sum(square(g), 1)), 1))), 10)
    }
    const after = (ww: Value): Value => L.gradientPenalty(critic(ww), xr, xf, { alpha })
    expect(item(after(w))).toBe(item(before(w)))
    expect(toArray(grad(after)(w))).toEqual(toArray(grad(before)(w)))
  })

  it('differentiates the ELBO terms', () => {
    const mu = tensor([
      [0.3, -1],
      [0.5, 0.2],
    ])
    const s = tensor([
      [0.1, -0.4],
      [0.6, 0],
    ])
    expectConformant((m: Value, ls: Value) => L.gaussianKl(m, ls), [mu, s])
    expectConformant(
      (l: Value) =>
        L.bernoulliLogLikelihood(l, [
          [1, 0],
          [0.3, 1],
        ]),
      [mu],
    )
    expectConformant(
      (m: Value, ls: Value) =>
        L.gaussianLogLikelihood(
          m,
          [
            [1, 0],
            [0.3, 1],
          ],
          { logVariance: ls },
        ),
      [mu, s],
    )
    expectConformant((w: Value) => L.importanceWeightedBound(w), [mu])
    // One importance sample is the ELBO.
    expect(item(L.importanceWeightedBound([[-2.5], [-1]]))).toBeCloseTo(1.75, 15)
  })

  it('differentiates the score, diffusion and flow objectives', () => {
    const pred = tensor([
      [0.3, -1],
      [0.5, 0.2],
    ])
    expectConformant(
      (p: Value) =>
        L.denoisingScoreMatching(
          p,
          [
            [1, -1],
            [0.5, 2],
          ],
          [0.5, 2],
        ),
      [pred],
    )
    expectConformant(
      (p: Value) =>
        L.diffusionLoss(
          p,
          [
            [1, 0],
            [0, 1],
          ],
          [
            [0.2, 0.3],
            [1, -1],
          ],
          0.8,
          0.6,
          { parameterisation: 'v' },
        ),
      [pred],
    )
    expectConformant(
      (p: Value) =>
        L.flowMatching(
          p,
          [
            [1, 0],
            [0, 1],
          ],
          [
            [0.2, 0.3],
            [1, -1],
          ],
        ),
      [pred],
    )
    // The velocity of the straight path is constant along it.
    const path = L.flowMatchingPath([[1, 2]], [[3, -1]], [0.7])
    expect(item(L.flowMatching(path.velocity, [[1, 2]], [[3, -1]]))).toBe(0)
  })

  it('gives the epsilon, x0 and v targets of a diffusion step', () => {
    const x0 = [1, -2]
    const eps = [0.5, 0.25]
    expect(toArray(L.diffusionTarget('epsilon', x0, eps, 0.6, 0.8))).toEqual([0.5, 0.25])
    expect(toArray(L.diffusionTarget('x0', x0, eps, 0.6, 0.8))).toEqual([1, -2])
    // v = alpha eps - sigma x0 (Salimans and Ho, 2022).
    const v = toArray(L.diffusionTarget('v', x0, eps, 0.6, 0.8)) as number[]
    expect(v[0]).toBeCloseTo(0.6 * 0.5 - 0.8 * 1, 15)
    expect(v[1]).toBeCloseTo(0.6 * 0.25 + 0.8 * 2, 15)
  })
})
