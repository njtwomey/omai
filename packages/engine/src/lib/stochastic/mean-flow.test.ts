import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { key, normal } from '../random/index.ts'
import { add, div, full, item, mean, mul, sqrt, square, sub, tensor, toFlat, type Value } from '../tensor/index.ts'
import * as D from './index.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))

/** The exact average velocity of the straight path from N(0, 1) to N(mu, s^2): x_t = b mu + sd_t (x_r - b_r mu) / sd_r. */
const mu = 1.5
const s = 0.4
const sd = (tau: Value): Value => sqrt(add(square(sub(1, tau)), mul(square(tau), s * s)))
const exactU: D.MeanFlowModel = (x, r, t) => {
  const end = add(mul(t, mu), div(mul(sd(t), sub(x, mul(r, mu))), sd(r)))
  return div(sub(end, x), sub(t, r))
}
/** Its marginal velocity at (x, r): b' mu + (a a' + b b' s^2) (x - b mu) / (a^2 + b^2 s^2) with a = 1 - r, b = r. */
const exactV = (x: Value, r: Value): Value => {
  const gain = div(add(mul(sub(1, r), -1), mul(r, s * s)), square(sd(r)))
  return add(mu, mul(gain, sub(x, mul(r, mu))))
}

describe('meanFlowTarget', () => {
  const x = tensor([[-0.5], [0.4], [1.3]])

  it('is the model itself when the model is the exact average velocity and v the exact marginal velocity', () => {
    for (const [r, t] of [
      [0.2, 0.9],
      [
        [0.1, 0.4, 0.6],
        [0.5, 0.8, 1],
      ],
    ] as const) {
      const rc = typeof r === 'number' ? full([3, 1], r) : tensor(r.map((v) => [v]))
      const tc = typeof t === 'number' ? full([3, 1], t) : tensor(t.map((v) => [v]))
      const target = flat(D.meanFlowTarget(exactU, x, exactV(x, rc), r, t))
      for (const [i, v] of flat(exactU(x, rc, tc)).entries()) expect(target[i]).toBeCloseTo(v, 9)
    }
  })

  it('adds (t - r)(v . grad_x u + d_r u) to v: the derivative of a linear model by hand', () => {
    // u = 2 x + 3 r + 5 t has grad_x u = 2 and d_r u = 3.
    const model: D.MeanFlowModel = (px, pr, pt) => add(add(mul(px, 2), mul(pr, 3)), mul(pt, 5))
    const v = tensor([[1], [-2], [0.5]])
    const target = flat(D.meanFlowTarget(model, x, v, [0.1, 0.2, 0.3], [0.5, 0.9, 0.4]))
    const [r, t] = [
      [0.1, 0.2, 0.3],
      [0.5, 0.9, 0.4],
    ]
    for (const [i, vi] of flat(v).entries()) {
      const gap = (t[i] ?? 0) - (r[i] ?? 0)
      expect(target[i]).toBeCloseTo(vi + gap * (2 * vi + 3), 12)
    }
  })

  it('is the velocity when the model has no derivative, and carries no gradient of its own', () => {
    const v = tensor([[1], [-2], [0.5]])
    expect(flat(D.meanFlowTarget((px) => full(px.shape, 3), x, v, 0.2, 0.9))).toEqual(flat(v))
    const target = (c: Value): Value => D.meanFlowTarget((px, pr) => mul(add(px, pr), c), x, v, 0.2, 0.9)
    expect(item(grad((c: Value) => mean(target(c)))(tensor(2)))).toBe(0)
  })

  it('differentiates a network exactly: the jvp agrees with central differences along (v, 1)', () => {
    const net = D.meanFlowNetwork({ dim: 2, hidden: [6], key: key(3) })
    const model = net.model(net.module.params)
    const [px, v] = [
      tensor([
        [0.2, -0.4],
        [1, 0.3],
      ]),
      tensor([
        [0.5, 1],
        [-1, 0.2],
      ]),
    ]
    const [r, t, h] = [0.3, 0.8, 1e-5]
    const target = flat(D.meanFlowTarget(model, px, v, r, t))
    const along = (sign: number): number[] =>
      flat(model(add(px, mul(v, sign * h)), full([2, 1], r + sign * h), full([2, 1], t)))
    const [up, down] = [along(1), along(-1)]
    for (const [i, vi] of flat(v).entries())
      expect(target[i]).toBeCloseTo(vi + (t - r) * (((up[i] ?? 0) - (down[i] ?? 0)) / (2 * h)), 6)
  })
})

describe('meanFlowLoss', () => {
  const x0 = tensor([[0.5], [-1]])
  const x1 = tensor([[2], [1]])

  it('is the mean squared error to the path velocity for a model without derivatives', () => {
    // v = x1 - x0 = [1.5, 2]; a constant model c gives mean (c - v)^2.
    const c = 1.2
    expect(item(D.meanFlowLoss((px) => full(px.shape, c), x0, x1, 0.25, 0.75))).toBeCloseTo(
      ((c - 1.5) ** 2 + (c - 2) ** 2) / 2,
      14,
    )
  })

  it('is flow matching when r = t: the average velocity over an empty interval is the velocity', () => {
    const model: D.MeanFlowModel = (px, pr) => add(mul(px, 0.7), pr)
    const [r] = [0.4]
    const xr = add(mul(x0, 1 - r), mul(x1, r))
    const want = mean(square(sub(model(xr, full([2, 1], r), full([2, 1], r)), sub(x1, x0))))
    expect(item(D.meanFlowLoss(model, x0, x1, r, r))).toBeCloseTo(item(want), 14)
  })

  it('differentiates the model but not its target: the gradient in a scale c of u = c x', () => {
    // u = c x: target T = v + (t - r) c v is held at c, so dL/dc = mean 2 (c x_r - T) x_r.
    const [r, t, c] = [0.2, 0.9, 0.6]
    const xr = flat(add(mul(x0, 1 - r), mul(x1, r)))
    const v = flat(sub(x1, x0))
    const want = xr.reduce((a, xi, i) => a + 2 * (c * xi - ((v[i] ?? 0) + (t - r) * c * (v[i] ?? 0))) * xi, 0) / 2
    const loss = (cv: Value): Value => D.meanFlowLoss((px) => mul(px, cv), x0, x1, r, t)
    expect(item(grad(loss)(tensor(c)))).toBeCloseTo(want, 12)
  })

  it('reads the path: trigonometric pairs move along the quarter circle', () => {
    const loss = item(D.meanFlowLoss((px) => full(px.shape, 0), [[1, 0]], [[0, 1]], 0, 0.5, { path: 'trigonometric' }))
    // At r = 0 the velocity is (0, pi/2) times... (-sin 0 * pi/2 * x0 + cos 0 * pi/2 * x1) = (0, pi / 2); loss = mean of its squares.
    expect(loss).toBeCloseTo((Math.PI / 2) ** 2 / 2, 12)
  })
})

describe('shortcutTarget', () => {
  it('averages the velocity and the velocity after the half step: s = x moves 1 to 1.5, so (1 + 1.5) / 2', () => {
    expect(flat(D.shortcutTarget((px) => mul(px, 1), [[1]], 0, 1))).toEqual([1.25])
  })

  it('takes a time and a step per sample', () => {
    const model: D.ShortcutModel = (px, t, d) => {
      const [tt, dd] = [typeof t === 'number' ? [t] : t, typeof d === 'number' ? [d] : d]
      return add(mul(px, tensor(tt.map((v) => [v + 1]))), tensor(dd.map((v) => [v])))
    }
    const x = tensor([[1], [2]])
    const together = flat(D.shortcutTarget(model, x, [0, 0.5], [1, 0.5]))
    for (const [i, [t, d]] of (
      [
        [0, 1],
        [0.5, 0.5],
      ] as const
    ).entries()) {
      const alone = flat(D.shortcutTarget(model, tensor([[flat(x)[i] ?? 0]]), t, d))[0]
      expect(together[i]).toBeCloseTo(alone ?? Number.NaN, 14)
    }
  })

  it('is the velocity itself for a constant-velocity flow, whatever the step', () => {
    expect(flat(D.shortcutTarget((px) => full(px.shape, 0.7), [[0], [3]], 0.2, 0.5))).toEqual([0.7, 0.7])
  })

  it('carries no gradient', () => {
    expect(item(grad((c: Value) => mean(D.shortcutTarget((px) => mul(px, c), [[1], [2]], 0, 1)))(tensor(2)))).toBe(0)
  })
})

describe('meanFlowNetwork', () => {
  it('maps points and a pair of times to a velocity of the same size, with the weights of an MLP over [x, r, t]', () => {
    const net = D.meanFlowNetwork({ dim: 2, hidden: [8], key: key(1) })
    expect(net.module.parameterCount()).toBe(4 * 8 + 8 + 8 * 2 + 2)
    const out = net.model(net.module.params)(normal(key(1), [3, 2]), full([3, 1], 0.1), full([3, 1], 0.7))
    expect(out.shape).toEqual([3, 2])
  })
})
