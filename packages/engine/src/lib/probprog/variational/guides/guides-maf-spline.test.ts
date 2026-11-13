// The masked autoregressive flow guide and the neural spline flow guide. The layers are checked as maps: invertible, with the
// log-determinant of the Jacobian equal to the log of the absolute determinant of the Jacobian found by central differences of
// the forward map (to 1e-8), at random parameters and random inputs, inside and outside the spline's interval; the identity at
// the start; finite and bounded at parameters a thousand times too large, where the unbounded affine coupling layer overflows.
// The guides are checked as fits: they recover a Gaussian posterior, and on Haario's banana (a curved ridge with known exact
// density) the spline flow ends with a smaller gap to the log evidence than the full-rank Gaussian and recovers the curvature,
// the moments of the reference taken by quadrature.
import { describe, expect, it } from 'vitest'
import { jacobian } from '../../../autodiff/index.ts'
import { bijectors, normal } from '../../../dists/index.ts'
import { slogdet } from '../../../numerics/linalg/index.ts'
import { adam } from '../../../optim/index.ts'
import { foldIn, key, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  div,
  exp,
  eye,
  full,
  item,
  linspace,
  mul,
  primalOf,
  reshape,
  square,
  stack,
  sub,
  sum,
  take,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { importanceBound } from '../diagnostics/importance-bound.ts'
import { svi } from '../engines/svi.ts'
import { stlElbo } from '../estimators/elbo-extra.ts'
import { autoMultivariateNormal } from './guides.ts'
import type { FlowGet } from './guides-flow-parts.ts'
import { autoMafNormal, boundedLogScale, mafFlowLayers } from './guides-maf.ts'
import { autoSplineFlowNormal, splineFlowLayers } from './guides-spline.ts'

/** A reader that makes every parameter of a layer a normal draw of its own shape, `scale` times a standard normal. */
const randomParameters =
  (seed: number, scale: number): FlowGet =>
  (name, init) => {
    const shape = init(key(0)).shape
    const hash = [...name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 1_000_003, 7)
    return mul(normalDraws(foldIn(key(seed), hash), shape), scale)
  }

/**
 * log |det J| of a map at x, the Jacobian J[i, j] = d f_i / d x_j found column by column with the five-point central stencil
 * (-f(x + 2h) + 8 f(x + h) - 8 f(x - h) + f(x - 2h)) / 12h, whose error is of order h^4 (far below 1e-8 at h = 1e-4 for a map whose fifth derivative is in the thousands).
 */
function finiteDifferenceLogDet(f: (x: Value) => Value, x: Value, h = 1e-4): number {
  const d = x.shape[0] ?? 0
  const columns = Array.from({ length: d }, (_, j) => {
    const e = mul(take(eye(d), j), h)
    const near = sub(f(add(x, e)), f(sub(x, e)))
    const far = sub(f(add(x, mul(e, 2))), f(sub(x, mul(e, 2))))
    return div(sub(mul(near, 8), far), 12 * h)
  })
  return item(slogdet(stack(columns, 1)).logabsdet)
}

const maxAbs = (v: Value): number => Math.max(...toFlat(primalOf(v)).map(Math.abs))

describe('the masked autoregressive layers', () => {
  const chainOf = (D: number, seed: number, scale: number) =>
    bijectors.chain(mafFlowLayers({ numFlows: 2, hiddenDim: 7 })(D, randomParameters(seed, scale)))

  it('invert and have the log-determinant of their Jacobian, to 1e-8, at random parameters and inputs', () => {
    for (const D of [2, 3, 5]) {
      const layer = chainOf(D, D, 3)
      for (const s of [1, 2, 3]) {
        const x = normalDraws(key(100 * D + s), [D])
        const y = layer.forward(x)
        // The layers do something: a transform at these parameters moves a draw by more than a tenth.
        expect(maxAbs(sub(y, x))).toBeGreaterThan(0.1)
        expect(maxAbs(sub(layer.inverse(y), x))).toBeLessThan(1e-9)
        const exact = item(layer.forwardLogDetJacobian(x))
        expect(Math.abs(exact - finiteDifferenceLogDet(layer.forward, x))).toBeLessThan(1e-8)
        expect(Math.abs(exact - item(slogdet(jacobian(layer.forward)(x)).logabsdet))).toBeLessThan(1e-11)
        expect(Math.abs(item(layer.inverseLogDetJacobian(y)) + exact)).toBeLessThan(1e-9)
      }
    }
  })

  it('start at the identity, with zero log-determinant', () => {
    const layers = mafFlowLayers({ numFlows: 3 })(4, (_name, init) => init(key(5)))
    const layer = bijectors.chain(layers)
    const x = normalDraws(key(6), [4])
    // Layers that are the identity are followed by reversals of the coordinates: three of them reverse once.
    expect(maxAbs(sub(layer.forward(x), take(x, [3, 2, 1, 0])))).toBeLessThan(1e-12)
    expect(Math.abs(item(layer.forwardLogDetJacobian(x)))).toBeLessThan(1e-12)
  })

  it('stay finite and bounded at parameters a thousand times too large, where an unbounded log-scale overflows', () => {
    const D = 4
    const huge = randomParameters(1, 1000)
    const layer = bijectors.chain(mafFlowLayers({ numFlows: 2, scaleBound: 3 })(D, huge))
    const x = normalDraws(key(2), [D])
    const y = layer.forward(x)
    expect(toFlat(primalOf(y)).every(Number.isFinite)).toBe(true)
    // Each layer's log-determinant is a sum of D log-scales of absolute value at most 3.
    expect(Math.abs(item(layer.forwardLogDetJacobian(x)))).toBeLessThanOrEqual(2 * D * 3 + 1e-9)
    // The affine coupling layer of the RealNVP guide has no such bound: a log-scale of 1000, which weights a thousand times too
    // large give, sends its scale to infinity.
    const coupling = bijectors.affineCoupling(2, (xa) => ({ shift: mul(xa, 0), logScale: add(mul(xa, 0), 1000) }))
    expect(toFlat(primalOf(coupling.forward(normalDraws(key(3), [4])))).some((v) => !Number.isFinite(v))).toBe(true)
  })

  it('bound the log-scale: the identity near zero, between minus and plus the bound for any input', () => {
    expect(Math.abs(item(boundedLogScale(1e-6, 3)) - 1e-6)).toBeLessThan(1e-12)
    expect(item(boundedLogScale(1e6, 3))).toBe(3)
    expect(item(exp(boundedLogScale(-1e6, 3)))).toBeCloseTo(Math.exp(-3), 12)
  })
})

describe('the spline coupling layers', () => {
  const chainOf = (D: number, seed: number, scale: number, bound = 3) =>
    bijectors.chain(splineFlowLayers({ numFlows: 2, bins: 6, bound, hiddenDim: 8 })(D, randomParameters(seed, scale)))

  it('invert and have the log-determinant of their Jacobian, to 1e-8, inside and beyond the interval', () => {
    for (const D of [1, 2, 3, 4]) {
      const layer = chainOf(D, 10 + D, 0.7)
      for (const s of [1, 2, 3, 4]) {
        // Inputs of standard deviation 1.8 reach past the interval of half-width 3 now and then; one is placed beyond it.
        const x = mul(normalDraws(key(200 * D + s), [D]), 1.8)
        for (const input of [x, add(x, mul(take(eye(D), 0), 6))]) {
          const y = layer.forward(input)
          expect(toFlat(primalOf(y)).every(Number.isFinite)).toBe(true)
          expect(maxAbs(sub(layer.inverse(y), input))).toBeLessThan(1e-8)
          const exact = item(layer.forwardLogDetJacobian(input))
          expect(Math.abs(exact - finiteDifferenceLogDet(layer.forward, input))).toBeLessThan(1e-8)
          expect(Math.abs(exact - item(slogdet(jacobian(layer.forward)(input)).logabsdet))).toBeLessThan(1e-11)
        }
      }
      // The map is not the identity at these parameters.
      const x = full([D], 0.8)
      expect(maxAbs(sub(layer.forward(x), x))).toBeGreaterThan(0.01)
    }
  })

  it('start at the identity, with zero log-determinant', () => {
    for (const D of [1, 3]) {
      const layer = bijectors.chain(splineFlowLayers({ numFlows: 2, bins: 5 })(D, (_name, init) => init(key(5))))
      const x = mul(normalDraws(key(6), [D]), 1.5)
      // Two layers over D coordinates, each followed by a reversal: the coordinates are reversed twice.
      expect(maxAbs(sub(layer.forward(x), x))).toBeLessThan(1e-10)
      expect(Math.abs(item(layer.forwardLogDetJacobian(x)))).toBeLessThan(1e-10)
    }
  })

  it('stay finite and inside the interval at parameters a thousand times too large', () => {
    const D = 3
    const layer = chainOf(D, 4, 1000, 3)
    for (const s of [1, 2, 3]) {
      const x = mul(normalDraws(key(s), [D]), 1.2)
      const y = layer.forward(x)
      expect(toFlat(primalOf(y)).every(Number.isFinite)).toBe(true)
      expect(Math.abs(item(layer.forwardLogDetJacobian(x)))).toBeLessThan(1e3)
      // The splines map [-3, 3] onto itself and are the identity outside: a point inside stays inside.
      if (maxAbs(x) <= 3) expect(maxAbs(y)).toBeLessThanOrEqual(3 + 1e-9)
    }
  })
})

// The conditioned two-dimensional Gaussian whose exact posterior is known by hand: a ~ N(0, 1), b | a ~ N(0.8 a, 0.6),
// y = a + b + noise (sd 0.5) observed at 1.
const gaussian2d: Model = () => {
  const a = sample('a', normal(0, 1))
  const b = sample('b', normal(mul(a, 0.8), 0.6))
  observe('y', normal(add(a, b), 0.5), 1)
}
// The exact posterior: a Gaussian whose precision is the prior's plus the likelihood's.
// prior precision of (a, b): [[1 + 0.64/0.36, -0.8/0.36], [-0.8/0.36, 1/0.36]]; likelihood adds (1/0.25) [[1, 1], [1, 1]].
function exactGaussian2d(): { readonly mean: readonly number[]; readonly sd: readonly number[] } {
  const p11 = 1 + 0.64 / 0.36 + 4
  const p12 = -0.8 / 0.36 + 4
  const p22 = 1 / 0.36 + 4
  const det = p11 * p22 - p12 * p12
  const cov = [p22 / det, -p12 / det, -p12 / det, p11 / det]
  const h = [4, 4]
  const mean = [
    (cov[0] ?? 0) * (h[0] ?? 0) + (cov[1] ?? 0) * (h[1] ?? 0),
    (cov[2] ?? 0) * (h[0] ?? 0) + (cov[3] ?? 0) * (h[1] ?? 0),
  ]
  return { mean, sd: [Math.sqrt(cov[0] ?? 0), Math.sqrt(cov[3] ?? 0)] }
}

const fitLr = (peak: number, scaleSteps: number) => (t: number) => peak / (1 + t / scaleSteps)
const momentsOf = (draws: Value): { readonly mean: number; readonly sd: number } => {
  const x = toFlat(primalOf(draws))
  const m = x.reduce((a, b) => a + b, 0) / x.length
  return { mean: m, sd: Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length) }
}

describe('the guides on a Gaussian posterior', () => {
  const truth = exactGaussian2d()
  for (const [name, make, steps] of [
    ['autoMafNormal', (m: Model) => autoMafNormal(m, { numFlows: 2 }), 1200],
    ['autoSplineFlowNormal', (m: Model) => autoSplineFlowNormal(m, { numFlows: 2, bins: 6 }), 1500],
  ] as const) {
    it(`${name} recovers the means and the standard deviations of the exact posterior`, { timeout: 120_000 }, () => {
      const r = svi(gaussian2d, undefined, {
        key: key(3),
        guide: make(gaussian2d),
        numSteps: steps,
        optimizer: adam({ learningRate: fitLr(0.04, 500) }),
        elbo: stlElbo({ numParticles: 4 }),
        average: 200,
      })
      expect(r.status).toBe('completed')
      const draws = r.posterior.sample(key(4), 6000)
      for (const [i, site] of ['a', 'b'].entries()) {
        const m = momentsOf(draws[site] as Value)
        expect(Math.abs(m.mean - (truth.mean[i] ?? 0))).toBeLessThan(0.1)
        expect(Math.abs(m.sd / (truth.sd[i] ?? 1) - 1)).toBeLessThan(0.2)
      }
    })
  }

  it('give a one-dimensional latent an affine guide (MAF) or an unconditional spline', () => {
    const one: Model = () => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 2)
    }
    expect(Object.keys(mafParams(one))).toEqual(['auto_loc', 'auto_scale'])
    expect(Object.keys(splineParams(one))).toContain('auto_flow_0_widths')
  })
})

const paramsOf = (guide: (m: Model) => unknown, m: Model): Record<string, Value> => {
  const r = svi(m, undefined, { key: key(0), guide: guide(m) as Model, numSteps: 1 })
  return r.params
}
const mafParams = (m: Model) => paramsOf((x) => autoMafNormal(x, { numFlows: 2 }), m)
const splineParams = (m: Model) => paramsOf((x) => autoSplineFlowNormal(x, { numFlows: 1, bins: 4 }), m)

// Haario's banana, written as a normalised density: x0 ~ N(0, 2^2) and x1 | x0 ~ N(0.5 (x0^2 - 4), 1). Its log evidence is 0,
// so the ELBO of a guide is minus its KL divergence from the exact density.
const banana: Model = () => {
  const x0 = sample('x0', normal(0, 2))
  sample('x1', normal(mul(sub(square(x0), 4), 0.5), 1))
}

/**
 * The moments of the banana that tell a curved ridge from a straight one, by quadrature over x0 (the density is a normal in
 * x0 and, given x0, a normal in x1 with mean m(x0) = 0.5 (x0^2 - 4) and variance 1, so E[g(x0, x1)] is an integral over x0 of a
 * closed form in x1): the standard deviation of x1 (3) and the correlation of x0^2 with x1 (0.943).
 */
function bananaReference(): { readonly sdX1: number; readonly curvature: number } {
  const x = linspace(-14, 14, 20001)
  const w = div(exp(mul(square(div(x, 2)), -0.5)), 2 * Math.sqrt(2 * Math.PI))
  const dx = 28 / 20000
  const integral = (f: Value): number => item(mul(sum(mul(w, f)), dx))
  const m = mul(sub(square(x), 4), 0.5)
  const ex1 = integral(m)
  const varX1 = integral(add(square(m), 1)) - ex1 ** 2
  const ex2 = integral(square(x))
  const covariance = integral(mul(square(x), m)) - ex2 * ex1
  const varX2 = integral(square(square(x))) - ex2 ** 2
  return { sdX1: Math.sqrt(varX1), curvature: covariance / Math.sqrt(varX1 * varX2) }
}

function bananaFit(guide: Model, numSteps: number, options: { readonly lr: number; readonly decay: number }) {
  const r = svi(banana, undefined, {
    key: key(1),
    guide,
    numSteps,
    optimizer: adam({ learningRate: fitLr(options.lr, options.decay) }),
    elbo: stlElbo({ numParticles: 4 }),
    average: 300,
  })
  // The ELBO of the fitted guide at 4,000 fresh draws (the trace's own estimates are noisy at four particles).
  const bound = importanceBound(guide, banana, { params: r.params, key: key(7), draws: 4000 })
  const draws = r.posterior.sample(key(8), 20000)
  const x1 = draws['x1'] as Value
  const squared = reshape(square(draws['x0'] as Value), [-1])
  const moment = (a: Value, b: Value): number => {
    const [ma, mb] = [item(sum(a)) / 20000, item(sum(b)) / 20000]
    return item(sum(mul(sub(a, ma), sub(b, mb)))) / 20000
  }
  const sd = (v: Value): number => Math.sqrt(moment(v, v))
  if (process.env['VI_PRINT'] !== undefined) console.log('banana', bound.elbo.value, sd(reshape(x1, [-1])))
  return {
    gap: -bound.elbo.value,
    sdX1: sd(reshape(x1, [-1])),
    curvature: moment(squared, reshape(x1, [-1])) / (sd(squared) * sd(reshape(x1, [-1]))),
  }
}

describe('on Haario banana', () => {
  const reference = bananaReference()

  it('has the moments the quadrature says (a standard deviation of 3 for x1 and a correlation of 0.943 with x0 squared)', () => {
    expect(reference.sdX1).toBeCloseTo(3, 6)
    expect(reference.curvature).toBeCloseTo(0.9428, 3)
  })

  it('the spline flow ends nearer the log evidence than the full-rank Gaussian and recovers the curvature', {
    timeout: 300_000,
  }, () => {
    const full = bananaFit(autoMultivariateNormal(banana), 3000, { lr: 0.05, decay: 1500 })
    const spline = bananaFit(autoSplineFlowNormal(banana, { numFlows: 3, hiddenDim: 16 }), 3000, {
      lr: 0.05,
      decay: 1500,
    })
    // The density is normalised, so the gap to the log evidence is the KL divergence of the guide from it (nats).
    expect(full.gap).toBeGreaterThan(0.45)
    expect(spline.gap).toBeLessThan(full.gap - 0.2)
    // A Gaussian has no curvature; the spline flow has a good part of the reference's.
    expect(Math.abs(full.curvature)).toBeLessThan(0.15)
    expect(spline.curvature).toBeGreaterThan(0.45)
    expect(spline.curvature).toBeLessThan(reference.curvature + 0.05)
    expect(spline.sdX1).toBeGreaterThan(full.sdX1 * 1.15)
    expect(spline.sdX1).toBeLessThan(reference.sdX1 * 1.1)
  })

  it('the masked autoregressive flow also ends nearer the log evidence than the full-rank Gaussian', {
    timeout: 120_000,
  }, () => {
    const full = bananaFit(autoMultivariateNormal(banana), 3000, { lr: 0.05, decay: 1500 })
    const maf = bananaFit(autoMafNormal(banana, { numFlows: 2 }), 3000, { lr: 0.05, decay: 1500 })
    expect(maf.gap).toBeLessThan(full.gap - 0.1)
    expect(maf.curvature).toBeGreaterThan(0.3)
  })
})
