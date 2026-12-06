import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { lorentzDistance, lorentzInner, poincareDistance, poincareToLorentz } from '../numerics/geometry/index.ts'
import { eigh } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { item, matmul, mul, square, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { riemannianAdam, riemannianManifold, riemannianSgd } from './riemannian.ts'
import { applyUpdates, type GradientTransformation } from './transform.ts'

const flat = (v: unknown): number[] => toFlat(v as Value)
const norm = (v: readonly number[]): number => Math.hypot(...v)

/** Run an optimiser on a single leaf for some steps, handing the points to a check after each one. */
function run(
  opt: GradientTransformation,
  start: Value,
  loss: (x: Value) => Value,
  steps: number,
  check: (x: Value, step: number) => void = () => {},
): Value {
  let x = start
  let state = opt.init(x)
  for (let i = 0; i < steps; i++) {
    const g = grad(loss)(x) as Value
    const r = opt.update(g, state, x)
    x = applyUpdates(x, r.updates) as Value
    state = r.state as never
    check(x, i)
  }
  return x
}

describe('the manifold geometry', () => {
  it('scales the Euclidean gradient on the ball by (1 - c|x|^2)^2 / 4', () => {
    const ball = riemannianManifold({ manifold: 'poincare' })
    expect(flat(ball.gradient(tensor([0.6, 0]), tensor([1, 2])))).toEqual(
      [0.1024, 0.2048].map((v) => expect.closeTo(v, 12)),
    )
    const curved = riemannianManifold({ manifold: 'poincare', curvature: 4 })
    expect(flat(curved.gradient(tensor([0.3, 0]), tensor([1, 0])))[0]).toBeCloseTo((1 - 4 * 0.09) ** 2 / 4, 12)
  })

  it('makes the sphere gradient tangential and the hyperboloid gradient tangent in the Minkowski sense', () => {
    const sphere = riemannianManifold({ manifold: 'sphere' })
    const x = tensor([0.6, 0.8, 0])
    expect(item(sum(mul(sphere.gradient(x, tensor([1, 2, 3])), x)))).toBeCloseTo(0, 12)
    const sheet = riemannianManifold({ manifold: 'lorentz', curvature: 2 })
    const p = poincareToLorentz([0.2, -0.1], { curvature: 2 })
    expect(item(lorentzInner(p, sheet.gradient(p, tensor([0.3, -1, 2]))))).toBeCloseTo(0, 12)
  })

  it('retractions stay on the manifold, the two kinds agree to first order, and the exponential map is the geodesic', () => {
    const x = tensor([0.6, 0.8, 0])
    const sphere = (retraction: 'project' | 'exp') => riemannianManifold({ manifold: 'sphere', retraction })
    const v = tensor([-0.8, 0.6, 0.0])
    for (const kind of ['project', 'exp'] as const)
      expect(norm(flat(sphere(kind).retract(x, mul(v, 0.3))))).toBeCloseTo(1, 12)
    const small = mul(v, 1e-4)
    const gap = norm(
      flat(sphere('project').retract(x, small)).map((a, i) => a - (flat(sphere('exp').retract(x, small))[i] as number)),
    )
    expect(gap).toBeLessThan(1e-8)
    // A quarter turn along the great circle from (1, 0) towards (0, 1).
    const turned = flat(sphere('exp').retract(tensor([1, 0]), tensor([0, Math.PI / 2])))
    expect(turned[0]).toBeCloseTo(0, 12)
    expect(turned[1]).toBeCloseTo(1, 12)
    const sheet = riemannianManifold({ manifold: 'lorentz', retraction: 'exp', curvature: 3 })
    const base = poincareToLorentz([0.1, 0.2], { curvature: 3 })
    const step = sheet.gradient(base, tensor([0.4, -0.2, 0.9]))
    const next = sheet.retract(base, step)
    expect(item(lorentzInner(next, next))).toBeCloseTo(-1 / 3, 10)
    // Following the geodesic for a tangent vector of Minkowski length s moves a hyperbolic distance s / sqrt(c)... in the curvature's units.
    const length = Math.sqrt(item(lorentzInner(step, step)))
    expect(item(lorentzDistance(base, next, { curvature: 3 }))).toBeCloseTo(length, 9)
    const projected = riemannianManifold({ manifold: 'lorentz', retraction: 'project', curvature: 3 }).retract(
      base,
      mul(step, 0.1),
    )
    expect(item(lorentzInner(projected, projected))).toBeCloseTo(-1 / 3, 10)
  })

  it('moves a point that left the ball back inside it', () => {
    const ball = riemannianManifold({ manifold: 'poincare', eps: 0.01 })
    expect(norm(flat(ball.retract(tensor([0.9, 0]), tensor([5, 5]))))).toBeCloseTo(0.99, 12)
  })

  it('transports along the geodesic on the ball keeping the Riemannian length (property)', () => {
    const ball = riemannianManifold({ manifold: 'poincare' })
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 500 }), (seed) => {
        const z = flat(normal(key(seed), [9]))
        const scale = (p: number[]): number[] => p.map((v) => (v * 0.5) / Math.max(norm(p), 1))
        const x = tensor(scale(z.slice(0, 3)))
        const y = tensor(scale(z.slice(3, 6)))
        const v = tensor(z.slice(6, 9))
        const moved = ball.transport(x, y, v)
        expect(item(ball.squaredNorm(y, moved))).toBeCloseTo(item(ball.squaredNorm(x, v)), 9)
      }),
    )
  })

  it('transports a vector to itself when the base does not move', () => {
    const ball = riemannianManifold({ manifold: 'poincare', curvature: 2 })
    const x = tensor([0.3, 0.1])
    const v = tensor([0.7, -0.2])
    expect(flat(ball.transport(x, x, v))).toEqual(flat(v).map((a) => expect.closeTo(a, 12)))
  })

  it('refuses a bad curvature', () => {
    expect(() => riemannianManifold({ manifold: 'poincare', curvature: -1 })).toThrow(/curvature/)
  })
})

describe('riemannianSgd', () => {
  it('takes the step of Nickel and Kiela on the ball: scale by the inverse metric, add, project', () => {
    const opt = riemannianSgd({ learningRate: 0.1, manifold: 'poincare' })
    const x = tensor([
      [0.5, 0.2],
      [0.1, -0.3],
    ])
    const g = tensor([
      [1, -2],
      [0.5, 0.5],
    ])
    const next = toArray(applyUpdates(x, opt.update(g, opt.init(x), x).updates) as Value) as number[][]
    const rows = [
      [0.5, 0.2],
      [0.1, -0.3],
    ]
    const grads = [
      [1, -2],
      [0.5, 0.5],
    ]
    for (const [i, row] of rows.entries()) {
      const scale = (1 - norm(row) ** 2) ** 2 / 4
      const moved = row.map((v, j) => v - 0.1 * scale * (grads[i]?.[j] as number))
      const n = norm(moved)
      const expected = n >= 1 - 1e-5 ? moved.map((v) => (v / n) * (1 - 1e-5)) : moved
      for (const [j, v] of (next[i] as number[]).entries()) expect(v).toBeCloseTo(expected[j] as number, 12)
    }
  })

  it('finds the point of the sphere that a linear function prefers, and stays on the sphere throughout', () => {
    const a = tensor([3, -1, 2])
    const target = flat(a).map((v) => v / norm(flat(a)))
    for (const retraction of ['project', 'exp'] as const) {
      const opt = riemannianSgd({ learningRate: 0.2, manifold: 'sphere', retraction })
      const end = run(
        opt,
        tensor([[0, 0, 1]]),
        (x) => mul(sum(mul(x, a)), -1),
        200,
        (x) => expect(norm(flat(x))).toBeCloseTo(1, 9),
      )
      for (const [i, v] of flat(end).entries()) expect(v).toBeCloseTo(target[i] as number, 6)
    }
  })

  it('finds the eigenvector of the smallest eigenvalue by minimising the Rayleigh quotient', () => {
    const m = [
      [4, 1, 0.5],
      [1, 3, 0.2],
      [0.5, 0.2, 1],
    ]
    const smallest = flat(eigh(m).eigenvectors).filter((_, i) => i % 3 === 0)
    const opt = riemannianSgd({ learningRate: 0.1, manifold: 'sphere' })
    const end = flat(run(opt, tensor([0.6, 0.6, 0.529]), (x) => sum(mul(matmul(x, m), x)), 400))
    const sign = Math.sign(end[0] as number) * Math.sign(smallest[0] as number)
    for (const [i, v] of end.entries()) expect(v).toBeCloseTo(sign * (smallest[i] as number), 5)
  })

  it('pulls a point on the ball to its target along the geodesic, staying inside', () => {
    const target = [0.4, -0.3]
    const opt = riemannianSgd({ learningRate: 0.5, manifold: 'poincare', retraction: 'exp' })
    const dist = (x: Value): number => item(poincareDistance(x, target))
    let last = Number.POSITIVE_INFINITY
    const end = run(
      opt,
      tensor([-0.5, 0.6]),
      (x) => square(poincareDistance(x, target)),
      60,
      (x) => {
        expect(norm(flat(x))).toBeLessThan(1)
        expect(dist(x)).toBeLessThanOrEqual(last + 1e-9)
        last = dist(x)
      },
    )
    expect(dist(end)).toBeLessThan(1e-3)
  })

  it('reaches a target on the hyperboloid and stays on it', () => {
    const target = poincareToLorentz([0.3, 0.2])
    const opt = riemannianSgd({ learningRate: 0.2, manifold: 'lorentz', retraction: 'exp' })
    const end = run(
      opt,
      poincareToLorentz([-0.4, 0.1]),
      (x) => square(lorentzDistance(x, target)),
      80,
      (x) => {
        expect(item(lorentzInner(x, x))).toBeCloseTo(-1, 8)
      },
    )
    expect(item(lorentzDistance(end, target))).toBeLessThan(1e-3)
  })

  it('follows a schedule and needs the parameters', () => {
    const opt = riemannianSgd({ learningRate: (step) => (step === 0 ? 0 : 1), manifold: 'sphere' })
    const x = tensor([1, 0])
    const state = opt.init(x)
    const first = opt.update(tensor([0, 1]), state, x)
    expect(flat(first.updates)).toEqual([0, 0])
    expect(flat(opt.update(tensor([0, 1]), first.state, x).updates)[1]).not.toBe(0)
    expect(() => opt.update(tensor([0, 1]), state)).toThrow(/parameters/)
  })

  it('works on a tree of tables of points', () => {
    const opt = riemannianSgd({ learningRate: 0.1, manifold: 'sphere' })
    const params = {
      a: tensor([
        [1, 0],
        [0, 1],
      ]),
      b: tensor([0.6, 0.8]),
    }
    const grads = {
      a: tensor([
        [0, 1],
        [1, 0],
      ]),
      b: tensor([1, 0]),
    }
    const { updates } = opt.update(grads, opt.init(params), params)
    const next = applyUpdates(params, updates) as typeof params
    for (const row of toArray(next.a) as number[][]) expect(norm(row)).toBeCloseTo(1, 12)
    expect(norm(flat(next.b))).toBeCloseTo(1, 12)
  })
})

describe('riemannianAdam', () => {
  it('has per-point second moments and takes the sign-like first step of Adam', () => {
    const opt = riemannianAdam({ learningRate: 0.01, manifold: 'poincare', epsilon: 0 })
    const x = tensor([
      [0.2, 0],
      [0, 0.5],
    ])
    const state = opt.init(x)
    expect((state.nu as Value).shape as readonly number[]).toEqual([2, 1])
    const { updates } = opt.update(
      tensor([
        [3, 0],
        [0, -7],
      ]),
      state,
      x,
    )
    // The first Adam step has Riemannian length lr, which is lr (1 - |x|^2) / 2 in the Euclidean coordinates of the ball.
    const u = toArray(updates as Value) as number[][]
    expect(u[0]?.[0]).toBeLessThan(0)
    expect(u[1]?.[1]).toBeGreaterThan(0)
    expect(Math.abs(u[0]?.[0] as number)).toBeCloseTo((0.01 * (1 - 0.04)) / 2, 12)
    expect(Math.abs(u[1]?.[1] as number)).toBeCloseTo((0.01 * (1 - 0.25)) / 2, 12)
  })

  it('minimises on the sphere, the ball and the hyperboloid', () => {
    const a = tensor([1, 2, -2])
    const onSphere = run(
      riemannianAdam({ learningRate: 0.05, manifold: 'sphere' }),
      tensor([0, 1, 0]),
      (x) => mul(sum(mul(x, a)), -1),
      400,
      (x) => expect(norm(flat(x))).toBeCloseTo(1, 9),
    )
    for (const [i, v] of flat(onSphere).entries()) expect(v).toBeCloseTo((flat(a)[i] as number) / 3, 2)
    const target = [-0.3, 0.45]
    const inBall = run(
      riemannianAdam({ learningRate: 0.05, manifold: 'poincare', retraction: 'exp' }),
      tensor([0.5, 0.1]),
      (x) => square(poincareDistance(x, target)),
      400,
    )
    expect(item(poincareDistance(inBall, target))).toBeLessThan(5e-3)
    const goal = poincareToLorentz([0.2, 0.3])
    const onSheet = run(
      riemannianAdam({ learningRate: 0.05, manifold: 'lorentz', retraction: 'exp' }),
      poincareToLorentz([-0.2, 0.1]),
      (x) => square(lorentzDistance(x, goal)),
      400,
      (x) => expect(item(lorentzInner(x, x))).toBeCloseTo(-1, 6),
    )
    expect(item(lorentzDistance(onSheet, goal))).toBeLessThan(5e-3)
  })
})
