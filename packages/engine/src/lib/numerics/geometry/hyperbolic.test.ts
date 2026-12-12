import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad, hessian, jvp } from '../../autodiff/index.ts'
import { key, uniform } from '../../random/index.ts'
import {
  add,
  arccosh,
  div,
  item,
  mul,
  reshape,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import {
  expMap,
  expMap0,
  geodesic,
  logMap,
  logMap0,
  lorentzDistance,
  lorentzInner,
  lorentzToPoincare,
  mobiusAdd,
  mobiusScale,
  poincareDistance,
  poincareDistanceGradient,
  poincareToLorentz,
  projectToBall,
} from './hyperbolic.ts'

/** Points of the ball: n vectors of dimension d, scaled so their norms stay below r. */
const ball = (seed: number, n: number, d: number, r = 0.8): number[][] =>
  (toArray(sub(mul(uniform(key(seed), [n, d]), 2), 1)) as number[][]).map((row) => {
    const norm = Math.hypot(...row)
    return row.map((v) => (v / Math.max(norm, 1)) * r * 0.9)
  })

const flat = (v: Value): number[] => toFlat(v)
const close = (a: readonly number[], b: readonly number[], digits = 9): void => {
  expect(a).toHaveLength(b.length)
  for (const [i, v] of a.entries()) expect(v).toBeCloseTo(b[i] as number, digits)
}

describe('Mobius addition', () => {
  it('is the closed form on a line: tanh adds the rapidities, (a + b) / (1 + ab)', () => {
    close(flat(mobiusAdd([0.5, 0], [0.5, 0])), [0.8, 0], 14)
    close(flat(mobiusAdd([0.3, 0], [-0.7, 0])), [(0.3 - 0.7) / (1 - 0.21), 0], 14)
  })

  it('has 0 as identity, -u as inverse on the left, and is not commutative', () => {
    const [u, v] = ball(1, 2, 3) as [number[], number[]]
    close(flat(mobiusAdd([0, 0, 0], v)), v, 14)
    close(flat(mobiusAdd(u, [0, 0, 0])), u, 14)
    close(flat(mobiusAdd(mul(tensor(u), -1), mobiusAdd(u, v))), v, 12)
    const a = flat(mobiusAdd(u, v))
    const b = flat(mobiusAdd(v, u))
    expect(Math.hypot(...a.map((x, i) => x - (b[i] as number)))).toBeGreaterThan(1e-3)
  })

  it('maps the ball into itself (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 1000 }), (seed) => {
        const pts = ball(seed, 2, 4, 0.99)
        expect(Math.hypot(...flat(mobiusAdd(pts[0] as number[], pts[1] as number[])))).toBeLessThan(1)
      }),
    )
  })

  it('becomes vector addition as the curvature goes to 0', () => {
    const [u, v] = ball(2, 2, 3) as [number[], number[]]
    close(
      flat(mobiusAdd(u, v, { curvature: 1e-10 })),
      u.map((x, i) => x + (v[i] as number)),
      8,
    )
  })

  it('works on batches and rejects a non-positive curvature', () => {
    const u = ball(3, 5, 2)
    const v = ball(4, 5, 2)
    const all = toArray(mobiusAdd(u, v)) as number[][]
    for (const [i, row] of all.entries()) close(row, flat(mobiusAdd(u[i] as number[], v[i] as number[])), 14)
    expect(() => mobiusAdd(u, v, { curvature: 0 })).toThrow(/curvature/)
  })
})

describe('Poincare distance', () => {
  it('from the origin is 2 artanh of the norm, and on a diameter the difference of the two', () => {
    expect(item(poincareDistance([0, 0], [0.5, 0]))).toBeCloseTo(Math.log(3), 12)
    const a = 2 * Math.atanh(0.3)
    const b = 2 * Math.atanh(0.6)
    expect(item(poincareDistance([0.3, 0], [0.6, 0]))).toBeCloseTo(
      Math.log((1 + 0.6) / (1 - 0.6)) - Math.log((1 + 0.3) / (1 - 0.3)),
      12,
    )
    expect(item(poincareDistance([0.3, 0], [-0.6, 0]))).toBeCloseTo(a + b, 12)
  })

  it('agrees with 2 artanh of the norm of the Mobius difference', () => {
    const [u, v] = ball(5, 2, 3) as [number[], number[]]
    const diff = flat(mobiusAdd(mul(tensor(u), -1), v))
    expect(item(poincareDistance(u, v))).toBeCloseTo(2 * Math.atanh(Math.hypot(...diff)), 10)
  })

  it('is a metric: symmetric, zero on the diagonal, and satisfies the triangle inequality (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 2000 }), (seed) => {
        const [a, b, c] = ball(seed, 3, 3, 0.95) as [number[], number[], number[]]
        const d = (x: number[], y: number[]): number => item(poincareDistance(x, y))
        expect(d(a, b)).toBeCloseTo(d(b, a), 10)
        expect(d(a, a)).toBeCloseTo(0, 6)
        expect(d(a, c)).toBeLessThanOrEqual(d(a, b) + d(b, c) + 1e-9)
      }),
    )
  })

  it('is unchanged by the isometry a (+) .', () => {
    const [a, u, v] = ball(6, 3, 3) as [number[], number[], number[]]
    const moved = item(poincareDistance(mobiusAdd(a, u), mobiusAdd(a, v)))
    expect(moved).toBeCloseTo(item(poincareDistance(u, v)), 9)
  })

  it('tends to twice the Euclidean distance with the curvature, and scales as 1 / sqrt(c) with the ball', () => {
    const [u, v] = ball(7, 2, 3, 0.5) as [number[], number[]]
    const euclid = Math.hypot(...u.map((x, i) => x - (v[i] as number)))
    expect(item(poincareDistance(u, v, { curvature: 1e-8 }))).toBeCloseTo(2 * euclid, 6)
    // The ball of curvature -c is the unit ball scaled by 1 / sqrt(c): distances shrink by 1 / sqrt(c) of the unit ones.
    const c = 4
    const scaled = (p: number[]): number[] => p.map((x) => x / Math.sqrt(c))
    expect(item(poincareDistance(scaled(u), scaled(v), { curvature: c }))).toBeCloseTo(
      item(poincareDistance(u, v)) / Math.sqrt(c),
      9,
    )
  })

  it('has the closed-form gradient of Nickel and Kiela, which is what automatic differentiation gives', () => {
    const [u, v] = ball(8, 2, 3) as [number[], number[]]
    const closed = flat(poincareDistanceGradient(u, v))
    const viaGrad = flat(grad((x: Value) => poincareDistance(x, v))(tensor(u)) as Value)
    close(closed, viaGrad, 8)
    // And against a central difference.
    const h = 1e-6
    const numeric = u.map((_, i) => {
      const up = u.map((x, j) => (j === i ? x + h : x))
      const down = u.map((x, j) => (j === i ? x - h : x))
      return (item(poincareDistance(up, v)) - item(poincareDistance(down, v))) / (2 * h)
    })
    close(closed, numeric, 6)
  })
})

/** 2^200 times a double, exactly (a double with 1e-14 or more of weight has no bits below 2^-100). */
const scaled = (x: number): bigint => BigInt(x * 2 ** 200)

/**
 * The Poincare distance of two planar points (as the doubles they are) in exact integer arithmetic: 2 asinh of
 * |u - v| / sqrt((1 - |u|^2)(1 - |v|^2)), the one rounding being the final conversion of the ratio.
 */
function exactDistance(u: readonly number[], v: readonly number[]): number {
  const one = 1n << 400n
  const square = (p: readonly number[]): bigint => scaled(p[0] as number) ** 2n + scaled(p[1] as number) ** 2n
  const dx = scaled(u[0] as number) - scaled(v[0] as number)
  const dy = scaled(u[1] as number) - scaled(v[1] as number)
  const ratio = ((dx * dx + dy * dy) << 464n) / ((one - square(u)) * (one - square(v)))
  return 2 * Math.asinh(Math.sqrt(Number(ratio) / 2 ** 64))
}

describe('the reverse rule of the Poincare distance', () => {
  /** The textbook arcosh form written with operations, so that automatic differentiation gives the reference gradient. */
  const textbook = (a: Value, b: Value, c: number): Value => {
    const dot = (x: Value): Value => sum(mul(x, x), -1)
    const argument = add(1, div(mul(dot(sub(a, b)), 2 * c), mul(sub(1, mul(dot(a), c)), sub(1, mul(dot(b), c)))))
    return div(arccosh(argument), Math.sqrt(c))
  }

  it('gives the gradient of the arcosh formula for both points, a batch against a table of points and any curvature', () => {
    for (const c of [1, 2.5]) {
      const scale = 1 / Math.sqrt(c)
      const rows = tensor(ball(21, 4, 3, 0.9).map((p) => p.map((x) => x * scale)))
      const table = tensor(ball(22, 4 * 5, 3, 0.9).map((p) => p.map((x) => x * scale)))
      // The rows against the table broadcast to [4, 5, 3] and back: the first argument [4, 1, 3], the second [4, 5, 3].
      const first = reshape(rows, [4, 1, 3])
      const second = reshape(table, [4, 5, 3])
      const weights = tensor([1, -2, 0.5, 3, -1])
      const loss =
        (distance: (a: Value, b: Value) => Value) =>
        ([a, b]: [Value, Value]): Value =>
          sum(mul(distance(a, b), weights))
      const ours = grad(loss((a, b) => poincareDistance(a, b, { curvature: c })))([first, second]) as [Value, Value]
      const reference = grad(loss((a, b) => textbook(a, b, c)))([first, second]) as [Value, Value]
      expect(ours[0].shape).toEqual([4, 1, 3])
      expect(ours[1].shape).toEqual([4, 5, 3])
      for (const k of [0, 1]) {
        const a = flat(ours[k] as Value)
        const b = flat(reference[k] as Value)
        for (const [i, v] of a.entries())
          expect(Math.abs(v - (b[i] as number))).toBeLessThan(1e-9 * Math.max(1, Math.abs(v)))
      }
    }
  })

  it('differentiates twice (the Hessian) and forward (jvp), through the transposed rule', () => {
    const u = tensor([0.3, -0.2])
    const v = tensor([-0.4, 0.5])
    const f = (x: Value): Value => poincareDistance(x, v)
    const h = flat(hessian(f)(u) as Value)
    const reference = flat(hessian((x: Value) => textbook(x, v, 1))(u) as Value)
    for (const [i, value] of h.entries()) expect(value).toBeCloseTo(reference[i] as number, 8)
    const direction = tensor([0.7, 0.1])
    const slope = item(jvp(f, u, direction).tangent as Value)
    const step = 1e-6
    const numeric = (item(f(add(u, mul(direction, step)))) - item(f(sub(u, mul(direction, step))))) / (2 * step)
    expect(slope).toBeCloseTo(numeric, 6)
  })
})

describe('Poincare distance near the boundary', () => {
  /** Two points a distance gap inside the circle, at angles plus and minus 0.4 from the x axis (siblings of a deep node). */
  const siblings = (gap: number): [number[], number[]] => {
    const r = 1 - gap
    return [
      [r * Math.cos(0.4), r * Math.sin(0.4)],
      [r * Math.cos(0.4), -r * Math.sin(0.4)],
    ]
  }

  it('is the difference of the rapidities on a ray, down to a gap of 1e-14 from the boundary', () => {
    const rapidity = (r: number): number => Math.log((1 + r) / (1 - r))
    for (const gap of [1e-6, 1e-10, 1e-12, 1e-14]) {
      const r = 1 - gap
      const s = 1 - 1e-3
      expect(item(poincareDistance([r, 0], [s, 0]))).toBeCloseTo(rapidity(r) - rapidity(s), 9)
      expect(item(poincareDistance([r, 0], [-s, 0]))).toBeCloseTo(rapidity(r) + rapidity(s), 9)
      expect(item(poincareDistance([0, r], [0, -r]))).toBeCloseTo(2 * rapidity(r), 9)
    }
  })

  it('keeps the distance of two siblings at gaps of 1e-8, 1e-12 and 1e-14 (the floor of 1e-15 gave under 0.01)', () => {
    // The points are doubles, so 1 - |u|^2 is known to about 1e-16 in absolute terms; the tolerance is that of the
    // conditioning (the distance is a logarithm of the product of the two gaps).
    for (const [gap, tolerance] of [
      [1e-8, 1e-7],
      [1e-12, 1e-3],
      [1e-14, 3e-2],
    ] as const) {
      const [u, v] = siblings(gap)
      const got = item(poincareDistance(u, v))
      const exact = exactDistance(u, v)
      expect(exact).toBeGreaterThan(20)
      expect(Math.abs(got - exact)).toBeLessThan(tolerance)
    }
  })

  it('is finite at the boundary and beyond it, and is 0 between a point and itself with a zero gradient', () => {
    expect(Number.isFinite(item(poincareDistance([1, 0], [0, 1])))).toBe(true)
    expect(Number.isFinite(item(poincareDistance([2, 0], [0, 0.5])))).toBe(true)
    const same = [0.3, 0.2]
    expect(item(poincareDistance(same, same))).toBeLessThan(1e-100)
    const g = flat(grad((x: Value) => poincareDistance(x, same))(tensor(same)) as Value)
    expect(g).toEqual([0, 0])
  })

  it('has a finite and correct gradient near the boundary: 2 / ((1 - r)(1 + r)) along a ray, and the closed form on siblings', () => {
    for (const gap of [1e-8, 1e-12, 1e-14]) {
      const r = 1 - gap
      const g = flat(grad((x: Value) => poincareDistance(x, [0.5, 0]))(tensor([r, 0])) as Value)
      const exact = 2 / ((1 - r) * (1 + r))
      expect(Math.abs((g[0] as number) / exact - 1)).toBeLessThan(1e-9)
      expect(g[1]).toBeCloseTo(0, 12)
    }
    for (const gap of [1e-6, 1e-8]) {
      const [u, v] = siblings(gap)
      const viaGrad = flat(grad((x: Value) => poincareDistance(x, v))(tensor(u)) as Value)
      const closed = flat(poincareDistanceGradient(u, v))
      for (const [i, value] of viaGrad.entries()) {
        expect(Number.isFinite(value)).toBe(true)
        expect(Math.abs(value - (closed[i] as number)) / Math.abs(closed[i] as number)).toBeLessThan(1e-5)
      }
    }
  })
})

describe('exponential and logarithmic maps', () => {
  it('are inverse (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 1000 }), (seed) => {
        const [x, y] = ball(seed, 2, 3, 0.9) as [number[], number[]]
        const v = logMap(x, y)
        close(flat(expMap(x, v)), y, 8)
        close(flat(expMap0(logMap0(y))), y, 9)
      }),
    )
  })

  it('give the distance as the length of the tangent vector in the metric at the base', () => {
    const [x, y] = ball(9, 2, 3) as [number[], number[]]
    const lambda = 2 / (1 - x.reduce((s, v) => s + v * v, 0))
    const v = flat(logMap(x, y))
    expect(lambda * Math.hypot(...v)).toBeCloseTo(item(poincareDistance(x, y)), 9)
  })

  it('at the origin, exp0 of v lies at distance 2 artanh(tanh |v|) = 2 |v| from it', () => {
    const v = [0.3, -0.4]
    expect(item(poincareDistance([0, 0], expMap0(v)))).toBeCloseTo(2 * 0.5, 12)
  })

  it('tend to x + v and y - x as the curvature goes to 0', () => {
    const [x, v] = ball(10, 2, 3, 0.2) as [number[], number[]]
    close(
      flat(expMap(x, v, { curvature: 1e-10 })),
      x.map((a, i) => a + (v[i] as number)),
      7,
    )
    close(
      flat(logMap(x, v, { curvature: 1e-10 })),
      v.map((a, i) => a - (x[i] as number)),
      7,
    )
  })

  it('give a finite gradient at the origin where a norm has none', () => {
    const g = flat(grad((v: Value) => sum(expMap0(v)))(tensor([0, 0])) as Value)
    expect(g.every(Number.isFinite)).toBe(true)
  })
})

describe('geodesics and projection', () => {
  it('start and end at the points and are evenly spaced in hyperbolic distance', () => {
    const [u, v] = ball(11, 2, 2) as [number[], number[]]
    const g = toArray(geodesic(u, v, 6)) as number[][]
    close(g[0] as number[], u, 12)
    close(g[5] as number[], v, 9)
    const total = item(poincareDistance(u, v))
    for (let i = 0; i < 5; i++)
      expect(item(poincareDistance(g[i] as number[], g[i + 1] as number[]))).toBeCloseTo(total / 5, 8)
  })

  it('is a straight segment when the points and the origin are collinear', () => {
    const g = toArray(geodesic([0.2, 0.2], [-0.4, -0.4], 5)) as number[][]
    for (const p of g) expect((p[0] as number) - (p[1] as number)).toBeCloseTo(0, 12)
  })

  it('lies on a circle that meets the boundary at right angles: |centre|^2 = r^2 + 1', () => {
    const g = toArray(geodesic([0.5, 0.1], [-0.2, 0.6], 40)) as number[][]
    // Fit the circle through three of the points and check the orthogonality condition.
    const [p, q, r] = [g[0], g[20], g[39]] as [number[], number[], number[]]
    const a = 2 * ((q[0] as number) - (p[0] as number))
    const b = 2 * ((q[1] as number) - (p[1] as number))
    const c = 2 * ((r[0] as number) - (p[0] as number))
    const d = 2 * ((r[1] as number) - (p[1] as number))
    const e = (q[0] as number) ** 2 + (q[1] as number) ** 2 - (p[0] as number) ** 2 - (p[1] as number) ** 2
    const f = (r[0] as number) ** 2 + (r[1] as number) ** 2 - (p[0] as number) ** 2 - (p[1] as number) ** 2
    const det = a * d - b * c
    const cx = (e * d - b * f) / det
    const cy = (a * f - e * c) / det
    const radius = Math.hypot((p[0] as number) - cx, (p[1] as number) - cy)
    expect(cx * cx + cy * cy).toBeCloseTo(radius * radius + 1, 6)
    for (const point of g)
      expect(Math.hypot((point[0] as number) - cx, (point[1] as number) - cy)).toBeCloseTo(radius, 6)
  })

  it('projectToBall puts outside points just inside and leaves the others', () => {
    const out = toArray(
      projectToBall(
        [
          [3, 4],
          [0.3, 0.4],
        ],
        { eps: 0.1 },
      ),
    ) as number[][]
    close(out[0] as number[], [0.54, 0.72], 12)
    close(out[1] as number[], [0.3, 0.4], 14)
    expect(Math.hypot(...(toArray(projectToBall([10, 0])) as number[]))).toBeCloseTo(1 - 1e-5, 12)
    expect(Math.hypot(...(toArray(projectToBall([3, 4], { curvature: 4 })) as number[]))).toBeCloseTo(
      (1 - 1e-5) / 2,
      12,
    )
  })

  it('stays finite, inside the ball and on the geodesic with its endpoints exact within 1e-14 of the boundary (Sarkar at tau 11 and more)', () => {
    // Pairs of points a gap inside the circle at nearby angles, as the deep leaves of a tree embedded with a large tau are.
    const polar = (gap: number, angle: number): number[] => [(1 - gap) * Math.cos(angle), (1 - gap) * Math.sin(angle)]
    const pairs: [number[], number[]][] = [
      [polar(1.6e-14, Math.PI + 1.9e-5), polar(1.6e-14, Math.PI + 2.0e-5)],
      [polar(7.8e-16, Math.PI + 7.0946e-6), polar(2.5e-11, Math.PI + 7.0947e-6)],
      [polar(1e-8, 0.4), polar(1e-8, -0.4)],
      [polar(1e-12, 0.4), polar(1e-14, -0.4)],
    ]
    const steps = 9
    for (const [u, v] of pairs) {
      const g = toArray(geodesic(u, v, steps)) as number[][]
      expect(g[0]).toEqual(u)
      expect(g[steps - 1]).toEqual(v)
      for (const p of g) {
        expect(p.every(Number.isFinite)).toBe(true)
        expect(Math.hypot(...p)).toBeLessThanOrEqual(1)
      }
      // On the geodesic: the lengths of its pieces add up to the distance, and the pieces are equal.
      const total = item(poincareDistance(u, v))
      const pieces = Array.from({ length: steps - 1 }, (_, i) =>
        item(poincareDistance(g[i] as number[], g[i + 1] as number[])),
      )
      expect(Math.abs(pieces.reduce((s, x) => s + x, 0) - total)).toBeLessThan(1e-4)
      for (const piece of pieces) expect(Math.abs(piece - total / (steps - 1))).toBeLessThan(2e-2)
    }
  })

  it('has the same arc at any curvature and for a batch of pairs, and is a point for equal ends', () => {
    const c = 4
    const [u, v] = ball(14, 2, 3, 0.8).map((p) => p.map((x) => x / Math.sqrt(c))) as [number[], number[]]
    const g = toArray(geodesic(u, v, 5, { curvature: c })) as number[][]
    const total = item(poincareDistance(u, v, { curvature: c }))
    for (let i = 0; i < 4; i++)
      expect(item(poincareDistance(g[i] as number[], g[i + 1] as number[], { curvature: c }))).toBeCloseTo(total / 4, 9)
    const pairs = ball(15, 3, 3)
    const batch = geodesic(pairs, mul(pairs, 0.5), 4)
    expect(batch.shape).toEqual([4, 3, 3])
    const second = (toArray(batch) as number[][][]).map((step) => step[1] as number[])
    close(
      second[1] as number[],
      flat(geodesic(pairs[1] as number[], mul(pairs[1] as number[], 0.5), 4)).slice(3, 6),
      12,
    )
    const same = toArray(geodesic([0.3, 0.2], [0.3, 0.2], 3)) as number[][]
    for (const p of same) close(p, [0.3, 0.2], 12)
  })

  it('refuses fewer than two steps', () => {
    expect(() => geodesic([0, 0], [0.1, 0], 1)).toThrow(/steps/)
  })

  it('scalar multiplication moves a point along the ray to it by that fraction of the distance', () => {
    const p = [0.5, -0.2]
    const d = item(poincareDistance([0, 0], p))
    expect(item(poincareDistance([0, 0], mobiusScale(0.25, p)))).toBeCloseTo(0.25 * d, 12)
    expect(item(poincareDistance([0, 0], mobiusScale(2, p)))).toBeCloseTo(2 * d, 9)
    close(flat(mobiusScale(1, p)), p, 12)
  })
})

describe('the hyperboloid model', () => {
  it('maps the ball onto the hyperboloid <x, x> = -1 / c and back', () => {
    for (const c of [1, 2.5]) {
      const pts = ball(12, 4, 3, 0.9 / Math.sqrt(c)).map((p) => p.map((v) => v / Math.sqrt(c)))
      const up = poincareToLorentz(pts, { curvature: c })
      for (const row of toArray(up) as number[][]) expect(item(lorentzInner(row, row))).toBeCloseTo(-1 / c, 10)
      close(flat(lorentzToPoincare(up, { curvature: c })), pts.flat(), 10)
    }
  })

  it('has the same distance as the ball, at any curvature, and the Lorentz inner product of its definition', () => {
    for (const c of [1, 3]) {
      const [u, v] = ball(13, 2, 3, 0.8).map((p) => p.map((x) => x / Math.sqrt(c))) as [number[], number[]]
      const inBall = item(poincareDistance(u, v, { curvature: c }))
      const onSheet = item(
        lorentzDistance(poincareToLorentz(u, { curvature: c }), poincareToLorentz(v, { curvature: c }), {
          curvature: c,
        }),
      )
      expect(onSheet).toBeCloseTo(inBall, 9)
    }
    expect(item(lorentzInner([2, 1, 0], [3, 0, 1]))).toBe(-6)
  })

  it('does not touch the input tensors', () => {
    const u = tensor([[0.1, 0.2]])
    const before = toArray(u)
    mobiusAdd(u, sub(u, 0.05))
    expect(toArray(u)).toEqual(before)
  })
})

describe('geodesic at even Euclidean arc length', () => {
  const rows = (v: Value): number[][] => toArray(v) as number[][]
  const distance = (p: number[], q: number[]) => Math.hypot(...p.map((x, i) => x - (q[i] ?? 0)))

  it('lies on the same arc, evenly spaced on the page', () => {
    const u = [0.963, 0.02]
    const v = [0.05, 0.9]
    const even = rows(geodesic(u, v, 9, { spacing: 'euclidean' }))
    expect(even[0]).toEqual(u)
    expect(even[8]).toEqual(v)
    const gaps = even.slice(1).map((p, i) => distance(p, even[i] ?? []))
    for (const gap of gaps) expect(gap).toBeCloseTo(gaps[0] ?? 0, 12)
    // The circle orthogonal to the unit circle through u and v: 2 o.p = |p|^2 + 1 for both.
    const [a = 0, b = 0] = u
    const [d = 0, e = 0] = v
    const rhs = [(a * a + b * b + 1) / 2, (d * d + e * e + 1) / 2]
    const det = a * e - b * d
    const o = [((rhs[0] ?? 0) * e - b * (rhs[1] ?? 0)) / det, (a * (rhs[1] ?? 0) - (rhs[0] ?? 0) * d) / det]
    const radius = distance(u, o)
    for (const p of even) expect(distance(p, o)).toBeCloseTo(radius, 12)
  })

  it('is the straight segment on a diameter and stays put between equal points', () => {
    const line = rows(geodesic([-0.5, 0.25], [0.5, -0.25], 5, { spacing: 'euclidean' }))
    line.forEach((p, i) => {
      expect(p[0]).toBeCloseTo(-0.5 + i / 4, 12)
      expect(p[1]).toBeCloseTo(0.25 - i / 8, 12)
    })
    for (const p of rows(geodesic([0.3, 0.1], [0.3, 0.1], 4, { spacing: 'euclidean' }))) expect(p).toEqual([0.3, 0.1])
  })
})
