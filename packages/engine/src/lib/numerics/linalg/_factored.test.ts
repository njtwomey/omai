// The solves, inverses and log-determinants whose derivative rules reuse the factorisation of the value (numerics efficiency
// review, NE-5; `_factored.ts`), the SPD routes of `solve`, `inv` and `slogdet` (NE-6), and the rules that compute only the
// cotangents that are needed (NE-2). Values are checked against numpy and scipy, and the rules against the closed forms of the
// matrix derivatives and against finite differences to second order (checkPrimitive).
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, jvp, vjp, vmap } from '../../autodiff/index.ts'
import {
  add,
  matmul,
  mul,
  neg,
  reshape,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  tensor,
  toArray,
  toFlat,
  tril,
  type Value,
} from '../../tensor/index.ts'
import * as L from './index.ts'

const spd: Tensor = tensor([
  [4, 2, 0.5],
  [2, 3, -1],
  [0.5, -1, 5],
])
// numpy.linalg.inv(spd).
const spdInverse = [
  [0.42105263157894735, -0.3157894736842105, -0.10526315789473684],
  [-0.3157894736842105, 0.5939849624060151, 0.15037593984962405],
  [-0.10526315789473684, 0.15037593984962405, 0.24060150375939848],
]
const general: Tensor = tensor([
  [3, 0.4, -1],
  [0.2, 2.5, 0.3],
  [-0.6, 0.8, 4],
])
const rhs: Tensor = tensor([
  [1, -0.5],
  [0.3, 2],
  [-1, 0.7],
])
const weights: Tensor = tensor([
  [0.25, -1],
  [2, 0.5],
  [-0.75, 1.5],
])
const mT = (x: Value): Value => swapaxes(x, -1, -2)

/** Every entry equal as by Object.is (the same bits, the sign of zero included). */
function expectSameBits(actual: Value, expected: Value): void {
  const a = toFlat(actual)
  const e = toFlat(expected)
  expect(a.length).toBe(e.length)
  for (const [i, v] of a.entries()) expect(Object.is(v, e[i]), `entry ${i}: ${v} against ${e[i]}`).toBe(true)
}

/** Largest |x - y| / (1 + |y|). */
function gap(x: Value, y: Value | readonly (readonly number[])[]): number {
  const a = toFlat(x)
  const b = Array.isArray(y) ? (y as number[][]).flat() : toFlat(y as Value)
  let worst = 0
  for (const [i, v] of a.entries()) worst = Math.max(worst, Math.abs(v - (b[i] ?? 0)) / (1 + Math.abs(b[i] ?? 0)))
  return worst
}

const hilbert = (n: number): Tensor =>
  tensor(Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => 1 / (i + j + 1))))
// scipy.linalg.invhilbert(6, exact=True).
const hilbertInverse6 = [
  [36, -630, 3360, -7560, 7560, -2772],
  [-630, 14700, -88200, 211680, -220500, 83160],
  [3360, -88200, 564480, -1411200, 1512000, -582120],
  [-7560, 211680, -1411200, 3628800, -3969000, 1552320],
  [7560, -220500, 1512000, -3969000, 4410000, -1746360],
  [-2772, 83160, -582120, 1552320, -1746360, 698544],
]

describe('inside a transformation the factored routes give the values of the fused ones, bit for bit', () => {
  const shared = stack([rhs, weights, mul(rhs, -2)])
  const cases: readonly (readonly [string, (a: Value) => Value, Value])[] = [
    ['solve, a matrix right-hand side', (a) => L.solve(a, rhs), general],
    ['solve, a vector', (a) => L.solve(a, tensor([1, -2, 0.5])), general],
    ['solve, one matrix for a batch', (a) => L.solve(a, shared), general],
    ['solve, a batch of matrices', (a) => L.solve(stack([a, mul(a, 2)]), rhs), general],
    ['inv', (a) => L.inv(a), general],
    ['slogdet', (a) => L.slogdet(a).logabsdet, general],
    ['det', (a) => L.det(a), general],
    ["solve with assume 'spd'", (a) => L.solve(a, rhs, { assume: 'spd' }), spd],
    ["solve with assume 'spd', one matrix for a batch", (a) => L.solve(a, shared, { assume: 'spd' }), spd],
    ["inv with assume 'spd'", (a) => L.inv(a, { assume: 'spd' }), spd],
    ["slogdet with assume 'spd'", (a) => L.slogdet(a, { assume: 'spd' }).logabsdet, spd],
  ]
  it.each(cases)('%s', (_name, f, a) => {
    const concrete = f(a)
    expectSameBits(vjp(f, a).out, concrete)
    expectSameBits(jvp(f, a, mul(a, 0.1)).out, concrete)
    expectSameBits(vmap(f)(stack([a, a])), stack([concrete, concrete]))
  })

  it("the SPD routes have the bits of choSolve, choleskyLogdet and the Cholesky factor's routes", () => {
    const l = L.cholesky(spd)
    expectSameBits(L.solve(spd, rhs, { assume: 'spd' }), L.choSolve(l, rhs))
    expectSameBits(L.slogdet(spd, { assume: 'spd' }).logabsdet, L.choleskyLogdet(l))
    expectSameBits(L.inv(spd, { assume: 'spd' }), L.choInverse(l))
  })
})

describe('the derivative of solve reuses the LU of the value (NE-5)', () => {
  const f = (a: Value, b: Value): Value => sum(mul(weights, L.solve(a, b)))

  it('in the right-hand side: A^{-T} W from the same LU, the bits of luSolve with transpose', () => {
    const g = grad((b: Value) => f(general, b))(rhs)
    expectSameBits(g, L.luSolve(L.luFactor(general), weights, { transpose: true }))
    // The rule it replaces solved with A^T by a new LU: the two agree to the last bits.
    expect(gap(g, L.solve(mT(general), weights))).toBeLessThan(1e-15)
  })

  it('in the matrix: the closed form -A^{-T} W X^T, to 1e-15', () => {
    const x = L.solve(general, rhs)
    const expected = neg(matmul(L.solve(mT(general), weights), mT(x)))
    expect(gap(grad((a: Value) => f(a, rhs))(general), expected)).toBeLessThan(1e-15)
  })

  it('forward mode: dX = A^{-1} (dB - dA X) from the same LU, bit for bit', () => {
    const ta = tensor([
      [0.1, -0.2, 0],
      [0.3, 0.05, -0.1],
      [0, 0.2, 0.4],
    ])
    const tb = mul(weights, 0.5)
    const { tangent } = jvp(([a, b]: Value[]) => L.solve(a as Value, b as Value), [general, rhs], [ta, tb])
    const x = L.solve(general, rhs)
    expectSameBits(tangent as Value, L.solve(general, sub(tb, matmul(ta, x))))
  })

  it('slogdet and det have the gradients A^{-T} and det A A^{-T}, the inverse from the LU of the value', () => {
    // The inverse is built from the factors (getri), not by a solve against the identity: the gradients agree with the
    // closed forms to rounding, not to the bit.
    expect(gap(grad((a: Value) => L.slogdet(a).logabsdet)(general), mT(L.inv(general)))).toBeLessThan(1e-15)
    expect(gap(grad((a: Value) => L.det(a))(general), mul(L.det(general), mT(L.inv(general))))).toBeLessThan(1e-14)
  })

  it('are conformant to second order, batched and shared', () => {
    const report = checkPrimitive((a, b) => L.solve(a as Value, b as Value), [stack([general, mul(spd, 0.5)]), rhs], {
      rtol: 1e-5,
      atol: 1e-7,
      order: 2,
    })
    expect(report.failures).toEqual([])
    const shared = checkPrimitive((a, b) => L.solve(a as Value, b as Value), [general, stack([rhs, weights])], {
      rtol: 1e-5,
      atol: 1e-7,
      order: 2,
    })
    expect(shared.failures).toEqual([])
  })
})

describe('slogdet and det take A^{-1} from the LU factors in their rules (getri, not a solve against the identity)', () => {
  // The first column's largest entry is not on the diagonal: the factorisation swaps rows.
  const pivoting: Tensor = tensor([
    [0.1, 2, -1],
    [3, 0.2, 0.5],
    [1, -2, 4],
  ])
  const inverse = L.inv(pivoting)

  it('the gradients are A^{-T} and det A A^{-T}, and the second derivatives conform', () => {
    expect(gap(grad((a: Value) => L.slogdet(a).logabsdet)(pivoting), mT(inverse))).toBeLessThan(1e-14)
    expect(gap(grad((a: Value) => L.det(a))(pivoting), mul(L.det(pivoting), mT(inverse)))).toBeLessThan(1e-14)
    const batch = stack([pivoting, general])
    for (const [name, f] of [
      ['slogdet', (a: Value) => L.slogdet(a).logabsdet],
      ['det', (a: Value) => L.det(a)],
    ] as const) {
      const report = checkPrimitive((a) => f(a as Value), [batch], { rtol: 1e-5, atol: 1e-7, order: 2 })
      expect(report.failures, name).toEqual([])
    }
  })

  it('a batch of matrices has the gradients of its members, and a singular matrix is refused where the inverse is needed', () => {
    const batch = stack([pivoting, general])
    const together = grad((a: Value) => sum(L.slogdet(a).logabsdet))(batch)
    const alone = stack([
      grad((a: Value) => L.slogdet(a).logabsdet)(pivoting),
      grad((a: Value) => L.slogdet(a).logabsdet)(general),
    ])
    expect(gap(together, alone)).toBeLessThan(1e-15)
    const singular = tensor([
      [1, 2],
      [2, 4],
    ])
    expect(() => grad((a: Value) => L.slogdet(a).logabsdet)(singular)).toThrow(/singular/)
  })
})

describe('the SPD routes: solve, inv and slogdet with assume spd, and choInverse (NE-5, NE-6)', () => {
  it("inv with assume 'spd' is numpy's inverse, exactly symmetric, and the exact inverse of Hilbert 6 to cond eps", () => {
    const x = L.inv(spd, { assume: 'spd' })
    expect(gap(x, spdInverse)).toBeLessThan(1e-15)
    const rows = toArray(x) as number[][]
    for (const [i, row] of rows.entries())
      for (const [j, v] of row.entries()) expect(Object.is(v, rows[j]?.[i])).toBe(true)
    const h = L.inv(hilbert(6), { assume: 'spd' })
    // The error of the inverse is bounded by cond * eps = 1.5e7 * 2.2e-16 = 3e-9 relative to its norm (as for the LU route).
    const exact = hilbertInverse6.flat()
    const size = Math.sqrt(exact.reduce((s, v) => s + v * v, 0))
    const error = Math.sqrt(toFlat(h).reduce((s, v, i) => s + (v - (exact[i] ?? 0)) ** 2, 0))
    expect(error / size).toBeLessThan(1e-8)
  })

  it("slogdet with assume 'spd' is numpy's slogdet, with sign 1", () => {
    // numpy.linalg.slogdet(hilbert(6)) = (1, -39.766206706136984).
    const r = L.slogdet(hilbert(6), { assume: 'spd' })
    expect(toArray(r.sign)).toBe(1)
    expect(toArray(r.logabsdet) as number).toBeCloseTo(-39.766206706136984, 9)
    // numpy.linalg.slogdet(spd) = (1, log 33.25).
    expect(toArray(L.slogdet(spd, { assume: 'spd' }).logabsdet) as number).toBeCloseTo(Math.log(33.25), 14)
  })

  it('choInverse takes a batch of factors and refuses a singular one', () => {
    const ls = L.cholesky(stack([spd, mul(spd, 2)]))
    const xs = toArray(L.choInverse(ls)) as number[][][]
    expect(gap(tensor(xs[0] ?? []), spdInverse)).toBeLessThan(1e-15)
    expect(gap(mul(tensor(xs[1] ?? []), 2), spdInverse)).toBeLessThan(1e-15)
    expect(() =>
      L.choInverse([
        [1, 0],
        [1, 0],
      ]),
    ).toThrow('choInverse: the factor is singular (zero on the diagonal at 1)')
    expect(() =>
      L.choInverse([
        [1e-160, 0],
        [0, 1],
      ]),
    ).toThrow(/choInverse: the inverse overflows the double range/)
    // At scale 1e-150 the factor is scaled by a power of two first: the inverse is that of the unit factor times 1e300.
    const unit = toFlat(L.choInverse(L.cholesky(spd)))
    const scaled = toFlat(L.choInverse(mul(L.cholesky(spd), 1e-150)))
    for (const [i, v] of unit.entries()) expect((scaled[i] ?? 0) / 1e300 / v).toBeCloseTo(1, 14)
    expect(toFlat(L.choInverse([[Number.NaN]]))).toEqual([Number.NaN])
  })

  it('the gradients are the closed forms of the Gaussian log-density in its covariance (to 1e-14)', () => {
    // log N(x; 0, S) = -(x^T S^{-1} x + log det S + d log 2 pi) / 2, whose gradient in S is (S^{-1} x x^T S^{-1} - S^{-1}) / 2.
    const x = tensor([[1], [-0.5], [2]])
    const logDensity = (s: Value): Value =>
      mul(add(sum(mul(x, L.solve(s, x, { assume: 'spd' }))), L.slogdet(s, { assume: 'spd' }).logabsdet), -0.5)
    const inverse = tensor(spdInverse)
    const z = matmul(inverse, x)
    const expected = mul(sub(matmul(z, mT(z)), inverse), 0.5)
    expect(gap(grad(logDensity)(spd), expected)).toBeLessThan(1e-14)
    // The route through the Cholesky rule gives the same gradient to the last bits.
    const throughCholesky = (s: Value): Value => {
      const l = L.cholesky(s)
      return mul(add(sum(mul(x, L.choSolve(l, x))), L.choleskyLogdet(l)), -0.5)
    }
    expect(gap(grad(logDensity)(spd), grad(throughCholesky)(spd))).toBeLessThan(1e-14)
  })

  it('the cotangent of the matrix is symmetric, and its tangent is read through the symmetric part', () => {
    const g = toArray(grad((s: Value) => sum(mul(weights, L.solve(s, rhs, { assume: 'spd' }))))(spd)) as number[][]
    for (const [i, row] of g.entries()) for (const [j, v] of row.entries()) expect(v).toBe(g[j]?.[i])
    const skew = tensor([
      [0, 1, -2],
      [-1, 0, 0.5],
      [2, -0.5, 0],
    ])
    const { tangent } = jvp((s: Value) => L.inv(s, { assume: 'spd' }), spd, skew)
    expect(toFlat(tangent).every((v) => v === 0)).toBe(true)
  })

  const conformance: readonly (readonly [string, (...xs: Value[]) => Value, readonly Tensor[]])[] = [
    ["solve with assume 'spd'", (a, b) => L.solve(a as Value, b as Value, { assume: 'spd' }), [spd, rhs]],
    [
      "solve with assume 'spd', one matrix for a batch",
      (a, b) => L.solve(a as Value, b as Value, { assume: 'spd' }),
      [spd, stack([rhs, weights]) as Tensor],
    ],
    ["inv with assume 'spd'", (a) => L.inv(a as Value, { assume: 'spd' }), [spd]],
    ["slogdet with assume 'spd'", (a) => L.slogdet(a as Value, { assume: 'spd' }).logabsdet, [spd]],
    ['choInverse', (l) => L.choInverse(l as Value), [L.cholesky(spd) as Tensor]],
    ['choInverse of a full matrix (the upper triangle is not read)', (l) => L.choInverse(l as Value), [general]],
  ]
  it.each(conformance)('%s is conformant to second order', (_name, f, inputs) => {
    expect(checkPrimitive(f, inputs, { rtol: 1e-5, atol: 1e-7, order: 2 }).failures).toEqual([])
  })

  it('a matrix that is not positive definite is refused by every SPD route', () => {
    const indefinite = [
      [1, 2],
      [2, 1],
    ]
    expect(() => L.solve(indefinite, [1, 1], { assume: 'spd' })).toThrow(/not positive definite/)
    expect(() => L.inv(indefinite, { assume: 'spd' })).toThrow(/not positive definite/)
    expect(() => L.slogdet(indefinite, { assume: 'spd' })).toThrow(/not positive definite/)
  })
})

describe('a differentiated matrix shared by a batch of right-hand sides is factored once', () => {
  const batch = stack([rhs, weights, mul(rhs, -2), add(rhs, weights)])
  const members = (toArray(batch) as number[][][]).map((m) => tensor(m))
  const loss = (x: Value): Value => sum(square(x))
  const routes: readonly (readonly [string, (a: Value, b: Value) => Value, Tensor])[] = [
    ['solve', (a, b) => L.solve(a, b), general],
    ["solve with assume 'spd'", (a, b) => L.solve(a, b, { assume: 'spd' }), spd],
    ['solveTriangular', (a, b) => L.solveTriangular(a, b, { lower: true }), tril(general) as Tensor],
    ['choSolve', (a, b) => L.choSolve(a, b), L.cholesky(spd) as Tensor],
  ]
  it.each(routes)(
    '%s: the gradient in the matrix is the sum over the batch, directly and under vmap',
    (_name, f, a) => {
      const summed = members.map((m) => grad((aa: Value) => loss(f(aa, m)))(a)).reduce((s, g) => add(s, g))
      expect(gap(grad((aa: Value) => loss(f(aa, batch)))(a), summed)).toBeLessThan(1e-14)
      const mapped = grad((aa: Value) => loss(vmap((b: Value) => f(aa, b))(batch)))(a)
      expect(gap(mapped, summed)).toBeLessThan(1e-14)
      // The values are those of the members solved one by one.
      expectSameBits(f(a, batch), stack(members.map((m) => f(a, m))))
    },
  )

  it('solveBanded: the cotangent of a shared band is summed over the batch', () => {
    const band = tensor([
      [0, 1, 0.5],
      [4, 5, 6],
      [1, -1, 0],
    ])
    const f = (ab: Value, b: Value): Value => L.solveBanded([1, 1], ab, b)
    const summed = members.map((m) => grad((ab: Value) => loss(f(ab, m)))(band)).reduce((s, g) => add(s, g))
    expect(gap(grad((ab: Value) => loss(f(ab, batch)))(band), summed)).toBeLessThan(1e-14)
  })
})

describe('the rules compute only the cotangents that are needed (NE-2), with the bits of the full rules', () => {
  it('solveTriangular: in the right-hand side a solve with T^T, in the triangle the used triangle of -G X^T', () => {
    const t = tril(general)
    const f = (a: Value, b: Value): Value => sum(mul(weights, L.solveTriangular(a, b, { lower: true })))
    const gb = grad((b: Value) => f(t, b))(rhs)
    expectSameBits(gb, L.solveTriangular(t, weights, { lower: true, transpose: true }))
    const x = L.solveTriangular(t, rhs, { lower: true })
    expectSameBits(grad((a: Value) => f(a, rhs))(t), tril(neg(matmul(gb, mT(x)))))
  })

  it('solveBanded and solveToeplitz in the right-hand side alone', () => {
    const band = tensor([
      [0, 1, 0.5],
      [4, 5, 6],
      [1, -1, 0],
    ])
    const dense = tensor([
      [4, 1, 0],
      [1, 5, 0.5],
      [0, -1, 6],
    ])
    const gBand = grad((b: Value) => sum(mul(weights, L.solveBanded([1, 1], band, b))))(rhs)
    expect(gap(gBand, L.solve(mT(dense), weights))).toBeLessThan(1e-15)
    const c = tensor([4, 1, 0.5])
    const r = tensor([4, 2, -1])
    const gToeplitz = grad((b: Value) => sum(mul(weights, L.solveToeplitz(c, r, b))))(rhs)
    expect(gap(gToeplitz, L.solve(mT(L.toeplitz(c, r)), weights))).toBeLessThan(1e-14)
  })

  it('the Gaussian log-density in its mean only: no cotangent of the covariance is formed, and the gradient is exact', () => {
    const l = L.cholesky(spd)
    const x = tensor([1, -0.5, 2])
    const logDensity = (mu: Value): Value =>
      mul(sum(square(L.solveTriangular(l, reshape(sub(x, mu), [3, 1]), { lower: true }))), -0.5)
    // The gradient in the mean is S^{-1} (x - mu).
    expect(
      gap(grad(logDensity)(tensor([0, 0, 0])), reshape(matmul(tensor(spdInverse), reshape(x, [3, 1])), [3])),
    ).toBeLessThan(1e-15)
  })
})
