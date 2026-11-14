import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, hessian, hvp, jacfwd, jacrev, jvp, vmap } from '../../autodiff/index.ts'
import { cumprod, mul, prod, sin, sum, tensor, toFlat, type Value } from '../index.ts'

// A closed form for the derivatives of cumprod, written out by loops: d out_k / d x_i = prod over j <= k, j != i of x_j
// for i <= k, and 0 above. A reverse cumprod runs the same recurrence from the end.
function cumprodJacobian(x: readonly number[], reverse = false): number[][] {
  const n = x.length
  const order = reverse ? x.map((_, i) => n - 1 - i) : x.map((_, i) => i)
  const jac: number[][] = Array.from({ length: n }, () => Array.from({ length: n }, () => 0))
  order.forEach((k, pos) => {
    order.slice(0, pos + 1).forEach((i) => {
      let p = 1
      for (const j of order.slice(0, pos + 1)) if (j !== i) p *= x[j] as number
      ;(jac[k] as number[])[i] = p
    })
  })
  return jac
}

const flat = (v: Value): number[] => Array.from(toFlat(v))
function expectClose(got: readonly number[], want: readonly number[], tol = 1e-12): void {
  expect(got.length).toBe(want.length)
  want.forEach((w, i) => {
    expect(Math.abs((got[i] ?? Number.NaN) - w)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(w)))
  })
}

describe('cumprod derivatives with zeros in the input', () => {
  it('the review reproductions: gradient and tangent at a zero', () => {
    expectClose(flat(grad((x: Value) => sum(cumprod(x)))(tensor([1, 0, 3]))), [1, 4, 0])
    expectClose(flat(grad((x: Value) => sum(cumprod(x)))(tensor([0, 2, 3]))), [9, 0, 0])
    expectClose(flat(jvp(cumprod, tensor([1, 0, 3]), tensor([0, 1, 0])).tangent), [0, 1, 3])
  })

  const points = [
    [1, 0, 3, 2],
    [0, 2, 3, 4],
    [2, 3, 4, 0],
    [0, 0, 3, 2],
    [2, 0, 4, 0],
    [0, 0, 0, 0],
    [1.5, -2, 0, 0.5],
  ]

  for (const reverse of [false, true]) {
    it(`matches the closed-form Jacobian at a zero at each position, by both modes (reverse = ${reverse})`, () => {
      for (const x of points) {
        const want = cumprodJacobian(x, reverse)
        const f = (v: Value): Value => cumprod(v, 0, reverse)
        const jr = flat(jacrev(f)(tensor(x)))
        const jf = flat(jacfwd(f)(tensor(x)))
        expectClose(jr, want.flat())
        expectClose(jf, want.flat())
      }
    })
  }

  it('is exact along either axis of a matrix, with a zero in some lanes only', () => {
    const m = [
      [1, 0, 3],
      [2, 5, 4],
      [0, 7, 2],
    ]
    const x = tensor(m)
    // along axis 1: each row is its own cumprod
    const jac1 = jacrev((v: Value) => cumprod(v, 1))(x)
    expect(jac1.shape).toEqual([3, 3, 3, 3])
    const j1 = flat(jac1)
    m.forEach((row, r) => {
      const want = cumprodJacobian(row)
      for (let k = 0; k < 3; k++)
        for (let i = 0; i < 3; i++)
          expectClose([j1[((r * 3 + k) * 3 + r) * 3 + i] as number], [(want[k] as number[])[i] as number])
    })
    // along axis 0: each column
    const j0 = flat(jacfwd((v: Value) => cumprod(v, 0))(x))
    for (let c = 0; c < 3; c++) {
      const col = m.map((row) => row[c] as number)
      const want = cumprodJacobian(col)
      for (let k = 0; k < 3; k++)
        for (let i = 0; i < 3; i++)
          expectClose([j0[((k * 3 + c) * 3 + i) * 3 + c] as number], [(want[k] as number[])[i] as number])
    }
  })

  it('has second derivatives at a zero: the Hessian of sum(cumprod)', () => {
    // sum(cumprod) = x0 + x0 x1 + x0 x1 x2 : d2/dx0dx1 = 1 + x2, d2/dx0dx2 = x1, d2/dx1dx2 = x0, others 0
    for (const x of [
      [1, 0, 3],
      [0, 2, 3],
      [2, 3, 0],
      [0, 0, 5],
    ]) {
      const [a, b, c] = x as [number, number, number]
      const want = [0, 1 + c, b, 1 + c, 0, a, b, a, 0]
      expectClose(flat(hessian((v: Value) => sum(cumprod(v)))(tensor(x))), want)
      expectClose(flat(hvp((v: Value) => sum(cumprod(v)), tensor(x), tensor([1, 0, 0]))), want.slice(0, 3))
    }
  })

  it('agrees with the formula for the usual case without a zero (unchanged first and second order)', () => {
    const x = [0.5, 2, -1.5, 3]
    expectClose(flat(jacrev((v: Value) => cumprod(v))(tensor(x))), cumprodJacobian(x).flat(), 1e-13)
    const h = flat(hessian((v: Value) => sum(sin(cumprod(v))))(tensor(x)))
    // reference: finite differences of the exact first-order gradient
    const g = (xs: number[]): number[] => flat(grad((v: Value) => sum(sin(cumprod(v))))(tensor(xs)))
    const eps = 1e-6
    x.forEach((_, i) => {
      const up = g(x.map((v, k) => (k === i ? v + eps : v)))
      const dn = g(x.map((v, k) => (k === i ? v - eps : v)))
      up.forEach((u, k) => {
        expect(Math.abs((h[k * 4 + i] as number) - (u - (dn[k] as number)) / (2 * eps))).toBeLessThan(1e-6)
      })
    })
  })

  it('works under vmap of grad and passes checkPrimitive at a point with a zero', () => {
    const batch = tensor([
      [1, 0, 3],
      [2, 3, 4],
    ])
    const g = flat(vmap((v: Value) => grad((u: Value) => sum(cumprod(u)))(v))(batch))
    expectClose(g, [1, 4, 0, 16, 10, 6])
    expect(checkPrimitive((v) => cumprod(v), [tensor([1.5, 0, 2, -1])], { order: 2 }).failures).toEqual([])
    expect(checkPrimitive((v) => cumprod(v, 0, true), [tensor([0, 2, 0.5, -1])], { order: 2 }).failures).toEqual([])
  })

  it('handles an axis of length 1 and 0', () => {
    expectClose(flat(grad((x: Value) => sum(cumprod(x)))(tensor([0]))), [1])
    expect(jacrev((x: Value) => cumprod(x))(tensor([0])).shape).toEqual([1, 1])
  })
})

describe('prod derivatives at a point with zeros', () => {
  // The Hessian of a product: H_ij = prod of the others for i != j, 0 on the diagonal.
  const productHessian = (x: readonly number[]): number[] => {
    const n = x.length
    const h = Array.from({ length: n * n }, () => 0)
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        if (i === j) continue
        let p = 1
        for (let k = 0; k < n; k++) if (k !== i && k !== j) p *= x[k] as number
        h[i * n + j] = p
      }
    return h
  }

  it('the review reproduction: the Hessian at [0, 2, 3] is symmetric', () => {
    expectClose(flat(hessian((x: Value) => prod(x))(tensor([0, 2, 3]))), [0, 3, 2, 3, 0, 0, 2, 0, 0])
  })

  const points = [
    [0, 2, 3],
    [2, 0, 3],
    [2, 3, 0],
    [0, 0, 3],
    [0, 3, 0],
    [3, 0, 0],
    [0, 0, 0],
    [0, 2, 3, 4],
    [1.5, -2, 0, 0.5],
    [1.5, -2, 3, 0.5],
  ]

  it('gives the closed-form gradient and Hessian with a zero at each position, by both mixed orders', () => {
    for (const x of points) {
      const n = x.length
      const want = productHessian(x)
      expectClose(flat(hessian((v: Value) => prod(v))(tensor(x))), want)
      expectClose(flat(jacrev(jacrev((v: Value) => prod(v)))(tensor(x))), want)
      expectClose(flat(jacfwd(jacfwd((v: Value) => prod(v)))(tensor(x))), want)
      const g = flat(grad((v: Value) => prod(v))(tensor(x)))
      expectClose(
        g,
        x.map((_, i) => x.reduce((p, e, k) => (k === i ? p : p * e), 1)),
      )
      // a Hessian-vector product along each basis vector is a row of the Hessian
      for (let i = 0; i < n; i++) {
        const e = tensor(x.map((_, k) => (k === i ? 1 : 0)))
        expectClose(flat(hvp((v: Value) => prod(v), tensor(x), e)), want.slice(i * n, (i + 1) * n))
      }
    }
  })

  it('handles an axis and keepDims: each row of a matrix is its own product', () => {
    const m = [
      [0, 2, 3],
      [4, 0, 5],
      [1, 2, 3],
    ]
    const f = (v: Value): Value => sum(mul(prod(v, 1), tensor([1, 10, 100])))
    const h = flat(hessian(f)(tensor(m)))
    expect(h.length).toBe(81)
    m.forEach((row, r) => {
      const hr = productHessian(row)
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          const idx = (r * 3 + i) * 9 + r * 3 + j
          expectClose([h[idx] as number], [(hr[i * 3 + j] as number) * ([1, 10, 100][r] as number)])
        }
    })
    // reducing two axes at once, with keepDims
    const full = tensor([
      [0, 2],
      [3, 4],
    ])
    expectClose(flat(hessian((v: Value) => sum(prod(v, [0, 1], true)))(full)), productHessian([0, 2, 3, 4]))
  })

  it('passes checkPrimitive at second order at a point with one zero', () => {
    expect(checkPrimitive((v) => prod(v), [tensor([0, 2, 3, 0.5])], { order: 2, vmap: false }).failures).toEqual([])
  })
})
