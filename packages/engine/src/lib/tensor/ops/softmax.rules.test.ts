import { describe, expect, it } from 'vitest'
import { checkPrimitive, computationGraph, grad, graphStats, hessian, jacrev, jvp, vmap } from '../../autodiff/index.ts'
import {
  add,
  div,
  exp,
  fromStorage,
  isfinite,
  log,
  logSoftmax,
  logsumexp,
  max,
  mul,
  softmax,
  stopGradient,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../index.ts'

// Tensor review TB-21: logsumexp and softmax are primitives, with a one-pass gradient for logsumexp and the rule
// y (g - sum(g y)) for softmax. The logsumexp gradient and its forward-over-reverse second derivative are the composition's,
// bit for bit (pinned below against the composition of operations); the softmax gradient and the reverse-over-reverse second
// derivative differ from the composition in the last bits and are checked against the closed forms instead: the Jacobian
// diag(y) - y y^T of softmax and the Hessian diag(w) - w w^T of logsumexp, at logits where the exponentials differ by many
// orders of magnitude.

const flat = (v: Value): number[] => Array.from(toFlat(v))

/** Relative error of `got` against `want`, the larger of the elementwise ones (absolute where `want` is 0). */
function relativeError(got: Value, want: readonly number[]): number {
  const g = flat(got)
  expect(g.length).toBe(want.length)
  return Math.max(...g.map((v, i) => Math.abs(v - (want[i] as number)) / Math.max(Math.abs(want[i] as number), 1e-300)))
}

function bitsEqual(got: Value, want: Value): void {
  const g = flat(got)
  const w = flat(want)
  expect(g.length).toBe(w.length)
  for (let i = 0; i < w.length; i++)
    if (!Object.is(g[i], w[i])) expect.fail(`element ${i} is ${g[i]}, expected ${w[i]}`)
}

/** The softmax weights of `z` and their Jacobian diag(y) - y y^T, row-major, by the closed form (the shift is the maximum). */
function closedForms(z: readonly number[]): { readonly y: number[]; readonly jacobian: number[] } {
  const top = Math.max(...z)
  const e = z.map((v) => Math.exp(v - top))
  const s = e.reduce((a, b) => a + b, 0)
  const y = e.map((v) => v / s)
  const jacobian = y.flatMap((yi, i) => y.map((yj, j) => yi * ((i === j ? 1 : 0) - yj)))
  return { y, jacobian }
}

describe('the derivative rules of logsumexp and softmax', () => {
  const x = tensor([
    [0.3, -1.2, 2.1],
    [0.7, 0.1, -0.4],
  ])

  it('pass checkPrimitive (finite differences, jvp against vjp, to the second order)', () => {
    const cases: [string, (v: Value) => Value][] = [
      ['softmax over the last axis', (v) => softmax(v)],
      ['softmax over the first axis', (v) => softmax(v, 0)],
      ['logsumexp over one axis', (v) => logsumexp(v, 1)],
      ['logsumexp over every axis', (v) => logsumexp(v)],
      ['logsumexp over every axis, kept', (v) => logsumexp(v, [0, 1], true)],
      ['logsumexp over the first axis, kept', (v) => logsumexp(v, 0, true)],
      ['logSoftmax', (v) => logSoftmax(v)],
    ]
    for (const [name, f] of cases) {
      const report = checkPrimitive(f, [x], { order: 2 })
      expect(report.failures, name).toEqual([])
    }
  })

  it('give the Jacobian of softmax and the Hessian of logsumexp of the closed forms at logits near 100', () => {
    const z = [100, 99, 98.5, 97]
    const { y, jacobian } = closedForms(z)
    expect(relativeError(jacrev((v: Value) => softmax(v))(tensor(z)), jacobian)).toBeLessThan(1e-14)
    // The Hessian of logsumexp is the Jacobian of its gradient, the softmax.
    const f = (v: Value): Value => logsumexp(v)
    expect(relativeError(grad(f)(tensor(z)), y)).toBeLessThan(1e-15)
    expect(relativeError(hessian(f)(tensor(z)), jacobian)).toBeLessThan(1e-14)
    expect(relativeError(hessian(f, { mode: 'reverse' })(tensor(z)), jacobian)).toBeLessThan(1e-14)
  })

  it('give a gradient of the sum of the softmax that vanishes, and tangents that sum to zero', () => {
    const z = tensor([100, 99, 98.5, 97])
    for (const g of flat(grad((v: Value) => sum(softmax(v)))(z))) expect(Math.abs(g)).toBeLessThan(1e-16)
    const t = tensor([0.3, -1, 2, 0.5])
    expect(Math.abs(flat(sum(jvp((v: Value) => softmax(v), z, t).tangent))[0] as number)).toBeLessThan(1e-16)
  })

  it('keep the logsumexp gradient and its forward-over-reverse Hessian to the bit', () => {
    // The composition of operations that logsumexp was before it became a primitive (the shift carries no gradient).
    const composed = (v: Value, axes: readonly number[]): Value => {
      const m = stopGradient(max(v, axes, true))
      const shift = where(isfinite(m), m, 0)
      return add(log(sum(exp(sub(v, shift)), axes, true)), shift)
    }
    const w = tensor([
      [0.5, -2, 1],
      [3, 0.25, -1],
    ])
    for (const axes of [[1], [0], [0, 1]]) {
      const p = (v: Value): Value => sum(mul(logsumexp(v, axes, true), 1.7))
      const c = (v: Value): Value => sum(mul(composed(v, axes), 1.7))
      bitsEqual(grad(p)(x), grad(c)(x))
      bitsEqual(hessian(p)(x), hessian(c)(x))
      const jp = jvp((v: Value) => logsumexp(v, axes, true), x, w)
      const jc = jvp((v: Value) => composed(v, axes), x, w)
      bitsEqual(jp.tangent, jc.tangent)
    }
  })

  it('agree with the composition of operations for softmax up to rounding, at several scales', () => {
    const composed = (v: Value): Value => {
      const m = stopGradient(max(v, [1], true))
      const e = exp(sub(v, where(isfinite(m), m, 0)))
      return div(e, sum(e, [1], true))
    }
    const weights = tensor([
      [0.5, -2, 1, 0.3],
      [3, 0.25, -1, 2],
      [-1, 1, 1, -3],
    ])
    for (const scale of [1e-3, 1, 30, 300]) {
      const z = mul(
        tensor([
          [0.1, 0.9, -0.4, 0.2],
          [1, 2, 3, 4],
          [-5, -5, 0, 5],
        ]),
        scale,
      )
      const p = grad((v: Value) => sum(mul(softmax(v, 1), weights)))(z)
      const c = grad((v: Value) => sum(mul(composed(v), weights)))(z)
      const gap = flat(p).map((v, i) => Math.abs(v - (flat(c)[i] as number)))
      expect(Math.max(...gap)).toBeLessThan(1e-12)
    }
  })

  it('record one operation for the whole backward pass of logsumexp, and none of exp or div for softmax', () => {
    const counts = (f: (v: Value) => Value): Record<string, number> =>
      graphStats(computationGraph(f, x)).operationCounts as Record<string, number>
    const lse = counts((v) => grad((u: Value) => sum(logsumexp(u, 1)))(v))
    expect(lse['logsumexpGrad']).toBe(1)
    expect(lse['exp']).toBeUndefined()
    const soft = counts((v) => grad((u: Value) => sum(mul(softmax(u, 1), u)))(v))
    expect(soft['softmax']).toBe(1)
    expect(soft['exp']).toBeUndefined()
    expect(soft['div']).toBeUndefined()
  })

  it('work under vmap, alone and inside a gradient', () => {
    const rows = tensor([
      [0.3, -1.2, 2.1],
      [100, 99, 98.5],
      [-5, 4, 0],
    ])
    const f = (r: Value): Value => grad((u: Value) => sum(mul(softmax(u), tensor([1, -2, 3]))))(r)
    const batched = vmap(f)(rows) as Value
    const rowsOf = (m: Value): number[][] =>
      flat(m).length === 9 ? [0, 1, 2].map((i) => flat(m).slice(3 * i, 3 * i + 3)) : []
    expect(rowsOf(batched)).toHaveLength(3)
    for (const [i, row] of rowsOf(batched).entries()) {
      const single = flat(f(tensor(flat(rows).slice(3 * i, 3 * i + 3))))
      expect(row).toEqual(single)
    }
    const g = (r: Value): Value => grad((u: Value) => logsumexp(u))(r)
    for (const [i, row] of rowsOf(vmap(g)(rows) as Value).entries()) {
      expect(row).toEqual(flat(g(tensor(flat(rows).slice(3 * i, 3 * i + 3)))))
    }
  })

  it('keep the dtype of float32 input and agree with float64 to float32 precision', () => {
    const data = [0.3, -1.2, 2.1, 0.7, 0.1, -0.4]
    const x32 = fromStorage(Float32Array.from(data), [2, 3], 'float32')
    const x64 = fromStorage(Float64Array.from(data), [2, 3], 'float64')
    const weights = tensor([
      [0.5, -2, 1],
      [3, 0.25, -1],
    ])
    const w32 = fromStorage(Float32Array.from(flat(weights)), [2, 3], 'float32')
    const g32 = grad((v: Value) => sum(mul(softmax(v, 1), w32)))(x32) as Tensor
    const g64 = grad((v: Value) => sum(mul(softmax(v, 1), weights)))(x64)
    expect(g32.dtype).toBe('float32')
    expect(relativeError(g32, flat(g64))).toBeLessThan(1e-5)
    const l32 = grad((v: Value) => sum(logsumexp(v, 1)))(x32) as Tensor
    expect(l32.dtype).toBe('float32')
    expect(relativeError(l32, flat(grad((v: Value) => sum(logsumexp(v, 1)))(x64)))).toBeLessThan(1e-5)
  })
})
