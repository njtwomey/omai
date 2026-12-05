// The fused cross-validation criteria (_bandwidth.ts) against the tensor expressions they replaced and the reverse-mode
// derivative of those, for every sample, ties, outliers (rows of the kernel matrix that underflow to zero, where the derivative
// is NaN) and bandwidths from far below to far above the data spacing. The fused loops add in storage order from zero, as the
// tensor `sum` did before it took numpy's pairwise order (tensor review TB-22): against the expression with its sums taken in
// that order (the last entry of a running sum) the criterion is the same bits; against the expression and its reverse-mode
// derivative as they are now (whose sums, including those that fold a cotangent back to a scalar, are pairwise) the criterion
// and the derivative agree to a few units in the last place.
import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import {
  asTensor,
  cumsum,
  div,
  exp,
  item,
  log,
  mul,
  neg,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type Value,
} from '../tensor/index.ts'
import { bandwidthCriterionFunctions, type CriterionMethod } from './_bandwidth.ts'
import { mat, vec } from './_util.ts'

/** A sum over one axis (all by default) in storage order from zero: the last entry of a running sum. */
function inOrderSum(x: Value, axis?: number): Value {
  const flat = axis === undefined ? reshape(x, [-1]) : x
  const at = axis ?? 0
  const n = flat.shape[at] as number
  const last = sliceAxis(cumsum(flat, at), at, n - 1, n)
  return reshape(
    last,
    flat.shape.filter((_, a) => a !== at),
  )
}

/** The criterion as a tensor function of log h, as density.ts had it, with the sums taken by `sumOf`. */
function reference(
  a: Float64Array,
  method: CriterionMethod,
  sumOf: (x: Value, axis?: number) => Value = sum,
): (lh: Value) => Value {
  const n = a.length
  const d2 = new Float64Array(n * n)
  const mask = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      d2[i * n + j] = ((a[i] ?? 0) - (a[j] ?? 0)) ** 2
      mask[i * n + j] = i === j ? 0 : 1
    }
  const D = mat(d2, n, n)
  const M = mat(mask, n, n)
  const kernel = (lh: Value, scale: number): Value => exp(mul(neg(D), mul(scale, exp(mul(lh, -2)))))
  if (method === 'likelihood')
    return (lh) => {
      const rows = sumOf(mul(kernel(lh, 0.5), M), 1)
      return sumOf(sub(log(rows), sumOf(log(mul(exp(lh), (n - 1) * Math.sqrt(2 * Math.PI))))))
    }
  return (lh) => {
    const h = exp(lh)
    const isq = mul(sumOf(kernel(lh, 0.25)), 1 / (n * n * Math.sqrt(4 * Math.PI)))
    const loo = mul(sumOf(mul(kernel(lh, 0.5), M)), 2 / (n * (n - 1) * Math.sqrt(2 * Math.PI)))
    return sumOf(div(sub(loo, isq), h))
  }
}

function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

describe('fused cross-validation criteria', () => {
  for (const method of ['likelihood', 'least-squares'] as const) {
    it(`${method}: the criterion equals the tensor expression with its sums in storage order to the bit, and the criterion and its derivative the expressions as they are to 1e-12`, () => {
      let nanSlopes = 0
      let worst = 0
      for (let trial = 0; trial < 36; trial++) {
        const u = lcg(100 + trial)
        const n = 3 + Math.floor(u() * 30)
        const ties = trial % 3 === 0
        const outlier = trial % 4 === 2
        const scale = trial % 2 === 0 ? 1 : 100
        const a = new Float64Array(n)
        for (let i = 0; i < n; i++)
          a[i] = outlier && i === 0 ? 1e4 : ties ? Math.floor(u() * 6) : (u() + u() + u() - 1.5) * scale
        const f = reference(a, method, inOrderSum)
        const pairwise = reference(a, method)
        const dPairwise = grad(pairwise)
        const fused = bandwidthCriterionFunctions(a, method)
        for (let k = 0; k < 6; k++) {
          // Log bandwidths from about e^-18 (the kernels underflow) to e^2.
          const lh = trial % 5 === 1 ? (u() - 0.9) * 20 : (u() - 0.5) * 5
          expect(fused.value(lh), `n = ${n}, log h = ${lh}: value`).toBe(item(f(vec([lh]))))
          // The derivative of the expressions as they are: its sums (those of the forward pass and those that fold the cotangent of a
          // scalar back from the n x n pairs) are numpy's pairwise ones, so it is the same number up to the order of the additions.
          const agree = (got: number, want: number, what: string): void => {
            if (Number.isNaN(want)) {
              expect(got, what).toBeNaN()
            } else if (!Number.isFinite(want)) {
              expect(got, what).toBe(want)
            } else {
              const relative = Math.abs(got - want) / Math.max(Math.abs(want), 1e-300)
              worst = Math.max(worst, relative)
              expect(relative, what).toBeLessThan(1e-12)
            }
          }
          agree(fused.value(lh), item(pairwise(vec([lh]))), `n = ${n}, log h = ${lh}: value against the pairwise sums`)
          const slope = item(dPairwise(asTensor([lh])) as Tensor)
          if (Number.isNaN(slope)) nanSlopes += 1
          agree(fused.slope(lh), slope, `n = ${n}, log h = ${lh}: slope against the pairwise sums`)
        }
      }
      // The likelihood sweep includes bandwidths at which a row of the kernel matrix underflows: its derivative is NaN.
      if (method === 'likelihood') expect(nanSlopes).toBeGreaterThan(0)
      expect(worst).toBeLessThan(1e-12)
    })
  }

  it('the likelihood derivative is the same whether it reads the kernel values back or computes them again', () => {
    for (let trial = 0; trial < 12; trial++) {
      const u = lcg(300 + trial)
      const a = Float64Array.from({ length: 4 + trial * 3 }, () => u() * 3)
      const kept = bandwidthCriterionFunctions(a, 'likelihood')
      const again = bandwidthCriterionFunctions(a, 'likelihood', 0)
      for (const lh of [-3, -1.2, -0.4, 0.8])
        expect(again.slope(lh), `n = ${a.length}, log h = ${lh}`).toBe(kept.slope(lh))
    }
  })
})
