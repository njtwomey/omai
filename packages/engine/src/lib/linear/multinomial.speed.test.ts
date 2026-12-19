import { describe, expect, it, vi } from 'vitest'
import { matrixView } from '../estimator/index.ts'
import { flatObjective } from '../optim/index.ts'
import { key, normal, randint } from '../random/index.ts'
import { add, mul, reshape, toFlat } from '../tensor/index.ts'
import { multinomial, multinomialSmoothProblem } from './multinomial.ts'

// The matmuls the estimator asks for through the tensor index, counted in multiply-adds and calls.
const counted = vi.hoisted(() => ({ macs: 0, calls: 0 }))
vi.mock('../tensor/index.ts', async (original) => {
  const actual = await original<typeof import('../tensor/index.ts')>()
  return {
    ...actual,
    matmul: (a: never, b: never): unknown => {
      const out = actual.matmul(a, b)
      counted.calls += 1
      counted.macs += actual.sizeOf(out.shape) * (actual.asTensor(a).shape.at(-1) ?? 1)
      return out
    },
  }
})

const n = 300
const classes = 4
const features = 5
const labels = randint(key(2), [n], 0, classes)
const x = add(normal(key(1), [n, features]), mul(reshape(labels, [n, 1]), 0.6))
const weights = add(mul(normal(key(3), [n]), 0.0), 1)

/** The Hessian and gradient of the penalised mean objective from the definitions, row by row, with no tensor products. */
function reference(
  theta: readonly number[],
  alpha: number,
  intercept: boolean,
  w: readonly number[],
): { objective: number; grad: number[]; hessian: number[][] } {
  const rows = toFlat(x)
  const y = toFlat(labels)
  const free = Array.from({ length: classes }, (_, c) => c).filter((c) => alpha > 0 || c > 0)
  const r = features + (intercept ? 1 : 0)
  const m = free.length * r
  const total = w.reduce((a, b) => a + b, 0)
  const z = (i: number, k: number): number => (k < features ? (rows[i * features + k] as number) : 1)
  const grad = new Array<number>(m).fill(0)
  const hessian = Array.from({ length: m }, () => new Array<number>(m).fill(0))
  let objective = 0
  for (let i = 0; i < n; i++) {
    const logits = Array.from({ length: classes }, () => 0)
    for (const [f, c] of free.entries())
      for (let k = 0; k < r; k++) logits[c] = (logits[c] as number) + z(i, k) * (theta[f * r + k] as number)
    const top = Math.max(...logits)
    const e = logits.map((l) => Math.exp(l - top))
    const sum = e.reduce((a, b) => a + b, 0)
    const p = e.map((v) => v / sum)
    const wi = (w[i] as number) / total
    objective -= wi * Math.log(p[y[i] as number] as number)
    for (const [f, c] of free.entries()) {
      for (let k = 0; k < r; k++)
        grad[f * r + k] = (grad[f * r + k] as number) + wi * ((p[c] as number) - (y[i] === c ? 1 : 0)) * z(i, k)
      for (const [g, c2] of free.entries())
        for (let a = 0; a < r; a++)
          for (let b = 0; b < r; b++)
            (hessian[f * r + a] as number[])[g * r + b] =
              ((hessian[f * r + a] as number[])[g * r + b] as number) +
              wi * (p[c] as number) * ((c === c2 ? 1 : 0) - (p[c2] as number)) * z(i, a) * z(i, b)
    }
  }
  for (const f of free.keys())
    for (let k = 0; k < features; k++) {
      const t = theta[f * r + k] as number
      objective += (alpha * t * t) / 2
      grad[f * r + k] = (grad[f * r + k] as number) + alpha * t
      ;(hessian[f * r + k] as number[])[f * r + k] = ((hessian[f * r + k] as number[])[f * r + k] as number) + alpha
    }
  return { objective, grad, hessian }
}

const problemOf = (w: readonly number[]): Parameters<typeof multinomialSmoothProblem>[0] => ({
  x: matrixView(x, 'speed'),
  codes: toFlat(labels),
  w,
  nClasses: classes,
})

describe('multinomial objective as tensor products', () => {
  const unit = Array.from({ length: n }, () => 1)
  const uneven = Array.from({ length: n }, (_, i) => 1 + (i % 3))

  it.each([
    { alpha: 0, intercept: true, w: unit },
    { alpha: 0.3, intercept: true, w: uneven },
    { alpha: 0.05, intercept: false, w: uneven },
    { alpha: 0, intercept: false, w: unit },
  ])(
    'has the value, gradient and Hessian of the definition (alpha $alpha, intercept $intercept)',
    ({ alpha, intercept, w }) => {
      const free = alpha > 0 ? classes : classes - 1
      const m = free * (features + (intercept ? 1 : 0))
      const theta = toFlat(mul(normal(key(5), [m]), 0.4))
      const want = reference(theta, alpha, intercept, w)
      const problem = multinomialSmoothProblem(problemOf(w), { alpha, fitIntercept: intercept })
      const flat = flatObjective(problem.objective, new Float64Array(m))
      expect(flat.value(theta)).toBeCloseTo(want.objective, 12)
      const dense = want.hessian.flat()
      for (const [i, v] of flat.valueAndGrad(theta).grad.entries()) expect(v).toBeCloseTo(want.grad[i] as number, 12)
      for (const [i, v] of flat.hessian(theta).entries()) expect(v).toBeCloseTo(dense[i] as number, 12)
    },
  )
})

describe('multinomial fit cost', () => {
  const fit = (): ReturnType<ReturnType<typeof multinomial>['fit']> =>
    multinomial({ alpha: 1e-3, maxIterations: 30 }).fit({ x, y: labels, weights })

  it('forms the covariance of the Wald table only when it is read, and then once', () => {
    counted.macs = 0
    counted.calls = 0
    const f = fit()
    const afterFit = counted.macs
    expect(afterFit).toBeGreaterThan(0)
    const first = f.params.covariance
    const afterCovariance = counted.macs
    expect(afterCovariance).toBeGreaterThan(afterFit)
    // One Hessian: the blocks of the upper triangle, each Z' diag(c) Z of r x n by n x r.
    const r = features + 1
    const blocks = (classes * (classes + 1)) / 2
    expect(afterCovariance - afterFit).toBe(blocks * r * n * r)
    expect(f.params.covariance).toBe(first)
    expect(counted.macs).toBe(afterCovariance)
    expect(first.length).toBe(classes * r)
  })

  it('evaluates the value, the gradient and the Hessian at one point with one pass over the rows', () => {
    const problem = multinomialSmoothProblem(problemOf(Array.from({ length: n }, () => 1)), { alpha: 0.1 })
    const m = classes * (features + 1)
    const flat = flatObjective(problem.objective, new Float64Array(m))
    const at = Array.from({ length: m }, (_, i) => 0.01 * i)
    counted.calls = 0
    flat.value(at)
    const one = counted.calls
    flat.valueAndGrad(at)
    flat.hessian(at)
    // The logits, the probabilities and the (P - Y)' Z product are formed once for the point; the gradient adds its one
    // product and the Hessian its blocks, and nothing is evaluated a second time.
    const blocks = (classes * (classes + 1)) / 2
    expect(counted.calls - one).toBe(blocks + 1)
  })

  it('takes Newton steps whose count does not grow with the number of rows', () => {
    // The count of one draw is heavy-tailed (one draw in forty takes 26 evaluations where the others take 8 to 14, and which
    // draw does depends on the last bits of the arithmetic), so the claim is about the median over several draws.
    const median = (rows: number): number => {
      const counts = Array.from({ length: 9 }, (_, s) => {
        const yy = randint(key(100 + s), [rows], 0, classes)
        const xx = add(normal(key(200 + s), [rows, features]), mul(reshape(yy, [rows, 1]), 0.6))
        return multinomial({ alpha: 1e-3, maxIterations: 30 }).fit({ x: xx, y: yy }).params.iterations
      })
      return counts.sort((a, b) => a - b)[4] as number
    }
    expect(median(2000)).toBeLessThanOrEqual(median(200) + 3)
  })
})
