import { describe, expect, it } from 'vitest'
import { abs, matmul, max, reshape, sub, toFlat } from '../../tensor/index.ts'
import { runAlgorithm } from '../../trace/index.ts'
import { loessAlgorithm, loessFit, loessSpan } from './loess-diagnostics.ts'
import { loess } from './smoothers.ts'

const x = [0, 0.2, 0.5, 0.6, 1.1, 1.4, 1.5, 2, 2.3, 2.9, 3, 3.6]
const y = [0.1, 0.5, 0.9, 1.1, 0.8, 4, 0.2, -0.7, -1, -0.5, -0.2, 0.4]
const largest = (a: unknown, b: unknown): number => toFlat(max(abs(sub(a as never, b as never))))[0] as number

describe('LOESS diagnostics', () => {
  it('is the fit of loess, and its smoother matrix gives it', () => {
    for (const options of [{ degree: 2 }, { degree: 1, family: 'symmetric', span: 0.6 }] as const) {
      const fit = loessFit(x, y, options)
      expect(largest(fit.fitted, loess(x, y, options))).toBeLessThan(1e-8)
      expect(largest(reshape(matmul(fit.hat, reshape(y as never, [12, 1])), [12]), fit.fitted)).toBeLessThan(1e-10)
      const at = [0.3, 2.5]
      expect(largest(loessFit(x, y, options, at).fitted, loess(x, y, options, at))).toBeLessThan(1e-8)
    }
  })

  it('gives the local polynomial at a point', () => {
    const local = loessFit(x, y, { degree: 2, span: 0.5 }).localFit(1.2)
    expect(local.value).toBeCloseTo(toFlat(local.coefficients)[0] as number, 10)
    expect(largest(local.value, matmul(local.equivalentKernel, y as never))).toBeLessThan(1e-10)
    expect(toFlat(local.weights).filter((w) => (w as number) > 0).length).toBeLessThanOrEqual(6)
    expect(local.halfWidth).toBeGreaterThan(0)
  })

  it('downweights an outlier pass by pass', () => {
    const run = runAlgorithm(loessAlgorithm(x, y, { family: 'symmetric', degree: 1 }), { maxSteps: 10 })
    expect(run.state.t).toBe(5)
    expect(toFlat(run.state.robustness)[5]).toBe(0)
  })

  it('chooses a span between too rough and too smooth, and refuses bad settings', () => {
    const choice = loessSpan(x, y, { spans: [0.4, 0.7, 1] })
    expect(toFlat(choice.spans)).toContain(choice.span)
    expect(() => loessFit(x, y, { span: 0 })).toThrow(/span/)
    expect(() => loessFit([1, 2], [1, 2], { degree: 2 })).toThrow(/points/)
    expect(() => loessSpan(x, y, { spans: [] })).toThrow()
  })
})
