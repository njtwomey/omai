import { describe, expect, it } from 'vitest'
import { messages, metricSeries, recorder, runAlgorithm, tracePolicy } from '../trace/index.ts'
import { smo, smoAlgorithm, smoRho } from './index.ts'

// The six points of the worked example of a linear soft-margin SVM.
const X: readonly (readonly [number, number])[] = [
  [1, 1],
  [2, 1],
  [1, 2],
  [2, 2],
  [4, 3],
  [4, 1],
]
const Y = [-1, -1, -1, 1, 1, 1]
const C = 0.5
const n = X.length
const gram = X.map((a) => X.map((b) => a[0] * b[0] + a[1] * b[1]))
const dual = {
  Q: gram.map((row, i) => row.map((k, j) => (Y[i] ?? 1) * (Y[j] ?? 1) * k)),
  p: Y.map(() => -1),
  y: Y,
  C,
}
const exact = {
  tol: 1e-9,
  selection: 'first-order',
  shrinking: false,
  tieBreak: 'lowest-index',
  recordBias: true,
} as const

interface Step {
  readonly i: number
  readonly j: number
  readonly alpha: number[]
  readonly b: number
}

/**
 * Platt's SMO written out as the worked example does it: from alpha = 0 and b = 0, the pair is the maximal violating one
 * (i minimises the error E over the points whose alpha can raise y f, j maximises it over those whose alpha can lower
 * it, ties to the lower index), alpha_j is updated in closed form and clipped to its box, and the threshold after the
 * step is Platt's b1 if alpha_i is free, b2 if alpha_j is free, else their mean.
 */
function plattSmo(tol: number, maxIterations: number): Step[] {
  const alpha = Y.map(() => 0)
  let b = 0
  const steps: Step[] = []
  const eps = 1e-12
  for (let it = 0; it < maxIterations; it++) {
    const E = X.map((_, t) => {
      let f = b
      for (let s = 0; s < n; s++) f += (alpha[s] ?? 0) * (Y[s] ?? 1) * (gram[s]?.[t] ?? 0)
      return f - (Y[t] ?? 1)
    })
    let i = -1
    let j = -1
    for (let t = 0; t < n; t++) {
      const yt = Y[t] ?? 1
      const at = alpha[t] ?? 0
      const up = yt > 0 ? at < C - eps : at > eps
      const low = yt > 0 ? at > eps : at < C - eps
      if (up && (i < 0 || (E[t] ?? 0) < (E[i] ?? 0))) i = t
      if (low && (j < 0 || (E[t] ?? 0) > (E[j] ?? 0))) j = t
    }
    if (i < 0 || j < 0) break
    if ((E[j] ?? 0) - (E[i] ?? 0) <= tol) break
    const k = (a: number, c: number): number => gram[a]?.[c] ?? 0
    const eta = Math.max(k(i, i) + k(j, j) - 2 * k(i, j), 1e-12)
    const aiOld = alpha[i] ?? 0
    const ajOld = alpha[j] ?? 0
    const yi = Y[i] ?? 1
    const yj = Y[j] ?? 1
    const unclipped = ajOld + (yj * ((E[i] ?? 0) - (E[j] ?? 0))) / eta
    const [lo, hi] =
      yi !== yj
        ? [Math.max(0, ajOld - aiOld), Math.min(C, C + ajOld - aiOld)]
        : [Math.max(0, aiOld + ajOld - C), Math.min(C, aiOld + ajOld)]
    const aj = Math.min(Math.max(unclipped, lo), hi)
    const ai = aiOld + yi * yj * (ajOld - aj)
    const b1 = b - (E[i] ?? 0) - yi * (ai - aiOld) * k(i, i) - yj * (aj - ajOld) * k(i, j)
    const b2 = b - (E[j] ?? 0) - yi * (ai - aiOld) * k(i, j) - yj * (aj - ajOld) * k(j, j)
    const free = (a: number): boolean => a > eps && a < C - eps
    b = free(ai) ? b1 : free(aj) ? b2 : (b1 + b2) / 2
    alpha[i] = ai
    alpha[j] = aj
    steps.push({ i, j, alpha: [...alpha], b })
  }
  return steps
}

describe('smoAlgorithm with the conventions of Platt', () => {
  const reference = plattSmo(1e-9, 200)

  it('takes the steps of the worked example one by one: the pair, the multipliers and the threshold after each', () => {
    expect(reference.length).toBeGreaterThan(3)
    const algorithm = smoAlgorithm(dual, exact)
    expect(runAlgorithm(algorithm, { maxSteps: 0 }).state.plattBias).toBe(0)
    reference.forEach((expected, k) => {
      const s = runAlgorithm(algorithm, { maxSteps: k + 1 }).state
      expect(s.pair).toEqual([expected.i, expected.j])
      s.alpha.forEach((v, t) => {
        expect(v).toBeCloseTo(expected.alpha[t] ?? Number.NaN, 12)
      })
      expect(s.plattBias).toBeCloseTo(expected.b, 12)
    })
    // The reference stops where the engine does: no pair violates by more than the tolerance.
    const done = runAlgorithm(algorithm, { maxSteps: 500 })
    expect(done.status).toBe('converged')
    expect(done.state.iterations).toBe(reference.length)
  })

  it('differs from the libsvm convention only in which of equal violators it takes', () => {
    const lowest = runAlgorithm(smoAlgorithm(dual, exact), { maxSteps: 1 }).state
    const highest = runAlgorithm(smoAlgorithm(dual, { ...exact, tieBreak: 'highest-index' }), { maxSteps: 1 }).state
    // From alpha = 0 every point of a class violates equally: the first index or the last of each.
    expect(lowest.pair).toEqual([3, 0])
    expect(highest.pair).toEqual([5, 2])
    // The default is the highest index, and both conventions reach the same solution.
    const { tieBreak: _unset, ...withoutTie } = exact
    const byDefault = runAlgorithm(smoAlgorithm(dual, withoutTie), { maxSteps: 1 }).state
    expect(byDefault.pair).toEqual([5, 2])
    const a = runAlgorithm(smoAlgorithm(dual, exact), { maxSteps: 500 }).state.alpha
    const b = runAlgorithm(smoAlgorithm(dual, { ...exact, tieBreak: 'highest-index' }), { maxSteps: 500 }).state.alpha
    a.forEach((v, t) => {
      expect(v).toBeCloseTo(b[t] ?? Number.NaN, 7)
    })
  })

  it('ends with the threshold the solution implies: the b of Platt is minus the rho of libsvm', () => {
    const end = runAlgorithm(smoAlgorithm(dual, exact), { maxSteps: 500 }).state
    const r = smo(dual, { tol: 1e-9, selection: 'first-order', shrinking: false })
    expect(end.rho).toBeCloseTo(r.rho, 8)
    expect(end.plattBias).toBeCloseTo(-r.rho, 8)
    expect(end.rho).toBeCloseTo(smoRho(end.alpha, end.grad, Float64Array.from(Y), new Float64Array(n).fill(C)), 12)
  })

  it('puts the threshold on the tape beside the working pair, and leaves the tape alone unless asked', () => {
    const rec = recorder()
    const result = runAlgorithm(smoAlgorithm(dual, exact), {
      maxSteps: 500,
      tracer: rec,
      policy: tracePolicy({ messages: true }),
    })
    const run = rec.run()
    const b = metricSeries(run, 'plattBias').values
    // One observation at the start and after every step, the last of them the one that finds no violator.
    expect(b.length).toBe(metricSeries(run, 'objective').values.length)
    expect(b.length).toBe(result.state.iterations + 2)
    expect(b.slice(1, 4)).toEqual(reference.slice(0, 3).map((s) => expect.closeTo(s.b, 12)))
    expect(metricSeries(run, 'rho').values.length).toBe(b.length)
    expect(messages(run, 'workingSet').length).toBe(result.state.iterations)
    const plain = recorder()
    const quiet = runAlgorithm(smoAlgorithm(dual, { ...exact, recordBias: false }), { maxSteps: 500, tracer: plain })
    expect(metricSeries(plain.run(), 'plattBias').values).toEqual([])
    expect(metricSeries(plain.run(), 'rho').values).toEqual([])
    expect('rho' in quiet.state || 'plattBias' in quiet.state).toBe(false)
    // Recording the bias does not change the path of the multipliers.
    expect(Array.from(quiet.state.alpha)).toEqual(Array.from(result.state.alpha))
  })

  it('reports rho over the variables not shrunk while shrinking, and over all of them in the end', () => {
    // A larger problem: a Gram matrix from a smooth kernel, a label that is mostly separable, with shrinking on.
    const m = 60
    const pts = Array.from({ length: m }, (_, i) => [Math.sin(0.37 * i), Math.cos(0.91 * i)])
    const labels = pts.map((p, i) => ((p[0] ?? 0) + 0.3 * (p[1] ?? 0) + 0.2 * Math.sin(5 * i) > 0 ? 1 : -1))
    const K = pts.map((a) =>
      pts.map((b) => Math.exp(-2 * ((a[0] ?? 0) - (b[0] ?? 0)) ** 2 - 2 * ((a[1] ?? 0) - (b[1] ?? 0)) ** 2)),
    )
    const big = {
      Q: K.map((row, i) => row.map((k, j) => (labels[i] ?? 1) * (labels[j] ?? 1) * k)),
      p: labels.map(() => -1),
      y: labels,
      C: 1,
    }
    const run = runAlgorithm(smoAlgorithm(big, { tol: 1e-6, recordBias: true }), { maxSteps: 5000 })
    expect(run.status).toBe('converged')
    const reference = smo(big, { tol: 1e-6 })
    expect(run.state.rho).toBeCloseTo(reference.rho, 8)
    expect(Number.isFinite(run.state.plattBias)).toBe(true)
  })
})
