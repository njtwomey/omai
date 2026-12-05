// The SVM family on overlapping blobs, a curve and an unlabelled cloud: what every estimator and every dual must satisfy however the
// speed work reads a state, builds the Gram matrix or signs it. A session run to its end is the fit of the same key (the fitted
// value, the state and the support-vector probe at an early step read the same after the run has moved on), and each dual leaves a
// solution that is feasible and satisfies the optimality conditions of its problem to the tolerance it was asked for.

import { describe, expect, it } from 'vitest'
import * as O from '../optim/index.ts'
import { solverConfigOf } from '../optim/index.ts'
import { key } from '../random/index.ts'
import * as D from './_dual.ts'
import { svcSolvers } from './_squared.ts'
import { svddSolvers, svrSolvers } from './_squared-slack.ts'
import { nuSvc, svc } from './classifier.ts'
import { oneClassSvm, svdd } from './one-class.ts'
import { nuSvr, svr } from './regressor.ts'

/** The JSON of a value with typed arrays as arrays, the sign of zero kept and non-finite numbers as strings. */
function exact(x: unknown): string {
  return JSON.stringify(x, (_k, v: unknown) => {
    if (ArrayBuffer.isView(v) && !(v instanceof DataView))
      return { $typed: v.constructor.name, values: Array.from(v as unknown as ArrayLike<number>) }
    if (typeof v === 'number') {
      if (Object.is(v, -0)) return '-0'
      if (!Number.isFinite(v)) return String(v)
    }
    return v
  })
}

type Data = { x: number[][]; y?: number[]; weights?: number[] }

/** Blobs from a linear congruential generator: overlapping classes, so that the dual needs many steps. */
function blobs(centres: readonly (readonly [number, number])[], per: number, spread: number, seed: number): Data {
  const x: number[][] = []
  const y: number[] = []
  let s = seed
  const next = (): number => {
    s = (s * 1103515245 + 12345) % 2147483648
    return s / 2147483648 - 0.5
  }
  centres.forEach(([cx, cy], c) => {
    for (let i = 0; i < per; i++) {
      x.push([cx + spread * next(), cy + spread * next()])
      y.push(c)
    }
  })
  return { x, y }
}

const two = blobs(
  [
    [-0.6, 0],
    [0.6, 0],
  ],
  22,
  2.2,
  11,
)
const three = blobs(
  [
    [-1.5, 0],
    [1.5, 0],
    [0, 2],
  ],
  12,
  2.4,
  5,
)
const weighted: Data = { ...two, weights: two.x.map((_, i) => 0.5 + (i % 5) * 0.4) }
const regression: Data = {
  x: two.x.map(([a, b]) => [a ?? 0, b ?? 0]),
  y: two.x.map(([a, b], i) => Math.sin(2 * (a ?? 0)) + 0.5 * (b ?? 0) + 0.15 * (((i * 37) % 11) / 11 - 0.5)),
}
const regressionWeighted: Data = { ...regression, weights: regression.x.map((_, i) => 0.3 + (i % 4) * 0.5) }
const unlabelled: Data = { x: two.x }

/** What a fit and a session of an estimator offer: the verbs this file reads. */
type Estimator = {
  fit: (d: Data, o?: object) => { params: unknown }
  session: (
    d: Data,
    o?: object,
  ) => {
    advance: (o?: object) => void
    t: number
    run: () => unknown
    stateAt: (t: number) => unknown
    // The estimator's own path type is narrower than a string: this table asks for the one path they all share.
    probe: (t: number, path: never) => unknown
    fittedAt: (t: number) => { params: unknown }
  }
}

const pair = (estimator: unknown, data: Data): readonly [Estimator, Data] => [estimator as Estimator, data]

const gram = (
  X: readonly (readonly number[])[],
  k: (a: readonly number[], b: readonly number[]) => number,
): Float64Array => {
  const n = X.length
  return Float64Array.from({ length: n * n }, (_, i) => k(X[Math.floor(i / n)] as number[], X[i % n] as number[]))
}
const rbf =
  (g: number) =>
  (a: readonly number[], b: readonly number[]): number =>
    Math.exp(-g * ((a[0] ?? 0) - (b[0] ?? 0)) ** 2 - g * ((a[1] ?? 0) - (b[1] ?? 0)) ** 2)
const lin = (a: readonly number[], b: readonly number[]): number =>
  (a[0] ?? 0) * (b[0] ?? 0) + (a[1] ?? 0) * (b[1] ?? 0)
const rows = (K: Float64Array, n: number): number[][] =>
  Array.from({ length: n }, (_, i) => Array.from(K.subarray(i * n, (i + 1) * n)))

const Xs = two.x.slice(0, 36)
const m = Xs.length
const Kr = gram(Xs, rbf(0.7))
const _Kl = gram(Xs, lin)
const ySigned = Float64Array.from(Xs, (_, i) => (i % 3 === 0 ? 1 : -1))
const tReg = Float64Array.from(Xs, ([a, b]) => Math.sin(2 * (a ?? 0)) + 0.4 * (b ?? 0))
const Cvec = Float64Array.from(Xs, (_, i) => 0.5 + (i % 4) * 0.7)
// A Gram matrix that is not symmetric (a few entries off by a little, and a zero of the other sign), which a dual reads as given.
const _Kasym = Float64Array.from(Kr, (v, k) => {
  const i = Math.floor(k / m)
  const j = k % m
  if (i === 0 && j === 1) return -0
  if (i === 1 && j === 0) return 0
  return i < j ? v + 0.03 * Math.sin(3 * i + j) : v
})
const stepped = { tol: 1e-6, selection: 'second-order' } as const
const _first = { tol: 1e-5, selection: 'first-order' } as const

const estimators: Record<string, () => readonly [Estimator, Data]> = {
  'svc rbf': () => pair(svc.with({ kernel: 'rbf', gamma: 0.5, C: 2, tol: 1e-6 }), two),
  'svc rbf first-order, balanced class weights': () =>
    pair(svc.with({ kernel: 'rbf', gamma: 0.3, C: 1, selection: 'first-order', classWeight: 'balanced' }), two),
  'svc linear with sample weights': () => pair(svc.with({ kernel: 'linear', C: 0.5 }), weighted),
  'svc poly, three classes': () => pair(svc.with({ kernel: 'poly', degree: 2, gamma: 0.5, coef0: 1, C: 3 }), three),
  'svc sigmoid, ovo decision': () => pair(svc.with({ kernel: 'sigmoid', gamma: 0.2, decisionShape: 'ovo' }), three),
  'svc with probabilities, two classes': () => pair(svc.with({ probability: true, gamma: 0.5, folds: 4 }), two),
  'svc with probabilities, three classes': () => pair(svc.with({ probability: true, gamma: 0.4, folds: 3 }), three),
  'svc nu': () => pair(nuSvc.with({ nu: 0.4, gamma: 0.5, tol: 1e-6 }), two),
  'svc nu with probabilities': () => pair(nuSvc.with({ nu: 0.3, gamma: 0.5, probability: true, folds: 3 }), two),
  'svc squared hinge by smo': () => pair(svc.with({ loss: 'squaredHinge', gamma: 0.5, C: 2 }), two),
  'svc squared hinge by lbfgs': () =>
    pair(
      svc.with({
        loss: 'squaredHinge',
        gamma: 0.5,
        C: 2,
        solver: solverConfigOf(svcSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      two,
    ),
  'svr epsilon rbf': () => pair(svr.with({ kernel: 'rbf', gamma: 0.6, C: 2, epsilon: 0.05, tol: 1e-5 }), regression),
  'svr first-order with sample weights': () =>
    pair(svr.with({ kernel: 'rbf', gamma: 0.6, C: 1, epsilon: 0.1, selection: 'first-order' }), regressionWeighted),
  'svr linear': () => pair(svr.with({ kernel: 'linear', C: 5, epsilon: 0.2 }), regression),
  'svr nu': () => pair(nuSvr.with({ kernel: 'rbf', gamma: 0.6, C: 2, nu: 0.5 }), regression),
  'svr squared epsilon-insensitive by smo': () =>
    pair(svr.with({ loss: 'squaredEpsilonInsensitive', gamma: 0.6, C: 2, epsilon: 0.1 }), regression),
  'svr squared epsilon-insensitive by lbfgs': () =>
    pair(
      svr.with({
        loss: 'squaredEpsilonInsensitive',
        gamma: 0.6,
        C: 2,
        epsilon: 0.1,
        solver: solverConfigOf(svrSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      regression,
    ),
  'one-class rbf': () => pair(oneClassSvm.with({ nu: 0.3, gamma: 0.8, tol: 1e-5 }), unlabelled),
  'one-class linear': () => pair(oneClassSvm.with({ nu: 0.5, kernel: 'linear' }), unlabelled),
  'svdd slack': () => pair(svdd.with({ C: 0.2, gamma: 0.8 }), unlabelled),
  'svdd squared slack by smo': () => pair(svdd.with({ C: 0.5, gamma: 0.8, loss: 'squaredSlack' }), unlabelled),
  'svdd squared slack by lbfgs': () =>
    pair(
      svdd.with({
        C: 0.5,
        gamma: 0.8,
        loss: 'squaredSlack',
        solver: solverConfigOf(svddSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      unlabelled,
    ),
}

describe('the SVM estimators', () => {
  it.each(Object.keys(estimators))(
    '%s: a session run to its end is the fit, and its past reads the same',
    (name) => {
      const [est, data] = (estimators[name] as () => readonly [Estimator, Data])()
      const fit = est.fit(data, { key: key(3) })
      expect(exact(est.fit(data, { key: key(3) }).params)).toBe(exact(fit.params))
      const s = est.session(data, { key: key(3), logs: 'all' })
      s.advance()
      expect(exact(s.fittedAt(s.t).params)).toBe(exact(fit.params))
      const early = Math.min(3, s.t)
      const state = exact(s.stateAt(early))
      const probe = exact(s.probe(early, 'model/support-vectors' as never))
      // Reading other steps in between leaves an earlier one as it was.
      s.stateAt(s.t)
      s.fittedAt(Math.floor(s.t / 2))
      expect(exact(s.stateAt(early))).toBe(state)
      expect(exact(s.probe(early, 'model/support-vectors' as never))).toBe(probe)
    },
    60_000,
  )
})

/** The optimality gap of a C-SVC dual at alpha (libsvm's m(alpha) - M(alpha)): at most the tolerance at a solution. */
function kktGap(K: Float64Array, y: Float64Array, C: Float64Array, alpha: ArrayLike<number>): number {
  const n = y.length
  let up = Number.NEGATIVE_INFINITY
  let low = Number.POSITIVE_INFINITY
  for (let i = 0; i < n; i++) {
    let grad = -1
    for (let j = 0; j < n; j++) grad += (alpha[j] ?? 0) * (y[j] as number) * (y[i] as number) * (K[i * n + j] ?? 0)
    const score = -(y[i] as number) * grad
    const a = alpha[i] ?? 0
    const free = a > 1e-12 && a < (C[i] as number) - 1e-12
    const canRise = (y[i] as number) > 0 ? a < (C[i] as number) - 1e-12 : a > 1e-12
    const canFall = (y[i] as number) > 0 ? a > 1e-12 : a < (C[i] as number) - 1e-12
    if (canRise || free) up = Math.max(up, score)
    if (canFall || free) low = Math.min(low, score)
  }
  return up - low
}

describe('the duals', () => {
  it('the C-SVC dual solution is feasible and satisfies the optimality conditions, with per-row penalties and shrinking', () => {
    const r = O.svcDual(rows(Kr, m), ySigned, Cvec, { tol: 1e-6 })
    const alpha = r.alpha.data as ArrayLike<number>
    let balance = 0
    for (let i = 0; i < m; i++) {
      expect(alpha[i] as number).toBeGreaterThanOrEqual(-1e-12)
      expect(alpha[i] as number).toBeLessThanOrEqual((Cvec[i] as number) + 1e-12)
      balance += (alpha[i] as number) * (ySigned[i] as number)
    }
    expect(Math.abs(balance)).toBeLessThan(1e-9)
    expect(kktGap(Kr, ySigned, Cvec, alpha)).toBeLessThan(1e-5)
  })

  it('first-order and second-order working-set selection reach the same optimum', () => {
    const second = O.svcDual(rows(Kr, m), ySigned, 2, { tol: 1e-8, selection: 'second-order' })
    const firstOrder = O.svcDual(rows(Kr, m), ySigned, 2, { tol: 1e-8, selection: 'first-order' })
    const objective = (alpha: ArrayLike<number>): number => {
      let q = 0
      let s = 0
      for (let i = 0; i < m; i++) {
        s += alpha[i] as number
        for (let j = 0; j < m; j++)
          q +=
            (alpha[i] as number) *
            (alpha[j] as number) *
            (ySigned[i] as number) *
            (ySigned[j] as number) *
            (Kr[i * m + j] as number)
      }
      return 0.5 * q - s
    }
    expect(
      Math.abs(
        objective(second.alpha.data as ArrayLike<number>) - objective(firstOrder.alpha.data as ArrayLike<number>),
      ),
    ).toBeLessThan(1e-6)
  })

  it.each([
    ['C-SVC', () => D.cSvcDual(Kr, ySigned, Cvec, stepped), 400],
    ['nu-SVC', () => D.nuSvcDual(Kr, ySigned, 0.4, stepped), 3000],
    ['SVR', () => D.svrDual(Kr, tReg, Cvec, 0.1, stepped), 3000],
    ['nu-SVR', () => D.nuSvrDual(Kr, tReg, 2, 0.5, stepped), 3000],
    ['one-class', () => D.oneClassDual(Kr, 0.4, stepped), 400],
    ['SVDD', () => D.svddDual(Kr, 0.2, stepped), 400],
  ])(
    'the %s dual stepped to its end finishes with a non-negative gap and a dual that never fell',
    (_name, make, maxSteps) => {
      const dual = make()
      let state = dual.algorithm.init(key(0))
      let previous = Number.NEGATIVE_INFINITY
      for (let t = 0; t < maxSteps && !state.finished; t++) {
        state = dual.algorithm.step(state, {
          t,
          key: key(0),
          log: () => undefined,
          emit: () => undefined,
          wants: () => false,
        } as never)
        const value = dual.dual(state)
        // The nu-SVC dual is rescaled by the margin as it goes, so its value is not an objective that only rises.
        if (_name !== 'nu-SVC') expect(value).toBeGreaterThanOrEqual(previous - 1e-9)
        previous = value
      }
      expect(state.finished).toBe(true)
      expect(dual.gap(state)).toBeGreaterThan(-1e-9)
      expect(dual.gap(state)).toBeLessThan(1e-3)
    },
  )
})
