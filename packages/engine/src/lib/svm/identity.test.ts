/**
 * The speed work on the SVM family (the per-step reads of a state, the set-up of the Gram matrix, the signed matrices of
 * the duals) changes no value. This table pins it: every case below is run and its whole output (the fitted parameters,
 * the tape of a fit, the tape of a session with every path logged, the state of the session at several steps, the
 * `model/support-vectors` probe, the exposition records and the reads of a dual at the steps of its algorithm) is reduced
 * to the SHA-256 of its JSON, with the sign of zero and non-finite numbers kept. The digests were taken from the code
 * before the speed work, so a changed bit anywhere in a state, a metric or a coefficient shows as a different digest.
 */

import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { bitExact } from '../../testing/pins.ts'
import * as O from '../optim/index.ts'
import { solverConfigOf } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { runAlgorithm } from '../trace/index.ts'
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

const digest = (x: unknown): string => createHash('sha256').update(exact(x)).digest('hex').slice(0, 24)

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

/** What a fit and a session of an estimator say, from its first step to its last. */
function whole(
  estimator: {
    fit: (d: Data, o?: object) => { params: unknown; run: unknown; exposition: unknown }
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
  },
  data: Data,
): string {
  const fit = estimator.fit(data, { key: key(3) })
  const s = estimator.session(data, { key: key(3), logs: 'all' })
  s.advance()
  const steps = [...new Set([0, 3, Math.floor(s.t / 2), s.t])].filter((t) => t >= 0 && t <= s.t)
  return digest({
    fit: { params: fit.params, run: fit.run, exposition: fit.exposition },
    tape: s.run(),
    steps,
    states: steps.map((t) => s.stateAt(t)),
    probes: steps.map((t) => s.probe(t, 'model/support-vectors' as never)),
    params: steps.map((t) => s.fittedAt(t).params),
  })
}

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

/** A dual stepped to the end, read at the steps of its algorithm. */
function reads(dual: D.Dual, extra: number = 400): string {
  const out: unknown[] = []
  let state = dual.algorithm.init(key(0))
  for (let t = 0; t < extra; t++) {
    if (t < 6 || t % 7 === 0 || state.finished) {
      out.push({
        t,
        state,
        expansion: dual.expansion(state),
        dual: dual.dual(state),
        gap: dual.gap(state),
        margins: dual.margins(state),
        tube: dual.tube?.(state),
      })
    }
    if (state.finished) break
    state = dual.algorithm.step(state, {
      t,
      key: key(0),
      log: () => undefined,
      emit: () => undefined,
      wants: () => false,
    } as never)
  }
  return digest(out)
}

/** The run-to-the-end functions of `optim`, whole. */
function ended(result: object): string {
  const r = result as { alpha: { data: unknown }; coef?: { data: unknown } }
  return digest({ ...r, alpha: r.alpha.data, coef: r.coef?.data })
}

const Xs = two.x.slice(0, 36)
const m = Xs.length
const Kr = gram(Xs, rbf(0.7))
const Kl = gram(Xs, lin)
const ySigned = Float64Array.from(Xs, (_, i) => (i % 3 === 0 ? 1 : -1))
const tReg = Float64Array.from(Xs, ([a, b]) => Math.sin(2 * (a ?? 0)) + 0.4 * (b ?? 0))
const Cvec = Float64Array.from(Xs, (_, i) => 0.5 + (i % 4) * 0.7)
// A Gram matrix that is not symmetric (a few entries off by a little, and a zero of the other sign), which a dual reads as given.
const Kasym = Float64Array.from(Kr, (v, k) => {
  const i = Math.floor(k / m)
  const j = k % m
  if (i === 0 && j === 1) return -0
  if (i === 1 && j === 0) return 0
  return i < j ? v + 0.03 * Math.sin(3 * i + j) : v
})
const stepped = { tol: 1e-6, selection: 'second-order' } as const
const first = { tol: 1e-5, selection: 'first-order' } as const

const cases: Record<string, () => string> = {
  'svc rbf': () => whole(svc.with({ kernel: 'rbf', gamma: 0.5, C: 2, tol: 1e-6 }), two),
  'svc rbf first-order, balanced class weights': () =>
    whole(svc.with({ kernel: 'rbf', gamma: 0.3, C: 1, selection: 'first-order', classWeight: 'balanced' }), two),
  'svc linear with sample weights': () => whole(svc.with({ kernel: 'linear', C: 0.5 }), weighted),
  'svc poly, three classes': () => whole(svc.with({ kernel: 'poly', degree: 2, gamma: 0.5, coef0: 1, C: 3 }), three),
  'svc sigmoid, ovo decision': () => whole(svc.with({ kernel: 'sigmoid', gamma: 0.2, decisionShape: 'ovo' }), three),
  'svc with probabilities, two classes': () => whole(svc.with({ probability: true, gamma: 0.5, folds: 4 }), two),
  'svc with probabilities, three classes': () => whole(svc.with({ probability: true, gamma: 0.4, folds: 3 }), three),
  'svc nu': () => whole(nuSvc.with({ nu: 0.4, gamma: 0.5, tol: 1e-6 }), two),
  'svc nu with probabilities': () => whole(nuSvc.with({ nu: 0.3, gamma: 0.5, probability: true, folds: 3 }), two),
  'svc squared hinge by smo': () => whole(svc.with({ loss: 'squaredHinge', gamma: 0.5, C: 2 }), two),
  'svc squared hinge by lbfgs': () =>
    whole(
      svc.with({
        loss: 'squaredHinge',
        gamma: 0.5,
        C: 2,
        solver: solverConfigOf(svcSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      two,
    ),
  'svr epsilon rbf': () => whole(svr.with({ kernel: 'rbf', gamma: 0.6, C: 2, epsilon: 0.05, tol: 1e-5 }), regression),
  'svr first-order with sample weights': () =>
    whole(svr.with({ kernel: 'rbf', gamma: 0.6, C: 1, epsilon: 0.1, selection: 'first-order' }), regressionWeighted),
  'svr linear': () => whole(svr.with({ kernel: 'linear', C: 5, epsilon: 0.2 }), regression),
  'svr nu': () => whole(nuSvr.with({ kernel: 'rbf', gamma: 0.6, C: 2, nu: 0.5 }), regression),
  'svr squared epsilon-insensitive by smo': () =>
    whole(svr.with({ loss: 'squaredEpsilonInsensitive', gamma: 0.6, C: 2, epsilon: 0.1 }), regression),
  'svr squared epsilon-insensitive by lbfgs': () =>
    whole(
      svr.with({
        loss: 'squaredEpsilonInsensitive',
        gamma: 0.6,
        C: 2,
        epsilon: 0.1,
        solver: solverConfigOf(svrSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      regression,
    ),
  'one-class rbf': () => whole(oneClassSvm.with({ nu: 0.3, gamma: 0.8, tol: 1e-5 }), unlabelled),
  'one-class linear': () => whole(oneClassSvm.with({ nu: 0.5, kernel: 'linear' }), unlabelled),
  'svdd slack': () => whole(svdd.with({ C: 0.2, gamma: 0.8 }), unlabelled),
  'svdd squared slack by smo': () => whole(svdd.with({ C: 0.5, gamma: 0.8, loss: 'squaredSlack' }), unlabelled),
  'svdd squared slack by lbfgs': () =>
    whole(
      svdd.with({
        C: 0.5,
        gamma: 0.8,
        loss: 'squaredSlack',
        solver: solverConfigOf(svddSolvers, { kind: 'lbfgs', gradTol: 1e-9 }),
      }),
      unlabelled,
    ),
  'dual svc rbf (reads)': () => reads(D.cSvcDual(Kr, ySigned, Cvec, stepped)),
  'dual svc linear first-order (reads)': () =>
    reads(D.cSvcDual(Kl, ySigned, Cvec, { tol: 1e-5, selection: 'first-order' })),
  'dual nu-svc (reads)': () => reads(D.nuSvcDual(Kr, ySigned, 0.4, stepped)),
  'dual svr (reads)': () => reads(D.svrDual(Kr, tReg, Cvec, 0.1, stepped), 3000),
  'dual nu-svr (reads)': () => reads(D.nuSvrDual(Kr, tReg, 2, 0.5, stepped), 3000),
  'dual one-class (reads)': () => reads(D.oneClassDual(Kr, 0.4, stepped)),
  'dual svdd (reads)': () => reads(D.svddDual(Kr, 0.2, stepped)),
  'dual svc, Gram matrix not symmetric (reads)': () => reads(D.cSvcDual(Kasym, ySigned, Cvec, stepped)),
  'dual nu-svc, Gram matrix not symmetric (reads)': () => reads(D.nuSvcDual(Kasym, ySigned, 0.4, stepped)),
  'dual svr, Gram matrix not symmetric (reads)': () => reads(D.svrDual(Kasym, tReg, Cvec, 0.1, stepped), 3000),
  'dual nu-svr, Gram matrix not symmetric (reads)': () => reads(D.nuSvrDual(Kasym, tReg, 2, 0.5, stepped), 3000),
  'dual svc on the rows of a larger Gram matrix (reads)': () =>
    reads(
      D.cSvcDual(
        Kr,
        Float64Array.of(1, -1, -1, 1, 1, -1),
        Float64Array.of(1, 2, 1, 2, 1, 2),
        stepped,
        [30, 2, 17, 5, 11, 8],
      ),
    ),
  'optim svcDual, Gram matrix not symmetric': () => ended(O.svcDual(rows(Kasym, m), ySigned, Cvec, { tol: 1e-6 })),
  'optim svrDual, Gram matrix not symmetric': () => ended(O.svrDual(rows(Kasym, m), tReg, 2, 0.1, { tol: 1e-5 })),
  'optim nuSvcDual, Gram matrix not symmetric': () => ended(O.nuSvcDual(rows(Kasym, m), ySigned, 0.4, { tol: 1e-6 })),
  'optim svcDual with shrinking': () => ended(O.svcDual(rows(Kr, m), ySigned, Cvec, { tol: 1e-6 })),
  'optim svcDual first-order, one penalty': () => ended(O.svcDual(rows(Kl, m), ySigned, 2, first)),
  'optim svrDual with shrinking': () => ended(O.svrDual(rows(Kr, m), tReg, 2, 0.1, { tol: 1e-5 })),
  'optim oneClassDual with shrinking': () => ended(O.oneClassDual(rows(Kr, m), 0.3, { tol: 1e-6 })),
  'optim svddDual with shrinking': () => ended(O.svddDual(rows(Kr, m), 0.2, { tol: 1e-6 })),
  'optim nuSvcDual': () => ended(O.nuSvcDual(rows(Kr, m), ySigned, 0.4, { tol: 1e-6 })),
  'optim nuSvrDual': () => ended(O.nuSvrDual(rows(Kr, m), tReg, 2, 0.5, { tol: 1e-5 })),
  'optim smo on a given Q (tensor-like input)': () => {
    const Q = rows(Kr, m).map((row, i) => row.map((v, j) => v * (ySigned[i] as number) * (ySigned[j] as number)))
    const r = O.smo({ Q, p: new Float64Array(m).fill(-1), y: ySigned, C: 1.5 }, { tol: 1e-6 })
    return ended(r)
  },
  'optim smoAlgorithm run, states': () => {
    const Q = rows(Kr, m).map((row, i) => row.map((v, j) => v * (ySigned[i] as number) * (ySigned[j] as number)))
    const alg = O.smoAlgorithm({ Q, p: new Float64Array(m).fill(-1), y: ySigned, C: 1.5 }, { tol: 1e-6 })
    const run = runAlgorithm(alg, { maxSteps: 5000 })
    return digest({ state: run.state, status: run.status })
  },
}

// The digests of the code before the speed work: the first 24 hex digits of the SHA-256 of each case.
const expected: Record<string, string> = {
  'svc rbf': '6c2dc0fe95b83d0f2636342b',
  'svc rbf first-order, balanced class weights': '096992ccd61f771b5de84210',
  'svc linear with sample weights': 'e2c846b1a25f7d72cded93ab',
  'svc poly, three classes': 'f7ba02f4de167e74e1dc722c',
  'svc sigmoid, ovo decision': '980465b82cc77148b8824733',
  'svc with probabilities, two classes': '1b737ba1c7ea2e1827c3dcee',
  'svc with probabilities, three classes': 'd9f911e630289e19ec040853',
  'svc nu': 'd58bd4a075c78bd678671c26',
  'svc nu with probabilities': '86083f23e9b734309b8ea9fa',
  'svc squared hinge by smo': '1b5a08c4fb7a91afecdd71a2',
  'svc squared hinge by lbfgs': '03ffea16c78745ff0bbe0fce',
  'svr epsilon rbf': 'e5b021c3daf8ae2a4d89e8e1',
  'svr first-order with sample weights': '948c7887274a4a5064ff15ca',
  'svr linear': '5967f59eb1baf35dd7fec25f',
  'svr nu': 'af62a5337293378b3c0d9461',
  'svr squared epsilon-insensitive by smo': '2176a45f59b6bedca59b047b',
  'svr squared epsilon-insensitive by lbfgs': 'd9343ab4e487a0b61abfb42e',
  'one-class rbf': 'b1e9bc2e5ba35d6ce8b92cf1',
  'one-class linear': 'fdd5f10a691e876fb4ce1961',
  'svdd slack': 'a9db6745ef27adc2cbdbf49d',
  'svdd squared slack by smo': '7b0b1de991582ab53a5a4424',
  'svdd squared slack by lbfgs': '5d6b2be2fd31b56974b2a07a',
  'dual svc rbf (reads)': 'f521b15e63149fc47d79222c',
  'dual svc linear first-order (reads)': 'e2e54558c2efb017db943546',
  'dual nu-svc (reads)': '81ce8a252769fd7d981b3064',
  'dual svr (reads)': '9f8a927017de5508030b9a1a',
  'dual nu-svr (reads)': '41d3495f3134527a99a5a4b1',
  'dual one-class (reads)': '93b472055802f57decfb6c03',
  'dual svdd (reads)': '9d381f1f23481bcd00fd5842',
  'dual svc, Gram matrix not symmetric (reads)': 'f95bfcf96e011e9a199514bb',
  'dual nu-svc, Gram matrix not symmetric (reads)': '0509eeacfb924b13eedac9ea',
  'dual svr, Gram matrix not symmetric (reads)': '90f3dfb3c40741e16b7748c0',
  'dual nu-svr, Gram matrix not symmetric (reads)': 'f202f115fa15728fc310af78',
  'dual svc on the rows of a larger Gram matrix (reads)': 'c0c36fa301a954777256d96b',
  'optim svcDual, Gram matrix not symmetric': 'ab86f26aff834bea0a6f344e',
  'optim svrDual, Gram matrix not symmetric': '0956297f2d3430983374fe74',
  'optim nuSvcDual, Gram matrix not symmetric': '5d35ba111f795cff15ecd7ab',
  'optim svcDual with shrinking': '8563c8ff106c262c8a5d9993',
  'optim svcDual first-order, one penalty': 'a8eac918674fde4564fd6d7f',
  'optim svrDual with shrinking': '5a7ff3d6dc3bfe23693264b7',
  'optim oneClassDual with shrinking': 'f8c414233862748c3d944f44',
  'optim svddDual with shrinking': '7f0d59e1a1e12fff55ea6a5e',
  'optim nuSvcDual': 'bec30424590a1223e8065d9f',
  'optim nuSvrDual': '7f62c20eb4b1035747692db1',
  'optim smo on a given Q (tensor-like input)': 'cd296325640926a426d497de',
  'optim smoAlgorithm run, states': '6a7cb5561854e0d97692b0a5',
}

describe.skipIf(!bitExact)('the SVM family is bit-identical to its code before the speed work', () => {
  for (const [name, run] of Object.entries(cases)) {
    it(name, () => {
      expect(run()).toBe(expected[name])
    }, 60_000)
  }
})
