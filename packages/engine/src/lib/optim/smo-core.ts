/**
 * The two SMO solvers of libsvm as traced algorithms over a dual's matrix: the one with a working pair chosen by maximal
 * violation (with shrinking), and its nu variant with a pair chosen within one class. `smo.ts` and `smo-nu.ts` are the
 * faces that take a problem as tensors; the steppable duals of `svm` call these with a matrix view built by
 * `smo-sources.ts`, so the Gram matrix is never copied into a signed one. Each step reads two columns of the matrix and,
 * for the second-order selection, one row; the numbers it computes are those of the dense formulation.
 */
import { OmaiError } from '../base/index.ts'
import type { TensorLike } from '../tensor/index.ts'
import { type Algorithm, channels, toleranceStop } from '../trace/index.ts'
import { finiteVectorFrom, matrixFrom, vectorFrom } from './_programming.ts'
import { denseMatrix, type SmoMatrix } from './_smo-matrix.ts'
import { TAU, updatePair } from './_smo-update.ts'
import type { SmoOptions, SmoProblem, SmoState } from './smo.ts'
import type { SmoNuProblem } from './smo-nu.ts'
import { smoRho } from './smo-rho.ts'

/** What `smoCore` solves: validated vectors and the matrix, whose entries are checked by the builder. */
export interface SmoSource {
  readonly Q: SmoMatrix
  readonly p: Float64Array
  readonly y: Float64Array
  readonly C: Float64Array
  /** A feasible start (default 0). */
  readonly alpha0?: TensorLike | undefined
}

/** What `nuSmoCore` solves. */
export interface SmoNuSource {
  readonly Q: SmoMatrix
  readonly p: Float64Array
  readonly y: Float64Array
  readonly C: number
  readonly alpha0: TensorLike
}

/** Require labels +1 or -1, one per variable. * @example
 * ```ts
 * import { checkLabels } from 'omai-engine/optim'
 * checkLabels(Float64Array.from([1, -1]), 2, 'demo') // => undefined
 * ```
 */
export function checkLabels(y: Float64Array, n: number, who: string): void {
  if (y.length !== n || y.some((v) => v !== 1 && v !== -1)) throw new OmaiError('value', `${who}: y must be +1 or -1`)
}

/** The source of a problem given as tensors: the vector and matrix checks of the public entry points, in their order. * @example
 * ```ts
 * import { smoCore, smoSourceOf } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const source = smoSourceOf({ Q: [[1, 0], [0, 1]], p: [-1, -1], y: [1, -1], C: 1 })
 * runAlgorithm(smoCore(source, {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function smoSourceOf(problem: SmoProblem): SmoSource {
  const p = finiteVectorFrom(problem.p, 'p')
  const n = p.length
  const Q = denseMatrix(matrixFrom(problem.Q, n, 'Q').data, n, true)
  const y = vectorFrom(problem.y)
  checkLabels(y, n, 'smo')
  const C = typeof problem.C === 'number' ? new Float64Array(n).fill(problem.C) : vectorFrom(problem.C)
  return { Q, p, y, C, alpha0: problem.alpha0 }
}

/** The source of a nu problem given as tensors. * @example
 * ```ts
 * import { nuSmoCore, nuSvcStart, smoNuSourceOf } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const source = smoNuSourceOf({ Q: [[1, 0], [0, 1]], p: [0, 0], y: [1, -1], C: 1, alpha0: nuSvcStart([1, -1], 0.5) })
 * runAlgorithm(nuSmoCore(source, {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function smoNuSourceOf(problem: SmoNuProblem): SmoNuSource {
  const p = finiteVectorFrom(problem.p, 'p')
  const n = p.length
  const Q = denseMatrix(matrixFrom(problem.Q, n, 'Q').data, n, true)
  const y = vectorFrom(problem.y)
  checkLabels(y, n, 'smoNu')
  return { Q, p, y, C: problem.C, alpha0: problem.alpha0 }
}

/** The number of entries above zero. */
function positiveCount(a: Float64Array): number {
  let count = 0
  for (let i = 0; i < a.length; i++) if ((a[i] ?? 0) > 0) count += 1
  return count
}

/** The objective 1/2 a^T (g + p) of a state: its gradient g = Q a + p. */
function objectiveOf(alpha: Float64Array, grad: Float64Array, p: Float64Array): number {
  let objective = 0
  for (let i = 0; i < p.length; i++) objective += 0.5 * (alpha[i] ?? 0) * ((grad[i] ?? 0) + (p[i] ?? 0))
  return objective
}

/** Sequential minimal optimisation of a source (see {@link smoAlgorithm}). * @example
 * ```ts
 * import { smoCore, svcSource } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * runAlgorithm(smoCore(svcSource(K, Float64Array.from([1, -1]), 1), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function smoCore(source: SmoSource, options: SmoOptions): Algorithm<SmoState> {
  const { Q, p, y, C } = source
  const n = p.length
  const eps = options.tol ?? 1e-3
  const secondOrder = options.selection !== 'first-order'
  const shrinking = options.shrinking ?? true
  // Equal violations go to the last index scanned (libsvm: `>=`) or to the first (Platt: `>`).
  const lowestFirst = options.tieBreak === 'lowest-index'
  const recordBias = options.recordBias ?? false
  const QD = Q.diag
  // Where a row or column of a view is made; a step reads one row and two columns at most, one after the other.
  const scratch = [new Float64Array(n), new Float64Array(n)] as const
  const upper = (a: Float64Array, i: number): boolean => (a[i] ?? 0) >= (C[i] ?? 0)
  const lower = (a: Float64Array, i: number): boolean => (a[i] ?? 0) <= 0
  const fullGradient = (a: Float64Array): Float64Array => {
    const g = p.slice()
    for (let j = 0; j < n; j++) {
      const aj = a[j] ?? 0
      if (aj === 0) continue
      const column = Q.columnOf(j, scratch[0], null)
      for (let i = 0; i < n; i++) g[i] = (g[i] ?? 0) + (column[i] ?? 0) * aj
    }
    return g
  }
  // libsvm's rho over the variables in `active`, and Platt's b from the pair just updated, as the bias of a state.
  const biasOf = (
    a: Float64Array,
    g: Float64Array,
    active: readonly number[],
    pair?: readonly [number, number],
  ): { rho: number; plattBias?: number } => {
    const over = (v: Float64Array): Float64Array => Float64Array.from(active, (t) => v[t] ?? 0)
    const rho = smoRho(over(a), over(g), over(y), over(C))
    if (pair === undefined) return { rho }
    const [i, j] = pair
    const free = (t: number): boolean => (a[t] ?? 0) > 0 && (a[t] ?? 0) < (C[t] ?? 0)
    const b1 = 0 - (y[i] ?? 1) * (g[i] ?? 0)
    const b2 = 0 - (y[j] ?? 1) * (g[j] ?? 0)
    return { rho, plattBias: free(i) ? b1 : free(j) ? b2 : (b1 + b2) / 2 }
  }
  const select = (
    a: Float64Array,
    g: Float64Array,
    active: readonly number[],
  ): { i: number; j: number; violation: number; row: Float64Array | undefined } => {
    let gmax = -Infinity
    let gmax2 = -Infinity
    let iBest = -1
    let jBest = -1
    let best = Infinity
    for (const t of active) {
      if ((y[t] ?? 1) === 1) {
        const value = -(g[t] ?? 0)
        if (!upper(a, t) && (lowestFirst ? value > gmax : value >= gmax)) {
          gmax = value
          iBest = t
        }
      } else if (!lower(a, t) && (lowestFirst ? (g[t] ?? 0) > gmax : (g[t] ?? 0) >= gmax)) {
        gmax = g[t] ?? 0
        iBest = t
      }
    }
    const i = iBest
    const row = secondOrder && i >= 0 ? Q.rowOf(i, scratch[0], active) : undefined
    for (const t of active) {
      const yt = y[t] ?? 1
      if (yt === 1 ? lower(a, t) : upper(a, t)) continue
      const gt = yt === 1 ? (g[t] ?? 0) : -(g[t] ?? 0)
      if (gt >= gmax2) gmax2 = gt
      const diff = gmax + gt
      if (diff <= 0 || i < 0) continue
      let score: number
      if (secondOrder) {
        const quad = (QD[i] ?? 0) + (QD[t] ?? 0) - 2 * (y[i] ?? 1) * yt * (row?.[t] ?? 0)
        score = -(diff * diff) / (quad > 0 ? quad : TAU)
      } else score = -gt
      if (lowestFirst ? score < best : score <= best) {
        best = score
        jBest = t
      }
    }
    return { i, j: jBest, violation: gmax + gmax2, row }
  }
  const shrink = (s: SmoState): SmoState => {
    let g1 = -Infinity
    let g2 = -Infinity
    for (const t of s.active) {
      const gt = s.grad[t] ?? 0
      if ((y[t] ?? 1) === 1) {
        if (!upper(s.alpha, t)) g1 = Math.max(g1, -gt)
        if (!lower(s.alpha, t)) g2 = Math.max(g2, gt)
      } else {
        if (!upper(s.alpha, t)) g1 = Math.max(g1, gt)
        if (!lower(s.alpha, t)) g2 = Math.max(g2, -gt)
      }
    }
    let grad = s.grad
    let active = s.active
    let unshrunk = s.unshrunk
    if (!unshrunk && g1 + g2 <= eps * 10) {
      unshrunk = true
      grad = fullGradient(s.alpha)
      active = Array.from({ length: n }, (_, i) => i)
    }
    const shrunk = (t: number): boolean => {
      const gt = grad[t] ?? 0
      const yt = y[t] ?? 1
      if (upper(s.alpha, t)) return yt === 1 ? -gt > g1 : -gt > g2
      if (lower(s.alpha, t)) return yt === 1 ? gt > g2 : gt > g1
      return false
    }
    return { ...s, grad, active: active.filter((t) => !shrunk(t)), unshrunk }
  }
  return {
    name: 'smo',
    config: {
      tol: eps,
      selection: secondOrder ? 'second-order' : 'first-order',
      shrinking,
      tieBreak: lowestFirst ? 'lowest-index' : 'highest-index',
      recordBias,
    },
    schema: channels({
      metrics: {
        objective: { description: 'dual objective 1/2 a^T Q a + p^T a', direction: 'lower', quantity: 'objective' },
        violation: { description: 'maximal KKT violation m(a) - M(a)', direction: 'lower', quantity: 'stationarity' },
        activeSize: { description: 'variables not shrunk' },
        support: { description: 'variables with alpha > 0' },
        ...(recordBias
          ? {
              rho: { description: "libsvm's rho: the decision function is the kernel expansion minus rho" },
              plattBias: { description: "Platt's threshold b after the step: the kernel expansion plus b" },
            }
          : {}),
      },
      tensors: { alpha: { role: 'param', description: 'the dual variables', shape: ['n'] } },
      messages: { workingSet: { description: 'the working pair (i, j) of a step' } },
    }),
    init: () => {
      const alpha = source.alpha0 === undefined ? new Float64Array(n) : vectorFrom(source.alpha0)
      const grad = fullGradient(alpha)
      const active = Array.from({ length: n }, (_, i) => i)
      const bias = recordBias ? biasOf(alpha, grad, active) : undefined
      return {
        alpha,
        grad,
        active,
        violation: Infinity,
        iterations: 0,
        counter: Math.min(n, 1000) + 1,
        unshrunk: false,
        finished: false,
        // Platt's b starts at the threshold the start already implies (0 from alpha = 0).
        ...(bias === undefined ? {} : { rho: bias.rho, plattBias: 0 - bias.rho }),
      }
    },
    step: (state) => {
      let s = state
      let counter = s.counter - 1
      if (counter === 0) {
        counter = Math.min(n, 1000)
        if (shrinking) s = shrink(s)
      }
      let pick = select(s.alpha, s.grad, s.active)
      if (pick.violation < eps || pick.j < 0) {
        // Optimal on the active set: reconstruct the gradient and check every variable.
        const grad = fullGradient(s.alpha)
        const all = Array.from({ length: n }, (_, i) => i)
        s = { ...s, grad, active: all }
        pick = select(s.alpha, grad, all)
        if (pick.violation < eps || pick.j < 0) {
          const { pair: _last, ...rest } = s
          return {
            ...rest,
            violation: pick.violation,
            counter,
            finished: true,
            ...(recordBias ? { rho: biasOf(s.alpha, grad, all).rho } : {}),
          }
        }
        counter = 1
      }
      const { i, j } = pick
      const a = s.alpha.slice()
      const oldI = a[i] ?? 0
      const oldJ = a[j] ?? 0
      updatePair(
        a,
        i,
        j,
        { yi: y[i] ?? 1, yj: y[j] ?? 1 },
        { gi: s.grad[i] ?? 0, gj: s.grad[j] ?? 0 },
        { qij: Q.at(i, j), qdi: QD[i] ?? 0, qdj: QD[j] ?? 0 },
        { ci: C[i] ?? 0, cj: C[j] ?? 0 },
      )
      const di = (a[i] ?? 0) - oldI
      const dj = (a[j] ?? 0) - oldJ
      const grad = s.grad.slice()
      // The row of i that the selection read is its column when Q is symmetric.
      const columnI = Q.symmetric && pick.row !== undefined ? pick.row : Q.columnOf(i, scratch[0], s.active)
      const columnJ = Q.columnOf(j, scratch[1], s.active)
      for (const t of s.active) grad[t] = (grad[t] ?? 0) + (columnI[t] ?? 0) * di + (columnJ[t] ?? 0) * dj
      return {
        ...s,
        alpha: a,
        grad,
        violation: pick.violation,
        iterations: s.iterations + 1,
        counter,
        pair: [i, j],
        ...(recordBias ? biasOf(a, grad, s.active, [i, j]) : {}),
      }
    },
    done: (s) => (s.finished ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('largest violation of the optimality conditions below tolerance', s.violation, eps)
        : undefined,
    observe: (s) => ({
      metrics: {
        objective: objectiveOf(s.alpha, s.grad, p),
        ...(Number.isFinite(s.violation) ? { violation: s.violation } : {}),
        activeSize: s.active.length,
        support: positiveCount(s.alpha),
        ...(s.rho === undefined ? {} : { rho: s.rho }),
        ...(s.plattBias === undefined ? {} : { plattBias: s.plattBias }),
      },
      tensors: { alpha: { role: 'param', value: s.alpha } },
      ...(s.pair === undefined ? {} : { messages: [{ kind: 'workingSet', payload: [s.pair[0], s.pair[1]] }] }),
    }),
  }
}

/** Libsvm's Solver_NU over a source (see {@link nuSmoAlgorithm}). * @example
 * ```ts
 * import { nuSmoCore, nuSvcSource, nuSvcStart } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const K = Float64Array.from([1, 0, 0, 1])
 * const y = Float64Array.from([1, -1])
 * runAlgorithm(nuSmoCore(nuSvcSource(K, y, nuSvcStart(y, 0.5)), {}), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function nuSmoCore(source: SmoNuSource, options: Pick<SmoOptions, 'tol'>): Algorithm<SmoState> {
  const { Q, p, y, C } = source
  const n = p.length
  const eps = options.tol ?? 1e-3
  const QD = Q.diag
  const all = Array.from({ length: n }, (_, i) => i)
  const scratch = [new Float64Array(n), new Float64Array(n), new Float64Array(n)] as const
  const upper = (a: Float64Array, i: number): boolean => (a[i] ?? 0) >= C
  const lower = (a: Float64Array, i: number): boolean => (a[i] ?? 0) <= 0
  const gradientOf = (a: Float64Array): Float64Array => {
    const g = p.slice()
    for (let j = 0; j < n; j++) {
      const aj = a[j] ?? 0
      if (aj === 0) continue
      const column = Q.columnOf(j, scratch[0], null)
      for (let i = 0; i < n; i++) g[i] = (g[i] ?? 0) + (column[i] ?? 0) * aj
    }
    return g
  }
  // The pair of a step, with the rows of the two class maxima that the second-order scores read.
  const select = (
    a: Float64Array,
    g: Float64Array,
  ): { i: number; j: number; violation: number; rowP: Float64Array; rowN: Float64Array } => {
    let gmaxp = -Infinity
    let gmaxn = -Infinity
    let ip = -1
    let inn = -1
    for (let t = 0; t < n; t++) {
      if ((y[t] ?? 1) > 0) {
        if (!upper(a, t) && -(g[t] ?? 0) >= gmaxp) {
          gmaxp = -(g[t] ?? 0)
          ip = t
        }
      } else if (!lower(a, t) && (g[t] ?? 0) >= gmaxn) {
        gmaxn = g[t] ?? 0
        inn = t
      }
    }
    let gmaxp2 = -Infinity
    let gmaxn2 = -Infinity
    let jmin = -1
    let best = Infinity
    const rowP = ip >= 0 ? Q.rowOf(ip, scratch[0], null) : scratch[0]
    const rowN = inn >= 0 ? Q.rowOf(inn, scratch[1], null) : scratch[1]
    for (let t = 0; t < n; t++) {
      const positive = (y[t] ?? 1) > 0
      if (positive ? lower(a, t) : upper(a, t)) continue
      const gt = g[t] ?? 0
      const i = positive ? ip : inn
      if (positive) gmaxp2 = Math.max(gmaxp2, gt)
      else gmaxn2 = Math.max(gmaxn2, -gt)
      const diff = positive ? gmaxp + gt : gmaxn - gt
      if (diff <= 0 || i < 0) continue
      const quad = (QD[i] ?? 0) + (QD[t] ?? 0) - 2 * ((positive ? rowP : rowN)[t] ?? 0)
      const score = -(diff * diff) / (quad > 0 ? quad : TAU)
      if (score <= best) {
        best = score
        jmin = t
      }
    }
    const violation = Math.max(gmaxp + gmaxp2, gmaxn + gmaxn2)
    const j = jmin
    const i = j < 0 ? -1 : (y[j] ?? 1) > 0 ? ip : inn
    return { i, j, violation, rowP, rowN }
  }
  return {
    name: 'smo-nu',
    config: { tol: eps },
    schema: channels({
      metrics: {
        objective: { description: 'dual objective 1/2 a^T Q a + p^T a', direction: 'lower', quantity: 'objective' },
        violation: {
          description: 'the larger violation of the two classes',
          direction: 'lower',
          quantity: 'stationarity',
        },
        activeSize: { description: 'variables considered (all)' },
        support: { description: 'variables with alpha > 0' },
      },
      tensors: { alpha: { role: 'param', description: 'the dual variables', shape: ['n'] } },
      messages: { workingSet: { description: 'the working pair (i, j) of a step, from one class' } },
    }),
    init: () => {
      const alpha = vectorFrom(source.alpha0)
      if (alpha.length !== n) throw new OmaiError('shape', 'smoNu: alpha0 must have one entry per variable')
      return {
        alpha,
        grad: gradientOf(alpha),
        active: all,
        violation: Infinity,
        iterations: 0,
        counter: 0,
        unshrunk: true,
        finished: false,
      }
    },
    step: (s) => {
      const pick = select(s.alpha, s.grad)
      if (pick.violation < eps || pick.j < 0) {
        const { pair: _last, ...rest } = s
        return { ...rest, violation: pick.violation, finished: true }
      }
      const { i, j } = pick
      const a = s.alpha.slice()
      const oldI = a[i] ?? 0
      const oldJ = a[j] ?? 0
      updatePair(
        a,
        i,
        j,
        { yi: y[i] ?? 1, yj: y[j] ?? 1 },
        { gi: s.grad[i] ?? 0, gj: s.grad[j] ?? 0 },
        { qij: Q.at(i, j), qdi: QD[i] ?? 0, qdj: QD[j] ?? 0 },
        { ci: C, cj: C },
      )
      const di = (a[i] ?? 0) - oldI
      const dj = (a[j] ?? 0) - oldJ
      const grad = s.grad.slice()
      // The row of i that the selection read is its column when Q is symmetric.
      const columnI = Q.symmetric ? ((y[i] ?? 1) > 0 ? pick.rowP : pick.rowN) : Q.columnOf(i, scratch[0], null)
      const columnJ = Q.columnOf(j, scratch[2], null)
      for (let t = 0; t < n; t++) grad[t] = (grad[t] ?? 0) + (columnI[t] ?? 0) * di + (columnJ[t] ?? 0) * dj
      return { ...s, alpha: a, grad, violation: pick.violation, iterations: s.iterations + 1, pair: [i, j] }
    },
    done: (s) => (s.finished ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('largest violation of the optimality conditions below tolerance', s.violation, eps)
        : undefined,
    observe: (s) => ({
      metrics: {
        objective: objectiveOf(s.alpha, s.grad, p),
        ...(Number.isFinite(s.violation) ? { violation: s.violation } : {}),
        activeSize: n,
        support: positiveCount(s.alpha),
      },
      tensors: { alpha: { role: 'param', value: s.alpha } },
      ...(s.pair === undefined ? {} : { messages: [{ kind: 'workingSet', payload: [s.pair[0], s.pair[1]] }] }),
    }),
  }
}
