/**
 * Matrix equations, scipy.linalg style: Sylvester and Lyapunov equations (continuous and discrete) by the Bartels-Stewart
 * method, the matrix sign function, and the continuous and discrete algebraic Riccati equations that LQR control and
 * Kalman filtering rest on.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  broadcastShapes,
  broadcastTo,
  concat,
  div,
  flip,
  item,
  matmul,
  max,
  mul,
  neg,
  primalOf,
  promoteFloat,
  sliceAxis,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  numberFromJson,
  numberToJson,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../../trace/index.ts'
import type { TraceOptions } from '../_trace.ts'
import { identity, mT, namingSingular, squareSize, sym } from './_matrix.ts'
import { schurFormsOf, steinFactored, sylvesterFactored } from './_sylvester.ts'
import { slogdet } from './basics.ts'
import { inv, solve } from './lu.ts'
import { lstsq } from './qr.ts'
import { svdvals } from './svd.ts'

const norm1 = (a: Value): number => item(primalOf(max(sum(abs(a), 0))))

/**
 * Bring the leading (batch) axes of matrices to one shape, for the equations whose primitives take matrices with a common
 * batch.
 */
function commonBatch(...matrices: Value[]): Value[] {
  const batch = matrices.map((m) => m.shape.slice(0, -2)).reduce((a, b) => broadcastShapes(a, b))
  return matrices.map((m) => {
    const target = [...batch, ...m.shape.slice(-2)]
    return m.shape.length === target.length && m.shape.every((s, i) => s === target[i]) ? m : broadcastTo(m, target)
  })
}

/**
 * Solve the Sylvester equation A X + X B = Q (scipy.linalg.solve_sylvester) by the Bartels-Stewart method: the real Schur
 * forms of A and B, a substitution over their diagonal blocks and the transformation back, O(m^3 + n^3). Differentiable in
 * A, B and Q: the derivative rules solve the same equation with the transposed operator on the same Schur forms. A and B
 * must have no eigenvalue of A in common with an eigenvalue of -B.
 *
 * @param a - `[m, m]`, or a batch of them.
 * @param b - `[n, n]`.
 * @param q - `[m, n]`.
 * @returns X `[m, n]`.
 * @throws OmaiError with code `value` when A and -B have an eigenvalue in common, to working precision (the equation has no
 *   unique solution), or an input has a non-finite entry.
 * @concept matrix-equations
 * @example
 * ```ts
 * import { solveSylvester } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveSylvester([[1]], [[2]], [[6]])) // => [[2]]
 * ```
 */
export function solveSylvester(a: TensorLike, b: TensorLike, q: TensorLike): Value {
  const [av, bv, qv] = promoteFloat(a, b, q) as [Value, Value, Value]
  squareSize(av.shape, 'solveSylvester')
  squareSize(bv.shape, 'solveSylvester')
  const [ac, bc, qc] = commonBatch(av, bv, qv)
  const [ta, za] = schurFormsOf(ac as Value, 'solveSylvester')
  const [tb, zb] = schurFormsOf(bc as Value, 'solveSylvester')
  return sylvesterFactored(ac as Value, bc as Value, qc as Value, { ta, za, tb, zb }, false, 'solveSylvester')
}

/**
 * Solve the continuous Lyapunov equation A X + X A^T = Q (scipy.linalg.solve_continuous_lyapunov): the Sylvester equation
 * with B = A^T, from one Schur form (that of A^T is the reversal of A's transposed form). Differentiable.
 *
 * @param a - `[n, n]`, or a batch of them.
 * @param q - `[n, n]`.
 * @returns X.
 * @throws OmaiError with code `value` when two eigenvalues of A sum to zero (the equation has no unique solution), or an
 *   input has a non-finite entry.
 * @example
 * ```ts
 * import { solveContinuousLyapunov } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveContinuousLyapunov([[-1]], [[-2]])) // => [[1]]
 * ```
 */
export function solveContinuousLyapunov(a: TensorLike, q: TensorLike): Value {
  const [av, qv] = promoteFloat(a, q) as [Value, Value]
  squareSize(av.shape, 'solveContinuousLyapunov')
  const [ac, qc] = commonBatch(av, qv)
  const [ta, za] = schurFormsOf(ac as Value, 'solveContinuousLyapunov')
  // A^T = (Z P)(P T^T P)(Z P)^T for the reversal P of the order, and P T^T P is quasi-upper-triangular.
  const tb = flip(swapaxes(ta, -1, -2), [-2, -1])
  const zb = flip(za, -1)
  return sylvesterFactored(
    ac as Value,
    mT(ac as Value),
    qc as Value,
    { ta, za, tb, zb },
    false,
    'solveContinuousLyapunov',
  )
}

/**
 * Solve the discrete Lyapunov equation A X A^T - X + Q = 0 (scipy.linalg.solve_discrete_lyapunov) by the Bartels-Stewart
 * method for the Stein equation X - A X A^T = Q: the real Schur form of A and a substitution over its diagonal blocks,
 * O(n^3). Differentiable in A and Q.
 *
 * @param a - `[n, n]`, or a batch of them.
 * @param q - `[n, n]`.
 * @returns X.
 * @throws OmaiError with code `value` when a product of two eigenvalues of A is 1 (the equation has no unique solution), or an
 *   input has a non-finite entry.
 * @example
 * ```ts
 * import { solveDiscreteLyapunov } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solveDiscreteLyapunov([[0.5]], [[0.75]])) // => [[1]]
 * ```
 */
export function solveDiscreteLyapunov(a: TensorLike, q: TensorLike): Value {
  const [av, qv] = promoteFloat(a, q) as [Value, Value]
  squareSize(av.shape, 'solveDiscreteLyapunov')
  const [ac, qc] = commonBatch(av, qv)
  const [t, z] = schurFormsOf(ac as Value, 'solveDiscreteLyapunov')
  return steinFactored(ac as Value, qc as Value, t, z, false, 'solveDiscreteLyapunov')
}

/**
 * The matrix sign function (scipy.linalg.signm) by Newton's iteration Z <- (c Z + (c Z)^{-1}) / 2 with determinant
 * scaling c = |det Z|^{-1/n}, for matrices with no eigenvalues on the imaginary axis: sign(A) has the eigenvalues of A
 * mapped to +1 (right half-plane) or -1 (left), and (I - sign(A)) / 2 projects onto A's stable invariant subspace.
 * Built from inverses, so differentiable.
 *
 * @param a - Square matrix `[n, n]`.
 * @returns sign(A).
 * @throws OmaiError with code `convergence` when the iteration does not settle (eigenvalues on or near the axis).
 * @concept matrix-functions
 * @example
 * ```ts
 * import { signm } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(signm([[-2, 0], [0, 3]])) // => [[-1, 0], [0, 1]]
 * ```
 */
export function signm(a: TensorLike): Value {
  const [z0] = promoteFloat(a) as [Value]
  const n = squareSize(z0.shape, 'signm')
  let z = z0
  return namingSingular('signm', 'A is singular (it has an eigenvalue on the imaginary axis)', () => {
    for (let i = 0; i < 100; i++) {
      // Determinant scaling c = |det Z|^{-1/n} speeds the early iterations.
      const c = Math.exp(-item(primalOf(slogdet(z).logabsdet)) / n)
      const next = mul(add(mul(z, c), div(inv(z), c)), 0.5)
      const change = norm1(sub(next, z)) / Math.max(norm1(next), 1e-300)
      z = next
      if (change <= 1e-14) return z
    }
    throw new OmaiError('convergence', 'signm: the Newton iteration did not converge')
  })
}

/**
 * Solve the continuous algebraic Riccati equation A^T X + X A - X B R^{-1} B^T X + Q = 0 for the stabilising X
 * (scipy.linalg.solve_continuous_are), by the matrix sign function of the Hamiltonian [[A, -G], [-Q, -A^T]] (Newton's
 * iteration with determinant scaling) and a least-squares solve; differentiable.
 *
 * @param a - `[n, n]`.
 * @param b - `[n, m]`.
 * @param q - `[n, n]` (symmetric).
 * @param r - `[m, m]` (symmetric positive definite).
 * @returns X (symmetric).
 * @throws OmaiError with code `convergence` when the sign iteration does not settle or there is no stabilising solution.
 * @concept matrix-equations
 * @example
 * ```ts
 * import { solveCare } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(solveCare([[0]], [[1]], [[1]], [[1]])) - 1) < 1e-12 // => true
 * ```
 */
export function solveCare(a: TensorLike, b: TensorLike, q: TensorLike, r: TensorLike): Value {
  const [av, bv, qv, rv] = promoteFloat(a, b, q, r) as [Value, Value, Value, Value]
  const n = squareSize(av.shape, 'solveCare')
  const g = matmul(bv, solve(rv, mT(bv)))
  let z: Value
  try {
    z = signm(concat([concat([av, neg(g)], 1), concat([neg(qv), neg(mT(av))], 1)], 0))
  } catch (e) {
    if (e instanceof OmaiError && e.code === 'convergence') {
      throw new OmaiError('convergence', 'solveCare: the sign iteration did not converge')
    }
    throw e
  }
  const block = (r0: number, c0: number): Value => sliceAxis(sliceAxis(z, 0, r0, r0 + n), 1, c0, c0 + n)
  const eye = identity(n, av)
  // [W12; W22 + I] X = -[W11 + I; W21].
  const lhs = concat([block(0, n), add(block(n, n), eye)], 0)
  const rhs = neg(concat([add(block(0, 0), eye), block(n, 0)], 0))
  // Without a stabilising solution the stable invariant subspace has fewer than n dimensions: lhs then lacks full column
  // rank (its singular values are those of the sign matrix's stable projector), and any least-squares answer is spurious.
  const sv = toFlat(primalOf(svdvals(lhs)))
  if (!((sv[n - 1] ?? 0) > (sv[0] ?? 0) * 2 * n * Number.EPSILON))
    throw new OmaiError(
      'convergence',
      'solveCare: no stabilising solution (the stable invariant subspace is deficient)',
    )
  const x = lstsq(lhs, rhs)
  if (!(norm1(sub(matmul(lhs, x), rhs)) <= 1e-6 * Math.max(1, norm1(rhs))))
    throw new OmaiError(
      'convergence',
      'solveCare: no stabilising solution (the stable invariant subspace is deficient)',
    )
  return sym(x)
}

/** The paths the Riccati and spline algorithms log, as a type. */
export type EquationPath = 'dare/residual' | 'dare/iterate' | 'dare/solution'

/** What the doubling iteration for the discrete Riccati equation logs: the relative change, the iteration and the iterate. */
export const dareContract: Contract<unknown, EquationPath> = defineContract({
  'dare/residual': scalar({
    description: 'the relative change of H in this doubling step',
    quantity: 'change',
    direction: 'lower',
  }),
  'dare/iterate': scalar({ description: 'doubling steps taken' }),
  'dare/solution': tensor({
    role: 'state',
    shape: ['entries'],
    description: 'the current H, flat (it converges to X)',
  }),
})

/**
 * The state of {@link solveDareAlgorithm}: the doubling iterates A_k, G_k, H_k (H_k converges to the solution) and the
 * relative change of the last step. Under `grad` the matrices carry the trace; they serialise when concrete.
 */
export interface DareState {
  readonly ak: Value
  readonly gk: Value
  readonly hk: Value
  /** The relative change of H in the last step (Infinity before the first). */
  readonly change: number
  readonly iterations: number
}

/** Options of {@link solveDareAlgorithm}. */
export interface DareOptions {
  /** Stop when H changes by less than this relative amount (default 1e-14). */
  readonly tol?: number
  /** Most doubling steps (default 100). */
  readonly maxIterations?: number
}

/** What {@link solveDareAlgorithm} writes. */
export interface SolveDareChannels {
  readonly 'dare/residual': RealSteps
  readonly 'dare/iterate': RealSteps
  readonly 'dare/solution': TensorSteps<'float64'>
}

/**
 * The channels of {@link solveDareAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { solveDareChannels } from 'omai-engine/numerics/linalg'
 * Object.keys(solveDareChannels) // => ['dare/residual', 'dare/iterate', 'dare/solution']
 * ```
 */
export const solveDareChannels: ChannelTable<SolveDareChannels> = {
  'dare/residual': stepChannels.real(dareContract['dare/residual'].description, 'lower'),
  'dare/iterate': stepChannels.real(dareContract['dare/iterate'].description),
  'dare/solution': stepChannels.float64(dareContract['dare/solution'].description, 'entries'),
}

/**
 * The structure-preserving doubling algorithm for the discrete algebraic Riccati equation as a stepped algorithm: each
 * step squares the pair (A_k, G_k, H_k) -> (A_k W^-1 A_k, G_k + A_k W^-1 G_k A_k^T, H_k + A_k^T H_k W^-1 A_k) with
 * W = I + G_k H_k, so the horizon doubles and H_k reaches the stabilising solution quadratically. It logs the relative
 * change, the iteration and the iterate, and is done (`converged`) when the change is below `tol`, `failed` after
 * `maxIterations`. Differentiable like `solveDare`; the state serialises when its matrices are concrete.
 *
 * @param a - `[n, n]`.
 * @param b - `[n, m]`.
 * @param q - `[n, n]`.
 * @param r - `[m, m]`.
 * @param options - Tolerance and iteration cap.
 * @returns The algorithm.
 * @index algorithm Discrete algebraic Riccati equation by doubling.
 * @example
 * ```ts
 * import { solveDareAlgorithm } from 'omai-engine/numerics/linalg'
 * import { runAlgorithm } from 'omai-engine/trace'
 * runAlgorithm(solveDareAlgorithm([[1]], [[1]], [[1]], [[1]]), { maxSteps: 100 }).status // => 'converged'
 * ```
 */
export function solveDareAlgorithm(
  a: TensorLike,
  b: TensorLike,
  q: TensorLike,
  r: TensorLike,
  options: DareOptions = {},
): Algorithm<DareState, EquationPath> {
  const [av, bv, qv, rv] = promoteFloat(a, b, q, r) as [Value, Value, Value, Value]
  const n = squareSize(av.shape, 'solveDare')
  const tol = options.tol ?? 1e-14
  const maxIterations = options.maxIterations ?? 100
  return {
    name: 'numerics/dare',
    config: { n, tol, maxIterations },
    schema: withContract(channels({}), dareContract),
    init: () => ({
      ak: av,
      gk: matmul(bv, solve(rv, mT(bv))),
      hk: qv,
      change: Number.POSITIVE_INFINITY,
      iterations: 0,
    }),
    step: (s, ctx) => {
      const eye = identity(n, av)
      const { ak, gk, hk } = s
      const w = add(eye, matmul(gk, hk))
      const wa = solve(w, ak)
      const nextA = matmul(ak, wa)
      const nextG = add(gk, matmul(ak, solve(w, matmul(gk, mT(ak)))))
      const nextH = add(hk, matmul(mT(ak), matmul(hk, wa)))
      const change = norm1(sub(nextH, hk)) / Math.max(norm1(nextH), 1e-300)
      ctx.log('dare/residual', change)
      ctx.log('dare/iterate', s.iterations + 1)
      if (ctx.wants('dare/solution')) ctx.log('dare/solution', toFlat(primalOf(nextH)))
      return { ak: nextA, gk: nextG, hk: nextH, change, iterations: s.iterations + 1 }
    },
    done: (s) => {
      if (Number.isNaN(s.change)) return 'diverged'
      return s.change <= tol ? 'converged' : s.iterations >= maxIterations ? 'failed' : undefined
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'the doubling iterates are not finite'
      return status === 'failed'
        ? `H was still changing by ${s.change.toPrecision(3)} after ${maxIterations} doubling steps`
        : undefined
    },
    serialise: (s) => ({
      ak: stateToJson(s.ak),
      gk: stateToJson(s.gk),
      hk: stateToJson(s.hk),
      change: numberToJson(s.change),
      iterations: s.iterations,
    }),
    deserialise: (j) => {
      const o = j as unknown as Record<string, Json>
      return {
        ak: stateFromJson(o['ak'] as Json) as Value,
        gk: stateFromJson(o['gk'] as Json) as Value,
        hk: stateFromJson(o['hk'] as Json) as Value,
        change: numberFromJson(o['change']),
        iterations: o['iterations'] as number,
      }
    },
  }
}

/**
 * Solve the discrete algebraic Riccati equation X = A^T X A - A^T X B (R + B^T X B)^{-1} B^T X A + Q for the
 * stabilising X (scipy.linalg.solve_discrete_are), by the structure-preserving doubling algorithm
 * ({@link solveDareAlgorithm} run to the end); differentiable.
 *
 * @param a - `[n, n]`.
 * @param b - `[n, m]`.
 * @param q - `[n, n]`.
 * @param r - `[m, m]`.
 * @param trace - Where to record the run: a tracer and its policy, or a parent run.
 * @returns X (symmetric).
 * @throws OmaiError with code `convergence` when the doubling does not converge (the return is a bare matrix; use
 *   {@link solveDareAlgorithm} for a run that ends with a status).
 * @example
 * ```ts
 * import { solveDare } from 'omai-engine/numerics/linalg'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(solveDare([[1]], [[1]], [[1]], [[1]])) - (1 + Math.sqrt(5)) / 2) < 1e-12 // => true
 * ```
 */
export function solveDare(a: TensorLike, b: TensorLike, q: TensorLike, r: TensorLike, trace: TraceOptions = {}): Value {
  const run = runAlgorithm(solveDareAlgorithm(a, b, q, r), { ...trace, maxSteps: 100 })
  if (run.status !== 'converged')
    throw new OmaiError('convergence', 'solveDare: the doubling iteration did not converge')
  return sym(run.state.hk)
}
