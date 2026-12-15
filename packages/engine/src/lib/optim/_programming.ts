// Shared helpers of the mathematical-programming files (linear, quadratic, conic, integer, SMO): converting inputs to
// row-major number arrays and dense solves on them through the public linear-algebra routines. Not exported from the
// barrel.
import { OmaiError } from '../base/index.ts'
import { dgemv, dpotrf, dpotrs, luFactor, luSolve } from '../numerics/linalg/index.ts'
import { asTensor, fromStorage, primalOf, type Tensor, type TensorLike } from '../tensor/index.ts'
import { flatOf } from './_vector.ts'

/**
 * The words of a programming solver's final status, for the end event's reason: what ended the run when it did not end
 * at an optimum (`undefined` for `optimal`, whose end needs none).
 */
export function programmingReason(
  status: 'optimal' | 'infeasible' | 'unbounded' | 'iteration limit' | 'numerical difficulties' | 'node limit',
): string | undefined {
  switch (status) {
    case 'optimal':
      return undefined
    case 'infeasible':
      return 'the problem is infeasible'
    case 'unbounded':
      return 'the problem is unbounded'
    case 'iteration limit':
      return 'iteration limit reached'
    case 'node limit':
      return 'node limit reached'
    case 'numerical difficulties':
      return 'numerical difficulties'
  }
}

/** A dense row-major matrix. */
export interface Dense {
  readonly data: Float64Array
  readonly rows: number
  readonly cols: number
}

/** A vector from anything tensor-like (empty when undefined). */
export function vectorFrom(x: TensorLike | undefined): Float64Array {
  if (x === undefined) return new Float64Array(0)
  return flatOf(asTensor(x))
}

/**
 * A vector of program data (costs, right-hand sides, targets): empty when undefined, and a NaN or infinite entry throws
 * `value` naming the argument, because every solver would read it as a violation that never fires and answer `optimal`.
 */
export function finiteVectorFrom(x: TensorLike | undefined, name: string): Float64Array {
  const v = vectorFrom(x)
  const bad = v.findIndex((entry) => !Number.isFinite(entry))
  if (bad >= 0) throw new OmaiError('value', `${name} must be finite, got ${v[bad]} at ${bad}`)
  return v
}

/** A vector of bounds: infinite entries mean no bound, a NaN entry throws `value` naming the argument. */
export function boundVectorFrom(x: TensorLike | undefined, name: string): Float64Array {
  const v = vectorFrom(x)
  const bad = v.findIndex((entry) => Number.isNaN(entry))
  if (bad >= 0) throw new OmaiError('value', `${name} must not contain NaN (found one at ${bad})`)
  return v
}

/**
 * A matrix with `cols` columns from anything tensor-like (0 rows when undefined); a 1-D input is one row. A NaN or
 * infinite entry throws `value` naming the argument.
 */
export function matrixFrom(x: TensorLike | undefined, cols: number, name: string): Dense {
  if (x === undefined) return { data: new Float64Array(0), rows: 0, cols }
  const t = primalOf(asTensor(x))
  // One copy of the storage (not a list of numbers first), scanned once for a non-finite entry.
  const data = t.data instanceof Float64Array ? t.data.slice() : Float64Array.from(t.data)
  let bad = -1
  for (let k = 0; bad < 0 && k < data.length; k++) if (!Number.isFinite(data[k])) bad = k
  if (bad >= 0) throw new OmaiError('value', `${name} must be finite, got ${data[bad]} at flat index ${bad}`)
  if (data.length === 0) return { data, rows: 0, cols }
  const c = t.shape.length === 1 ? (t.shape[0] ?? 0) : (t.shape[t.shape.length - 1] ?? 0)
  if (c !== cols || t.shape.length > 2)
    throw new OmaiError('shape', `${name} must have ${cols} columns, got shape [${t.shape.join(', ')}]`)
  return { data, rows: data.length / cols, cols }
}

/** Check that a vector has the expected length. */
export function expectLength(x: Float64Array, n: number, name: string): void {
  if (x.length !== n) throw new OmaiError('shape', `${name} must have length ${n}, got ${x.length}`)
}

/** Solve A X = B for a square n x n A and B with k columns (row-major), by LU with partial pivoting. */
export function solveDense(a: Float64Array, b: Float64Array, n: number, k = 1): Float64Array {
  if (n === 0) return new Float64Array(0)
  const f = luFactor(fromStorage(Float64Array.from(a), [n, n], 'float64'))
  const rhs =
    k === 1 ? fromStorage(Float64Array.from(b), [n], 'float64') : fromStorage(Float64Array.from(b), [n, k], 'float64')
  return singularAsNaN(n * k, () => Float64Array.from(luSolve(f, rhs).data))
}

/** The result of a dense solve, or NaN throughout when the matrix is singular (the solvers read non-finite as singular). */
function singularAsNaN(length: number, solve: () => Float64Array): Float64Array {
  try {
    return solve()
  } catch (error) {
    if (error instanceof OmaiError && error.code === 'value') return new Float64Array(length).fill(Number.NaN)
    throw error
  }
}

/** Solve A^T x = b for a square n x n A by LU. */
export function solveDenseTransposed(a: Float64Array, b: Float64Array, n: number): Float64Array {
  if (n === 0) return new Float64Array(0)
  const f = luFactor(fromStorage(Float64Array.from(a), [n, n], 'float64'))
  return singularAsNaN(n, () =>
    Float64Array.from(luSolve(f, fromStorage(Float64Array.from(b), [n], 'float64'), { transpose: true }).data),
  )
}

/**
 * Solve S x = b for a symmetric positive (semi)definite S, by Cholesky with a jitter ladder for near-singular S: the
 * ladder of `choleskyJitter` up to a relative jitter of 1e-2, on the plain arrays (`dpotrf`, `dpotrs`). The interior-point
 * and active-set solvers call it every iteration on small systems, where wrapping the matrix as a tensor, checking it
 * and catching the error of each failed rung cost more than the factorisation. The factor and the two triangular solves
 * do the operations of the tensor routines in the same order.
 */
export function solveSpd(s: Float64Array, b: Float64Array, n: number): Float64Array {
  if (n === 0) return new Float64Array(0)
  for (const v of s)
    if (!Number.isFinite(v)) throw new OmaiError('value', 'solveSpd: the matrix has a NaN or infinite entry')
  // The symmetric part, entry by entry as the Cholesky kernel reads it (the matrix itself when it is symmetric).
  const a = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) a[i * n + j] = 0.5 * (s[i * n + j] ?? 0) + 0.5 * (s[j * n + i] ?? 0)
  let trace = 0
  let largest = 0
  for (let j = 0; j < n; j++) {
    trace += s[j * n + j] ?? 0
    largest = Math.max(largest, s[j * n + j] ?? 0)
  }
  const first = dpotrf(a, n)
  // A pivot below eps^2 of the largest diagonal entry is singular to working precision: it takes the ladder as well.
  const floor = Number.EPSILON * Number.EPSILON * largest
  let adequate = first.info === 0
  for (let j = 0; adequate && j < n; j++) {
    const p = first.factor[j * n + j] ?? 0
    if (p * p < floor || !(p > 0)) adequate = false
  }
  if (adequate) return dpotrs(first.factor, b, n)
  const scale = Math.abs(trace) / Math.max(1, n) || 1
  for (let rel = 1e-10; rel <= 1e-2 * (1 + 1e-12); rel *= 10) {
    const jitter = rel * scale
    const shifted = Float64Array.from(a)
    for (let j = 0; j < n; j++) shifted[j * n + j] = (shifted[j * n + j] ?? 0) + jitter
    const f = dpotrf(shifted, n)
    if (f.info === 0) return dpotrs(f.factor, b, n)
  }
  throw new OmaiError('value', 'solveSpd: not positive definite even with relative jitter 0.01')
}

/** y = A x (or A^T x) for a dense matrix, by BLAS dgemv. */
export function matVec(a: Dense, x: ArrayLike<number>, transpose = false): Float64Array {
  return dgemv(a.data, a.rows, a.cols, x, transpose)
}

/** A 1-D float64 tensor from numbers. */
export function vectorTensor(x: ArrayLike<number>): Tensor<'float64'> {
  return fromStorage(Float64Array.from(x), [x.length], 'float64')
}

/** The quadratic 1/2 x^T P x + q^T x for an n x n row-major P. */
export function quadraticValue(P: Float64Array, q: Float64Array, x: ArrayLike<number>): number {
  const n = q.length
  let s = 0
  for (let i = 0; i < n; i++) {
    let row = 0
    for (let j = 0; j < n; j++) row += (P[i * n + j] ?? 0) * (x[j] ?? 0)
    s += (x[i] ?? 0) * (0.5 * row + (q[i] ?? 0))
  }
  return s
}
