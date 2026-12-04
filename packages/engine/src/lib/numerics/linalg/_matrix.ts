// Helpers shared by the linear-algebra primitives: batching of the kernels over leading axes, and the small matrix
// operations (transpose of the last two axes, diagonal embedding, symmetrisation) the derivative rules are written in.
import { OmaiError } from '../../base/index.ts'
import {
  add,
  allocate,
  type BatchDim,
  type BatchResult,
  batchLeading,
  bind,
  broadcastShapes,
  broadcastTo,
  cast,
  diagonal,
  expandDims,
  eye,
  type FloatDType,
  moveaxis,
  moveBatchAxis,
  mul,
  type Primitive,
  reshape,
  type Storage,
  sizeOf,
  swapaxes,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'
import { assertFinite } from '../_vector.ts'

/** The batch shape and matrix size of a value with at least two axes. */
export function matrixShape(shape: readonly number[], name: string): { batch: number[]; m: number; n: number } {
  if (shape.length < 2) throw new OmaiError('shape', `${name}: expected a matrix (at least two axes)`)
  return { batch: shape.slice(0, -2), m: shape[shape.length - 2] ?? 0, n: shape[shape.length - 1] ?? 0 }
}

/**
 * Run an iteration built on `inv` and `solve` for the matrix function `name`: a singular matrix inside it is reported as
 * `name: <reason>` (a `value` error), not as the message of the inner solve, which names neither the function nor the cause.
 */
export function namingSingular<T>(name: string, reason: string, run: () => T): T {
  try {
    return run()
  } catch (error) {
    if (error instanceof OmaiError && error.code === 'value' && error.message.includes('singular'))
      throw new OmaiError('value', `${name}: ${reason}`)
    throw error
  }
}

/** Require a square matrix (or batch of them) and return its size. */
export function squareSize(shape: readonly number[], name: string): number {
  const { m, n } = matrixShape(shape, name)
  if (m !== n) throw new OmaiError('shape', `${name}: expected a square matrix, got ${m} x ${n}`)
  return n
}

/**
 * Run `run`, a routine built on the factorisations, for the function `name`: a non-finite entry rejected inside it is
 * reported as `name: input has a non-finite entry ...` (a `value` error), not as the message of the inner kernel, which
 * names a function the caller did not write.
 */
export function namingNonFinite<T>(name: string, run: () => T): T {
  try {
    return run()
  } catch (error) {
    if (error instanceof OmaiError && error.code === 'value' && error.message.includes('non-finite entry'))
      throw new OmaiError('value', error.message.replace(/^[^:]*:/, `${name}:`))
    throw error
  }
}

/**
 * The matrices of a tensor as float64 copies, one per batch element, for a kernel that writes into its input. With a `name`,
 * the routine is one that decides or summarises (a factorisation or a solve), and a NaN or infinite entry throws `value`
 * naming it (the NaN rule of the domain: one O(n) scan against the O(n^3) of the kernel).
 */
export function matrices(x: Tensor, name?: string): Float64Array[] {
  const { m, n } = matrixShape(x.shape, 'matrices')
  if (name !== undefined) assertFinite(name, x.data)
  const size = m * n
  const count = size === 0 ? 0 : x.data.length / size
  const data = x.data
  // `slice` and the typed-array constructor copy in one block; `Float64Array.from` on a subarray walks its iterator (five times
  // slower).
  return Array.from({ length: count }, (_, b) =>
    data instanceof Float64Array
      ? data.slice(b * size, (b + 1) * size)
      : new Float64Array(data.subarray(b * size, (b + 1) * size)),
  )
}

/**
 * The matrices of a tensor, one per batch element, for a kernel that only reads its input: views into float64 storage (no
 * copy), float64 copies of any other dtype. With a `name`, a NaN or infinite entry throws `value` naming it, as in
 * {@link matrices}. The views alias the tensor, so the kernel given them must never write into them.
 */
export function matrixViews(x: Tensor, name?: string): Float64Array[] {
  const data = x.data
  if (!(data instanceof Float64Array)) return matrices(x, name)
  const { m, n } = matrixShape(x.shape, 'matrices')
  if (name !== undefined) assertFinite(name, data)
  const size = m * n
  const count = size === 0 ? 0 : data.length / size
  return Array.from({ length: count }, (_, b) => data.subarray(b * size, (b + 1) * size))
}

/** Numeric storage as float64, for a kernel that only reads it: the storage itself when it is float64, else a converted copy. */
export function float64Of(data: ArrayLike<number>): Float64Array {
  return data instanceof Float64Array ? data : new Float64Array(data)
}

/**
 * Assemble per-batch-element results into a tensor of shape [...batch, ...inner] with the given dtype. A single float64 part
 * of the right length becomes the tensor's storage as it is (no copy): the parts are the kernels' own new arrays, never views
 * of an input.
 */
export function assemble(
  like: Tensor,
  dtype: FloatDType,
  batch: readonly number[],
  inner: readonly number[],
  parts: readonly ArrayLike<number>[],
): Tensor {
  const size = sizeOf(inner)
  const only = parts.length === 1 ? parts[0] : undefined
  if (dtype === 'float64' && only instanceof Float64Array && only.length === size && sizeOf(batch) === 1)
    return like.backend.wrap(dtype, [...batch, ...inner], only)
  const out = allocate(dtype, sizeOf(batch) * size)
  parts.forEach((p, b) => {
    for (let i = 0; i < size; i++) out[b * size + i] = p[i] ?? 0
  })
  return like.backend.wrap(dtype, [...batch, ...inner], out)
}

/**
 * Whether a solve's matrix is one matrix shared by every member of the right-hand side's batch, to be factored once: it has
 * no batch of its own (every batch axis has length 1). A traced matrix takes this route too: the cotangent rules of the solves
 * sum its cotangent over the batch it serves.
 */
export function sharedMatrix(a: Value): boolean {
  return a.shape.length >= 2 && sizeOf(a.shape.slice(0, -2)) === 1
}

/**
 * The operands of a solve, matrix `[..., n, n]` (or a band) and right-hand side `[..., n, k]`, brought to a common batch
 * shape: as {@link broadcastBatch}, except that a matrix without a batch of its own (constant or differentiated) is not copied
 * along a batch of right-hand sides. It is passed as a single matrix and the right-hand side alone takes the common batch shape; the solve
 * primitives then factor it once and solve every member's columns together.
 */
export function broadcastSolve(a: Value, b: Value): [Value, Value] {
  if (b.shape.length < 2 || !sharedMatrix(a)) return broadcastBatch(a, b)
  const bBatch = b.shape.slice(0, -2)
  if (sizeOf(bBatch) <= 1) return broadcastBatch(a, b)
  // Every batch axis of the matrix has length 1, so the common batch is the right-hand side's, with any extra leading axes
  // of length 1 that the matrix brings: a reshape, not a copy.
  const target = [...broadcastShapes(a.shape.slice(0, -2), bBatch), ...b.shape.slice(-2)]
  const rhs = target.length === b.shape.length ? b : reshape(b, target)
  const matrix = a.shape.length === 2 ? a : reshape(a, a.shape.slice(-2))
  return [matrix, rhs]
}

/**
 * The batch rule of a solve primitive whose operands are (matrix, any factors of it, right-hand side): when only the right-hand
 * side is batched and the matrix is shared (see {@link broadcastSolve}), the right-hand side's batch goes in front and the matrix
 * and its factors are left as they are, so the primitive factors it (or uses its factor) once for the whole batch; otherwise the
 * rule of every factorisation, {@link batchLeading}.
 */
export function batchSolve<P>(
  primitive: Primitive<P>,
  xs: readonly Value[],
  ds: readonly BatchDim[],
  params: P,
  size: number,
): BatchResult {
  const last = xs.length - 1
  const a = xs[0]
  const b = xs[last]
  const db = ds[last] ?? null
  const matrixShared = ds.slice(0, last).every((d) => (d ?? null) === null)
  if (last >= 1 && a !== undefined && b !== undefined && matrixShared && db !== null && size > 1 && sharedMatrix(a)) {
    const outputs = bind(primitive, [...xs.slice(0, last), moveBatchAxis(b, db, 0, size)], params)
    return { outputs, dims: outputs.map(() => 0) }
  }
  const da = ds[0] ?? null
  if (a !== undefined && b !== undefined && a.shape.length - (da === null ? 0 : 1) === 2) {
    // Each example has one matrix (with its factors) for a batch of right-hand sides of its own: that batch is laid out as
    // columns, [size, n, (its members) k], and every example's matrix serves its columns at once, without copies of it.
    const rhs = moveBatchAxis(b, db, 0, size)
    const inner = rhs.shape.slice(1, -2)
    if (inner.length > 0) {
      const n = rhs.shape[rhs.shape.length - 2] ?? 0
      const k = rhs.shape[rhs.shape.length - 1] ?? 0
      const columns = reshape(moveaxis(rhs, -2, 1), [size, n, -1])
      const others = xs.slice(0, last).map((x, i) => moveBatchAxis(x, ds[i] ?? null, 0, size))
      const outputs = bind(primitive, [...others, columns], params).map((o) =>
        moveaxis(reshape(o, [size, n, ...inner, k]), 1, -2),
      )
      return { outputs, dims: outputs.map(() => 0) }
    }
  }
  return batchLeading(primitive, xs, ds, params, size)
}

/**
 * Pair the matrices of a solve with the members of its right-hand side: one each (the batches agree), or one matrix for a
 * batch of right-hand sides (`shared`, from {@link broadcastSolve} and {@link batchSolve}).
 */
export function pairMatrices(name: string, matrixCount: number, rhsCount: number): 'each' | 'shared' {
  if (matrixCount === rhsCount) return 'each'
  if (matrixCount === 1) return 'shared'
  throw new OmaiError(
    'shape',
    `${name}: ${matrixCount} matrices against ${rhsCount} right-hand sides (the batches of the matrix and the right-hand side must agree)`,
  )
}

/**
 * Solve one matrix against the right-hand sides of a batch at once. The members' columns are laid side by side as one
 * n x (count k) right-hand side, `solveAll` solves it with one factorisation, and the solution is laid back out member by
 * member as `[count, n, k]` storage of `dtype`. Each column goes through the same operations in the same order as it would
 * alone, so the result has the bits of solving the members one by one.
 */
export function solveColumns(
  rhs: readonly Float64Array[],
  n: number,
  k: number,
  dtype: FloatDType,
  solveAll: (columns: Float64Array, width: number) => Float64Array,
): Storage<FloatDType> {
  const count = rhs.length
  const width = count * k
  const columns = new Float64Array(n * width)
  rhs.forEach((member, m) => {
    for (let i = 0; i < n; i++) columns.set(member.subarray(i * k, (i + 1) * k), i * width + m * k)
  })
  const x = solveAll(columns, width)
  const out = allocate(dtype, count * n * k)
  for (let m = 0; m < count; m++)
    for (let i = 0; i < n; i++) {
      const from = i * width + m * k
      const to = m * n * k + i * k
      for (let q = 0; q < k; q++) out[to + q] = x[from + q] ?? 0
    }
  return out
}

/**
 * Throw `shape` when the right-hand side of a solve with a square matrix has not one row for each of its columns: `b` of
 * shape `[..., n, k]` (or `[n]` for a vector) against a matrix `[..., n, n]`. Without the check a longer right-hand side had
 * its extra rows ignored, a shorter one was read past its end as zeros, and a batch of vectors given as `[B, n]` was read as
 * one B x n matrix. A matrix that is not square, or a right-hand side without axes, is left to the routine's own checks.
 */
export function requireRows(name: string, a: readonly number[], b: readonly number[]): void {
  if (a.length < 2 || b.length === 0) return
  const n = a[a.length - 1] ?? 0
  if ((a[a.length - 2] ?? 0) !== n) return
  const rows = b.length === 1 ? (b[0] ?? 0) : (b[b.length - 2] ?? 0)
  if (rows === n) return
  const hint = b.length === 2 && b[1] === n ? '; a batch of vectors goes as [..., n, 1], or through vmap' : ''
  throw new OmaiError(
    'shape',
    `${name}: the right-hand side of shape [${b.join(', ')}] has ${rows} row${rows === 1 ? '' : 's'}, but the matrix of shape [${a.join(', ')}] needs ${n}${hint}`,
  )
}

/** Transpose of the last two axes. */
export function mT(x: Value): Value {
  return swapaxes(x, -1, -2)
}

/** The diagonal of the last two axes, as the last axis. */
export function diagPart(x: Value): Value {
  return diagonal(x, 0, -2, -1)
}

/** A diagonal matrix (or batch) from a vector (or batch of vectors) along the last axis. */
export function diagEmbed(v: Value): Value {
  const k = v.shape[v.shape.length - 1] ?? 0
  return mul(expandDims(v, -1), eye(k))
}

/** (X + X^T) / 2 over the last two axes. */
export function sym(x: Value): Value {
  return mul(add(x, mT(x)), 0.5)
}

/** Broadcast the batch axes of two matrix operands to a common batch shape (the matrix axes are kept). */
export function broadcastBatch(a: Value, b: Value): [Value, Value] {
  const batch = broadcastShapes(a.shape.slice(0, -2), b.shape.slice(0, -2))
  const to = (x: Value): Value => {
    const target = [...batch, ...x.shape.slice(-2)]
    return x.shape.length === target.length && x.shape.every((d, i) => d === target[i]) ? x : broadcastTo(x, target)
  }
  return [to(a), to(b)]
}

/** A 1-D right-hand side is a vector (numpy 2's rule): add a trailing axis, and say so. */
export function asColumns(_a: Value, b: Value): { b: Value; vector: boolean } {
  return b.shape.length === 1 ? { b: expandDims(b, -1), vector: true } : { b, vector: false }
}

/** The n x n identity in the dtype of `like`. */
export function identity(n: number, like: Value): Value {
  return like.dtype === 'float64' ? eye(n) : cast(eye(n), like.dtype)
}

/** The asymmetry of a matrix, from {@link relativeAsymmetry}. */
export interface Asymmetry {
  /** max |a_ij - a_ji| / max |a| (0 for the zero matrix, NaN when an entry is not finite). */
  readonly value: number
  /** The row of the largest gap (of the non-finite entry when `value` is NaN). */
  readonly i: number
  /** Its column. */
  readonly j: number
  /** max |a_ij| (NaN when an entry is not finite), the scale the factorisations read. */
  readonly largest: number
}

/**
 * The relative asymmetry max |a_ij - a_ji| / max |a| of one n x n matrix (0 for the zero matrix, NaN when an entry is not finite),
 * with the position of the largest gap and the largest magnitude: one pass that tells a factorisation of a symmetric matrix
 * whether its input is finite, whether it is symmetric and how far from unit scale it is.
 */
export function relativeAsymmetry(x: ArrayLike<number>, n: number): Asymmetry {
  let largest = 0
  let gap = 0
  let at = [0, 0] as [number, number]
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const aij = x[i * n + j] ?? 0
      if (!Number.isFinite(aij)) return { value: Number.NaN, i, j, largest: Number.NaN }
      // A comparison rather than Math.max (the same value for finite entries; see scaleExponent).
      const magnitude = Math.abs(aij)
      if (magnitude > largest) largest = magnitude
      if (j > i) {
        const d = Math.abs(aij - (x[j * n + i] ?? 0))
        if (d > gap) {
          gap = d
          at = [i, j]
        }
      }
    }
  }
  return { value: largest === 0 ? 0 : gap / largest, i: at[0], j: at[1], largest }
}

/** The relative asymmetry above which `cholesky` and `eigh` refuse a matrix instead of reading its symmetric part. */
export const SYMMETRY_TOLERANCE = 1e-2

/**
 * Throw `value` when the matrix is not symmetric to {@link SYMMETRY_TOLERANCE} of its largest entry: the factorisations of symmetric
 * matrices answer for the symmetric part `(A + A^T) / 2`, which for an input that is meant to be symmetric but is not (an upper triangle
 * only, a matrix built wrongly) is a different matrix from the one the caller has in mind, silently. Rounding-level
 * asymmetry and the 1e-4 perturbations of a finite-difference check pass (the tolerance is deliberately wide: a caller that has
 * drifted further than 1% is wrong, one that has drifted by 1e-3 can ask `isSymmetric`); `{ symmetrise: true }` at the call skips the check.
 */
export function requireSymmetric(x: ArrayLike<number>, n: number, name: string): void {
  checkSymmetry(relativeAsymmetry(x, n), name)
}

/** The check of {@link requireSymmetric} on an asymmetry already measured. */
export function checkSymmetry(r: Asymmetry, name: string): void {
  if (r.value > SYMMETRY_TOLERANCE)
    throw new OmaiError(
      'value',
      `${name}: the matrix is not symmetric (entries [${r.i}, ${r.j}] and [${r.j}, ${r.i}] differ by ${r.value.toExponential(1)} of the largest entry, above ${SYMMETRY_TOLERANCE}); ${name} reads the symmetric part (A + A^T) / 2 only when called with { symmetrise: true }`,
    )
}
