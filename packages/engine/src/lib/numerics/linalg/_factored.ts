// Solves, inverses and log-determinants from a factorisation computed once, as primitives whose derivative rules reuse the
// factor (numerics efficiency review, NE-5). Each takes the matrix A as its first input and a factor of A computed from
// `stopGradient(A)`: the packed LU and its pivot indices (`luFactors`), or the Cholesky factor. The value is computed from
// the factor alone; the derivative goes through A, with rules written in the same primitives on the same factor, as JAX's
// `custom_linear_solve` does: the rules never factor again, and they stay differentiable to any order. The factor inputs take
// no cotangent: they are always the factor of A, whose dependence on A the rules of A carry. `solve`, `slogdet`, `det` and
// `inv` take these routes inside a transformation (or always, for an SPD matrix), and the fused kernels otherwise.
import {
  arg,
  batchLeading,
  bind,
  bind1,
  definePrimitive,
  expandDims,
  type FloatDType,
  type MaybeZero,
  matmul,
  matmulPrimitive,
  moveaxis,
  mul,
  neg,
  type Primitive,
  reshape,
  sizeOf,
  stopGradient,
  sub,
  sum,
  sumToShape,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'
import {
  choInverseKernel,
  detOfLu,
  luInverseKernel,
  luKernel,
  luSolveKernel,
  pivotSign,
  requireNonsingular,
  slogdetOfLu,
  triangularKernel,
} from './_kernels.ts'
import {
  assemble,
  batchSolve,
  matrixShape,
  matrixViews,
  mT,
  pairMatrices,
  requireRows,
  solveColumns,
  squareSize,
  sym,
} from './_matrix.ts'

// ---------------------------------------------------------------------------------------------------------------------
// Helpers

/** G X^T, or X G^T when `swap`, read without a transposed copy. */
function outer(g: Value, x: Value, swap: boolean): Value {
  return swap
    ? bind1(matmulPrimitive, [x, g], { transA: false, transB: true })
    : bind1(matmulPrimitive, [g, x], { transA: false, transB: true })
}

/**
 * The cotangent term G X^T (or X G^T) of a matrix of shape `shape` from G and X `[..., n, k]`, summed over the batch axes the
 * matrix does not have: a single matrix that serves a batch of right-hand sides takes the members' columns side by side, one
 * product of n x (count k) operands; other broadcasts are summed after the product.
 */
function outerSummed(g: Value, x: Value, swap: boolean, shape: readonly number[]): Value {
  if (shape.length === 2 && g.shape.length > 2) {
    const n = g.shape[g.shape.length - 2] ?? 0
    const columns = (v: Value): Value => reshape(moveaxis(v, -2, 0), [n, -1])
    return outer(columns(g), columns(x), swap)
  }
  return sumToShape(outer(g, x, swap), shape)
}

/** The pivot indices of each matrix of a `[..., n]` int32 tensor. */
function pivotViews(piv: Tensor, n: number): Int32Array[] {
  const data = piv.data as Int32Array
  const count = n === 0 ? 0 : data.length / n
  return Array.from({ length: count }, (_, b) => data.subarray(b * n, (b + 1) * n))
}

// ---------------------------------------------------------------------------------------------------------------------
// LU

/** Parameters of the LU factors: the routine named by a non-finite entry (none: passed through, as `slogdet` and `det` do). */
interface LuFactorsParams {
  readonly name: string | null
}

/**
 * The packed LU factorisation with partial pivoting of each matrix (`luKernel`) and its LAPACK pivot indices, as float64 and
 * int32 tensors `[..., n, n]` and `[..., n]`. It has no derivative rules: it is applied to `stopGradient(A)` only.
 */
const luFactorsPrimitive: Primitive<LuFactorsParams> = definePrimitive<LuFactorsParams>({
  name: 'luFactors',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [
      { shape: a.shape, dtype: 'float64' },
      { shape: a.shape.slice(0, -1), dtype: 'int32' },
    ]
  },
  impl: ([a], { name }) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, name ?? 'luFactors')
    const batch = av.shape.slice(0, -2)
    // The kernel copies the matrix it factors, so float64 data is read in place.
    const factors = matrixViews(av, name ?? undefined).map((m) => luKernel(m, n))
    const pivots = new Int32Array(factors.length * n)
    factors.forEach((f, b) => {
      pivots.set(f.piv, b * n)
    })
    return [
      assemble(
        av,
        'float64',
        batch,
        [n, n],
        factors.map((f) => f.lu),
      ),
      av.backend.wrap('int32', [...batch, n], pivots),
    ]
  },
  batch: (xs, ds, p, n) => batchLeading(luFactorsPrimitive, xs, ds, p, n),
})

/** The LU factors of a matrix, computed without a derivative. */
export function luFactorsOf(a: Value, name: string | null): [Value, Value] {
  return bind(luFactorsPrimitive, [stopGradient(a)], { name }) as [Value, Value]
}

interface LuSolveParams {
  readonly transpose: boolean
}

/**
 * op(A)^{-1} B from the LU factors of A: inputs (A, LU, pivots, B). A has no batch of its own when it is shared by a batch of
 * right-hand sides (one factor, all their columns solved together).
 */
const luSolvePrimitive: Primitive<LuSolveParams> = definePrimitive<LuSolveParams>({
  name: 'luSolveFactored',
  abstractEval: (xs) => {
    requireRows('solve', arg(xs, 0).shape, arg(xs, 3).shape)
    return [arg(xs, 3)]
  },
  impl: ([, lu, piv, b], { transpose }) => {
    const factor = lu as NonNullable<typeof lu>
    const rhs = b as NonNullable<typeof b>
    const n = squareSize(factor.shape, 'solve')
    const { batch, n: k } = matrixShape(rhs.shape, 'solve')
    requireRows('solve', factor.shape, rhs.shape)
    const bs = matrixViews(rhs, 'solve')
    const lus = matrixViews(factor)
    const pivs = pivotViews(piv as Tensor, n)
    for (const m of lus) requireNonsingular(m, n)
    const dtype = rhs.dtype as FloatDType
    if (pairMatrices('solve', lus.length, bs.length) === 'shared') {
      const out = solveColumns(bs, n, k, dtype, (columns, width) =>
        luSolveKernel(lus[0] as Float64Array, pivs[0] as Int32Array, columns, n, width, transpose, k),
      )
      return [rhs.backend.wrap(dtype, [...rhs.shape], out)]
    }
    const parts = lus.map((m, i) => luSolveKernel(m, pivs[i] as Int32Array, bs[i] as Float64Array, n, k, transpose))
    return [assemble(rhs, dtype, batch, [n, k], parts)]
  },
  // X = op(A)^{-1} B: dX = op(A)^{-1} (dB - op(dA) X), from the same factor.
  jvp: ([a, lu, piv], [ta, , , tb], p, [x]) => {
    let rhs: MaybeZero = tb ?? null
    if (ta !== null && ta !== undefined) {
      const term = bind1(matmulPrimitive, [ta, x as Value], p.transpose ? { transA: true, transB: false } : null)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    return [rhs === null ? null : bind1(luSolvePrimitive, [a as Value, lu as Value, piv as Value, rhs], p)]
  },
  // dB = op(A)^{-T} dX from the same factor; dA = -dB X^T (or -X dB^T when solving with A^T), summed over a batch that A
  // serves whole. An input that needs no cotangent gets none.
  vjp: ([g], [a, lu, piv], p, [x], needs) => {
    if (g === null || g === undefined) return [null, null, null, null]
    const av = a as Value
    const gb = bind1(luSolvePrimitive, [av, lu as Value, piv as Value, g], { transpose: !p.transpose })
    const ga = needs?.[0] === false ? null : neg(outerSummed(gb, x as Value, p.transpose, av.shape))
    return [ga, null, null, needs?.[3] === false ? null : gb]
  },
  batch: (xs, ds, p, n) => batchSolve(luSolvePrimitive, xs, ds, p, n),
  describe: (p) => (p.transpose ? 'transposed' : ''),
})

/** op(A)^{-1} B from the LU factors of A (B `[..., n, k]`, batches already brought together). */
export function luSolveFactored(a: Value, lu: Value, piv: Value, b: Value, transpose = false): Value {
  return bind1(luSolvePrimitive, [a, lu, piv, b], { transpose })
}

/**
 * A^{-1} from the LU factors of A by `luInverseKernel` (2 n^3 / 3 multiply-adds, where the solve against the identity takes
 * n^3): inputs (A, LU, pivots). Its rules are written with the output alone (dX = -X dA X), so a derivative that needs A^{-1}
 * takes one kernel call and no solve, and the inverse itself stays differentiable to any order.
 */
const luInversePrimitive: Primitive<null> = definePrimitive<null>({
  name: 'luInverseFactored',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: ([a, lu, piv]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'solve')
    const pivs = pivotViews(piv as Tensor, n)
    const parts = matrixViews(lu as Tensor).map((m, i) => luInverseKernel(m, pivs[i] as Int32Array, n))
    return [assemble(av, av.dtype as FloatDType, av.shape.slice(0, -2), [n, n], parts)]
  },
  // X = A^{-1}: dX = -X dA X.
  jvp: (_xs, [ta], _p, [x]) => {
    if (ta === null || ta === undefined) return [null]
    const xv = x as Value
    return [neg(matmul(matmul(xv, ta), xv))]
  },
  // dA = -X^T G X^T.
  vjp: ([g], _xs, _p, [x], needs) => {
    if (g === null || g === undefined || needs?.[0] === false) return [null, null, null]
    const xt = mT(x as Value)
    return [neg(matmul(matmul(xt, g), xt)), null, null]
  },
  batch: (xs, ds, p, n) => batchLeading(luInversePrimitive, xs, ds, p, n),
})

/** A^{-1} from the LU factors of A (`luFactorsOf`), differentiable to any order in A. */
export function luInverse(a: Value, lu: Value, piv: Value): Value {
  return bind1(luInversePrimitive, [a, lu, piv], null)
}

/** The sign and log |det| of each matrix from its LU factors: inputs (A, LU, pivots). */
const luSlogdetPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'slogdetFactored',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    const out = { shape: a.shape.slice(0, -2), dtype: a.dtype }
    return [out, out]
  },
  impl: ([a, lu, piv]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'slogdet')
    const batch = av.shape.slice(0, -2)
    const lus = matrixViews(lu as Tensor)
    const pivs = pivotViews(piv as Tensor, n)
    // The determinant of a 0 x 0 matrix is 1 (numpy), and a 0 x 0 factor has no matrices.
    const results =
      n === 0
        ? Array.from({ length: sizeOf(batch) }, () => ({ sign: 1, logabsdet: 0 }))
        : lus.map((m, i) => slogdetOfLu(m, pivotSign(pivs[i] as Int32Array, n), n))
    const dtype = av.dtype as FloatDType
    return [
      assemble(
        av,
        dtype,
        batch,
        [],
        results.map((r) => [r.sign]),
      ),
      assemble(
        av,
        dtype,
        batch,
        [],
        results.map((r) => [r.logabsdet]),
      ),
    ]
  },
  // d log|det A| = tr(A^{-1} dA), with A^{-1} from the same factor; the sign is piecewise constant.
  jvp: ([a, lu, piv], [ta]) => {
    if (ta === null || ta === undefined) return [null, null]
    const inverse = luInverse(a as Value, lu as Value, piv as Value)
    return [null, sum(sum(mul(mT(inverse), ta), -1), -1)]
  },
  vjp: ([, g], [a, lu, piv]) => {
    if (g === null || g === undefined) return [null, null, null]
    const inverse = luInverse(a as Value, lu as Value, piv as Value)
    return [mul(expandDims(expandDims(g, -1), -1), mT(inverse)), null, null]
  },
  batch: (xs, ds, p, n) => batchLeading(luSlogdetPrimitive, xs, ds, p, n),
})

/** The sign and log |det| of A from its LU factors. */
export function luSlogdetFactored(a: Value, lu: Value, piv: Value): [Value, Value] {
  return bind(luSlogdetPrimitive, [a, lu, piv], null) as [Value, Value]
}

/** The determinant of each matrix from its LU factors (the product of the pivots of `detKernel`): inputs (A, LU, pivots). */
const luDetPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'detFactored',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [{ shape: a.shape.slice(0, -2), dtype: a.dtype }]
  },
  impl: ([a, lu, piv]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'det')
    const batch = av.shape.slice(0, -2)
    const lus = matrixViews(lu as Tensor)
    const pivs = pivotViews(piv as Tensor, n)
    const results =
      n === 0
        ? Array.from({ length: sizeOf(batch) }, () => 1)
        : lus.map((m, i) => detOfLu(m, pivotSign(pivs[i] as Int32Array, n), n))
    return [
      assemble(
        av,
        av.dtype as FloatDType,
        batch,
        [],
        results.map((r) => [r]),
      ),
    ]
  },
  // d det A = det A tr(A^{-1} dA), with A^{-1} from the same factor.
  jvp: ([a, lu, piv], [ta], _p, [d]) => {
    if (ta === null || ta === undefined) return [null]
    const inverse = luInverse(a as Value, lu as Value, piv as Value)
    return [mul(d as Value, sum(sum(mul(mT(inverse), ta), -1), -1))]
  },
  vjp: ([g], [a, lu, piv], _p, [d]) => {
    if (g === null || g === undefined) return [null, null, null]
    const inverse = luInverse(a as Value, lu as Value, piv as Value)
    return [mul(expandDims(expandDims(mul(g, d as Value), -1), -1), mT(inverse)), null, null]
  },
  batch: (xs, ds, p, n) => batchLeading(luDetPrimitive, xs, ds, p, n),
})

/** The determinant of A from its LU factors. */
export function luDetFactored(a: Value, lu: Value, piv: Value): Value {
  return bind1(luDetPrimitive, [a, lu, piv], null)
}

// ---------------------------------------------------------------------------------------------------------------------
// SPD: the factor is the lower Cholesky factor L of A = L L^T. A is read as its symmetric part (as `cholesky` reads it), so the
// tangents are symmetrised and the cotangents are symmetric.

const LOWER = { lower: true, transpose: false, unitDiagonal: false } as const
const LOWER_T = { lower: true, transpose: true, unitDiagonal: false } as const

/** A^{-1} B from the Cholesky factor of A: inputs (A, L, B); the two triangular passes of `choSolve`, so its bits. */
const spdSolvePrimitive: Primitive<null> = definePrimitive<null>({
  name: 'spdSolveFactored',
  abstractEval: (xs) => {
    requireRows('solve', arg(xs, 0).shape, arg(xs, 2).shape)
    return [arg(xs, 2)]
  },
  impl: ([, l, b]) => {
    const factor = l as NonNullable<typeof l>
    const rhs = b as NonNullable<typeof b>
    const n = squareSize(factor.shape, 'solve')
    const { batch, n: k } = matrixShape(rhs.shape, 'solve')
    requireRows('solve', factor.shape, rhs.shape)
    // As `choSolve`: a NaN or an infinity in the right-hand side is passed through to the solution.
    const bs = matrixViews(rhs)
    const ls = matrixViews(factor)
    const dtype = rhs.dtype as FloatDType
    const both = (m: Float64Array, columns: Float64Array, width: number): Float64Array =>
      triangularKernel(m, triangularKernel(m, columns, n, width, LOWER, k), n, width, LOWER_T, k)
    if (pairMatrices('solve', ls.length, bs.length) === 'shared') {
      const out = solveColumns(bs, n, k, dtype, (columns, width) => both(ls[0] as Float64Array, columns, width))
      return [rhs.backend.wrap(dtype, [...rhs.shape], out)]
    }
    const parts = ls.map((m, i) => both(m, bs[i] as Float64Array, k))
    return [assemble(rhs, dtype, batch, [n, k], parts)]
  },
  // X = A^{-1} B: dX = A^{-1} (dB - sym(dA) X), from the same factor.
  jvp: ([a, l], [ta, , tb], _p, [x]) => {
    let rhs: MaybeZero = tb ?? null
    if (ta !== null && ta !== undefined) {
      const term = bind1(matmulPrimitive, [sym(ta), x as Value], null)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    return [rhs === null ? null : bind1(spdSolvePrimitive, [a as Value, l as Value, rhs], null)]
  },
  // dB = A^{-1} dX (A is symmetric) from the same factor, dA = -sym(dB X^T), summed over a batch that A serves whole: O(n^2 k)
  // given the factor, where the route through the Cholesky rule costs about 3 n^3.
  vjp: ([g], [a, l], _p, [x], needs) => {
    if (g === null || g === undefined) return [null, null, null]
    const av = a as Value
    const gb = bind1(spdSolvePrimitive, [av, l as Value, g], null)
    const ga = needs?.[0] === false ? null : neg(sym(outerSummed(gb, x as Value, false, av.shape)))
    return [ga, null, needs?.[2] === false ? null : gb]
  },
  batch: (xs, ds, p, n) => batchSolve(spdSolvePrimitive, xs, ds, p, n),
})

/** A^{-1} B for a symmetric positive-definite A from its Cholesky factor L (B `[..., n, k]`, batches already brought together). */
export function spdSolveFactored(a: Value, l: Value, b: Value): Value {
  return bind1(spdSolvePrimitive, [a, l, b], null)
}

/** A^{-1} from the Cholesky factor of A by `choInverseKernel` (exactly symmetric): inputs (A, L). */
const spdInversePrimitive: Primitive<null> = definePrimitive<null>({
  name: 'spdInverseFactored',
  abstractEval: (xs) => [arg(xs, 0)],
  impl: ([a, l]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'inv')
    const parts = matrixViews(l as Tensor).map((m) => choInverseKernel(m, n))
    return [assemble(av, av.dtype as FloatDType, av.shape.slice(0, -2), [n, n], parts)]
  },
  // X = A^{-1}: dX = -X sym(dA) X, written with the output, so no factorisation and no solve.
  jvp: (_xs, [ta], _p, [x]) => {
    if (ta === null || ta === undefined) return [null]
    const xv = x as Value
    return [neg(matmul(matmul(xv, sym(ta)), xv))]
  },
  vjp: ([g], _xs, _p, [x]) => {
    if (g === null || g === undefined) return [null, null]
    const xv = x as Value
    return [neg(sym(matmul(matmul(xv, g), xv))), null]
  },
  batch: (xs, ds, p, n) => batchLeading(spdInversePrimitive, xs, ds, p, n),
})

/** A^{-1} for a symmetric positive-definite A from its Cholesky factor L. */
export function spdInverseFactored(a: Value, l: Value): Value {
  return bind1(spdInversePrimitive, [a, l], null)
}

/** log det A = 2 sum log diag(L) from the Cholesky factor of A: inputs (A, L). */
const spdLogdetPrimitive: Primitive<null> = definePrimitive<null>({
  name: 'spdLogdetFactored',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [{ shape: a.shape.slice(0, -2), dtype: a.dtype }]
  },
  impl: ([a, l]) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'slogdet')
    const batch = av.shape.slice(0, -2)
    const ls = matrixViews(l as Tensor)
    // The sum of the logarithms in order, doubled: the bits of `choleskyLogdet`.
    const logdet = (m: Float64Array): number => {
      let s = 0
      for (let i = 0; i < n; i++) s += Math.log(m[i * (n + 1)] ?? 0)
      return s * 2
    }
    const results = n === 0 ? Array.from({ length: sizeOf(batch) }, () => 0) : ls.map(logdet)
    return [
      assemble(
        av,
        av.dtype as FloatDType,
        batch,
        [],
        results.map((r) => [r]),
      ),
    ]
  },
  // d log det A = tr(A^{-1} dA), with A^{-1} (symmetric) from the same factor.
  jvp: ([a, l], [ta]) => {
    if (ta === null || ta === undefined) return [null]
    return [sum(sum(mul(spdInverseFactored(a as Value, l as Value), ta), -1), -1)]
  },
  vjp: ([g], [a, l]) => {
    if (g === null || g === undefined) return [null, null]
    return [mul(expandDims(expandDims(g, -1), -1), spdInverseFactored(a as Value, l as Value)), null]
  },
  batch: (xs, ds, p, n) => batchLeading(spdLogdetPrimitive, xs, ds, p, n),
})

/** log det A for a symmetric positive-definite A from its Cholesky factor L. */
export function spdLogdetFactored(a: Value, l: Value): Value {
  return bind1(spdLogdetPrimitive, [a, l], null)
}
