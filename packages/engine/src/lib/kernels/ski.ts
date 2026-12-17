/**
 * Structured kernel interpolation (SKI, KISS-GP; Wilson and Nickisch 2015): a stationary base kernel k is evaluated on a
 * regular grid U of inducing points and extended to the data by local interpolation, so that K is approximated by
 * W K_UU W' with W a sparse matrix of interpolation weights (four per dimension for the cubic convolution of Keys, two
 * for the linear rule). The grid matrix K_UU is Toeplitz in one dimension and block-Toeplitz in several, so its product
 * with a vector is a circulant embedding and a few fast Fourier transforms, and a product with the whole K costs
 * O(n + m log m) instead of O(n^2). {@link skiKernel} is the approximation as an ordinary kernel (dense, for checking and
 * for small problems); {@link skiOperator} is the lazy operator that conjugate gradients (`batchedCg`, `cg`) can use.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { fftn, ifftn } from '../numerics/fourier/fft.ts'
import { nextFastLen } from '../numerics/fourier/helpers.ts'
import { type CsrMatrix, fromCoo, type LinearOperator, spmm, toDense, transposeCsr } from '../numerics/sparse/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  broadcastTo,
  cast,
  clip,
  cMul,
  expandDims,
  floor,
  lessEqual,
  matmul,
  mul,
  ones,
  primalOf,
  promoteFloat,
  repeat,
  reshape,
  sliceAxis,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { defineKernel, type Kernel, type KernelParams } from './kernel.ts'

/** The interpolation rule: Keys' cubic convolution (four points per dimension, exact for quadratics) or the linear rule (two). */
export type SkiInterpolation = 'cubic' | 'linear'

/** Options of {@link skiKernel} and {@link skiOperator}. */
export interface SkiOptions {
  /** The grid: for each input dimension its coordinates, ascending and evenly spaced (at least 4 for cubic, 2 for linear). */
  readonly grid: readonly TensorLike[]
  /** The interpolation rule (default cubic). */
  readonly interpolation?: SkiInterpolation
}

interface Axis {
  readonly coordinates: Tensor
  readonly size: number
  readonly origin: number
  readonly spacing: number
}

function axisOf(coordinates: TensorLike, rule: SkiInterpolation, dimension: number): Axis {
  const c = asTensor(coordinates) as Tensor
  if (c.shape.length !== 1)
    throw new OmaiError('shape', `ski: grid[${dimension}] must be a vector, got [${c.shape.join(', ')}]`)
  const size = c.shape[0] ?? 0
  const least = rule === 'cubic' ? 4 : 2
  if (size < least)
    throw new OmaiError(
      'value',
      `ski: grid[${dimension}] needs at least ${least} points for ${rule} interpolation, got ${size}`,
    )
  const values = toFlat(c)
  const origin = values[0] as number
  const spacing = ((values[size - 1] as number) - origin) / (size - 1)
  if (!(spacing > 0)) throw new OmaiError('value', `ski: grid[${dimension}] must be strictly increasing`)
  const worst = maxOf(Array.from(values, (v, i) => Math.abs(v - (origin + i * spacing))))
  if (worst > 1e-8 * spacing) throw new OmaiError('value', `ski: grid[${dimension}] must be evenly spaced`)
  return { coordinates: c, size, origin, spacing }
}

/** The coordinates of every grid node, `[m, d]`, the last dimension varying fastest. */
function lattice(axes: readonly Axis[]): Tensor {
  const shape = axes.map((a) => a.size)
  const columns = axes.map((a, j) => {
    const placed = reshape(
      a.coordinates,
      shape.map((s, i) => (i === j ? s : 1)),
    )
    return reshape(broadcastTo(placed, shape), [-1])
  })
  return stack(columns, 1) as Tensor
}

/** Keys' cubic convolution kernel (a = -1/2) at distance s. */
const keys = (s: Value): Value => {
  const s2 = mul(s, s)
  const s3 = mul(s2, s)
  const near = add(sub(mul(s3, 1.5), mul(s2, 2.5)), 1)
  const far = add(sub(add(mul(s3, -0.5), mul(s2, 2.5)), mul(s, 4)), 2)
  return where(lessEqual(s, 1), near, far)
}

/**
 * The interpolation weights of SKI: a sparse `[n, m]` matrix whose row for a point holds the weights of the grid nodes around
 * it (`4^d` for the cubic rule, `2^d` for the linear rule, a tensor product over the dimensions); each row sums to one.
 *
 * @param x - The points `[n, d]`, inside the grid (for the cubic rule, at least one spacing from its ends).
 * @param options - The grid and the rule.
 * @returns The sparse weight matrix, in the row-major order of the grid nodes.
 * @throws OmaiError with code `shape` for points that do not match the grid's dimensions, `value` for a point outside the
 * interpolable range of the grid or a grid that is not evenly spaced.
 * @index function Interpolation weights of structured kernel interpolation.
 * @example
 * ```ts
 * import { skiWeights } from 'omai-engine/kernels'
 * import { toArray } from 'omai-engine/tensor'
 * import { toDense } from 'omai-engine/numerics/sparse'
 * toArray(toDense(skiWeights([[1.5]], { grid: [[0, 1, 2, 3, 4]], interpolation: 'linear' }))) // => [[0, 0.5, 0.5, 0, 0]]
 * ```
 */
export function skiWeights(x: TensorLike, options: SkiOptions): CsrMatrix {
  const rule = options.interpolation ?? 'cubic'
  const axes = options.grid.map((g, j) => axisOf(g, rule, j))
  const pts = promoteFloat(x)[0] as Value
  const rowsOf = pts.shape.length === 1 ? reshape(pts, [1, -1]) : pts
  if (rowsOf.shape.length !== 2 || rowsOf.shape[1] !== axes.length)
    throw new OmaiError('shape', `skiWeights: points must be [n, ${axes.length}], got [${pts.shape.join(', ')}]`)
  const n = rowsOf.shape[0] ?? 0
  const stencil = rule === 'cubic' ? [-1, 0, 1, 2] : [0, 1]
  const lowest = rule === 'cubic' ? 1 : 0
  let indices: Value = zeros([n, 1])
  let weights: Value = ones([n, 1])
  axes.forEach((axis, j) => {
    const position = mul(sub(sliceAxis(rowsOf, 1, j, j + 1), axis.origin), 1 / axis.spacing)
    const highest = axis.size - 1 - (rule === 'cubic' ? 1 : 0)
    const flat = toFlat(primalOf(position))
    const outside = flat.findIndex((v) => v < lowest - 1e-9 || v > highest + 1e-9)
    if (outside >= 0)
      throw new OmaiError(
        'value',
        `skiWeights: point ${outside} lies outside the interpolable range of grid dimension ${j} (grid positions ${lowest} to ${highest}, got ${(flat[outside] as number).toFixed(4)})`,
      )
    const cell = clip(floor(position), lowest, highest - 1)
    const t = sub(position, cell)
    const nodes = add(cell, reshape(asTensor(stencil), [1, stencil.length]))
    const w = stack(
      stencil.map((o) => (rule === 'cubic' ? keys(abs(sub(t, o))) : sub(1, abs(sub(t, o))))),
      1,
    )
    // The node index of this dimension combined with the ones before it (row-major), and the product of the weights.
    const width = stencil.length
    const previous = indices.shape[1] ?? 1
    indices = reshape(add(mul(expandDims(indices, 2), axis.size), reshape(nodes, [n, 1, width])), [n, previous * width])
    weights = reshape(mul(expandDims(weights, 2), reshape(w, [n, 1, width])), [n, previous * width])
  })
  const per = indices.shape[1] ?? 1
  const rowIndex = toFlat(cast(repeat(arange(n), per), 'int32'))
  const colIndex = toFlat(cast(reshape(indices, [-1]), 'int32'))
  const m = axes.reduce((acc, a) => acc * a.size, 1)
  return fromCoo(rowIndex, colIndex, reshape(weights, [-1]), [n, m])
}

/** The kernel matrix of SKI: W_x K_UU W_y', dense, with K_UU from the base kernel (differentiable in its hyperparameters). */
function skiMatrix(base: Kernel, axes: readonly Axis[], options: SkiOptions, x: Value, y: Value | undefined): Value {
  const u = lattice(axes)
  const kuu = base.k(u)
  const wx = toDense(skiWeights(primalOf(x), options))
  const left = matmul(wx, kuu)
  const wy = y === undefined ? wx : toDense(skiWeights(primalOf(y), options))
  return matmul(left, swapaxes(wy, 0, 1))
}

/**
 * The SKI approximation of a kernel as a kernel: k(x, y) = w(x)' K_UU w(y), with w(x) the interpolation weights of x on
 * the grid and K_UU the base kernel on the grid nodes. It is a positive semi-definite kernel whenever the base kernel is,
 * differentiable in the base kernel's hyperparameters, and agrees with the base kernel up to the interpolation error
 * (which falls as the cube of the grid spacing). The matrix is dense; for large problems use {@link skiOperator}.
 *
 * @param base - A stationary kernel of the grid's dimension.
 * @param options - The grid (coordinates per dimension) and the interpolation rule.
 * @returns The kernel.
 * @throws OmaiError with code `value` for a base kernel that is not stationary or a bad grid.
 * @index kernel SKI approximation of a stationary kernel from grid interpolation.
 * @example
 * ```ts
 * import { rbfKernel, skiKernel } from 'omai-engine/kernels'
 * import { linspace, toArray, toFlat } from 'omai-engine/tensor'
 * const k = skiKernel(rbfKernel({ lengthScale: 0.5 }), { grid: [toFlat(linspace(-1, 3, 41))] })
 * const exact = rbfKernel({ lengthScale: 0.5 })
 * Math.abs((toArray(k.k([[0.3]], [[1.1]])) as number[][])[0][0] - (toArray(exact.k([[0.3]], [[1.1]])) as number[][])[0][0]) < 1e-4 // => true
 * ```
 */
export function skiKernel(base: Kernel, options: SkiOptions): Kernel {
  if (!base.stationary) throw new OmaiError('value', `skiKernel: the base kernel must be stationary, got ${base.name}`)
  const rule = options.interpolation ?? 'cubic'
  const axes = options.grid.map((g, j) => axisOf(g, rule, j))
  const basePrefixed = Object.fromEntries(Object.entries(base.constraints).map(([path, c]) => [`base.${path}`, c]))
  return defineKernel({
    name: 'ski',
    params: { base: base.params },
    constraints: basePrefixed,
    stationary: false,
    psd: base.psd,
    ...(base.psdDimension === undefined ? {} : { psdDimension: base.psdDimension }),
    config: { interpolation: rule, grid: axes.map((a) => [a.origin, a.spacing, a.size]) },
    parts: (p) => [base.withParams(p['base'] as KernelParams)],
    matrix: (_p, x, y, parts) => skiMatrix(parts[0] as Kernel, axes, options, x, y),
    diag: (_p, x, parts) => {
      const kuu = (parts[0] as Kernel).k(lattice(axes))
      const w = toDense(skiWeights(primalOf(x), options))
      return sum(mul(matmul(w, kuu), w), 1)
    },
  })
}

/** The lazy SKI operator: a {@link LinearOperator} plus its product with a block of columns. */
export interface SkiOperator extends LinearOperator {
  /** The product with a block `[n, t]`, the form `batchedCg` takes. */
  readonly block: (b: Tensor) => Tensor
  /** The number of grid nodes. */
  readonly nodes: number
}

/**
 * The SKI approximation of the Gram matrix of `x` plus noise, K = W K_UU W' + noise I, as a lazy operator: the product with
 * a vector is the sparse product with W', a circulant embedding of the (block) Toeplitz matrix K_UU evaluated by FFT, and the
 * sparse product with W, with no n by n matrix formed. It can be passed to `cg` and `batchedCg` (through `block`).
 *
 * @param base - A stationary kernel of the grid's dimension.
 * @param x - The inputs `[n, d]`.
 * @param options - The grid, the rule, and the noise variance added to the diagonal (default 0).
 * @returns The operator.
 * @throws OmaiError with code `value` for a base kernel that is not stationary, a bad grid or an input outside it.
 * @index function Structured kernel interpolation Gram operator for large Gaussian processes.
 * @example
 * ```ts
 * import { rbfKernel, skiOperator } from 'omai-engine/kernels'
 * import { linspace, toFlat } from 'omai-engine/tensor'
 * const op = skiOperator(rbfKernel({ lengthScale: 1 }), [[0.2], [0.9], [1.5]], { grid: [toFlat(linspace(-1, 3, 21))], noise: 0.1 })
 * op.shape // => [3, 3]
 * ```
 */
export function skiOperator(
  base: Kernel,
  x: TensorLike,
  options: SkiOptions & { readonly noise?: number },
): SkiOperator {
  if (!base.stationary)
    throw new OmaiError('value', `skiOperator: the base kernel must be stationary, got ${base.name}`)
  const rule = options.interpolation ?? 'cubic'
  const axes = options.grid.map((g, j) => axisOf(g, rule, j))
  const noise = options.noise ?? 0
  const w = skiWeights(x, options)
  const wt = transposeCsr(w)
  const n = w.shape[0]
  const sizes = axes.map((a) => a.size)
  const embedded = sizes.map((s) => nextFastLen(2 * s - 1))
  const dims = axes.length
  // The first column of the circulant embedding: the kernel at each offset along every axis, folded so that an index past
  // the middle is a negative offset (the middle entries, which touch only the zero padding, are left at offset zero).
  const offsets = axes.map((axis, j) => {
    const i = arange(embedded[j] as number)
    const s = axis.size
    const e = embedded[j] as number
    const steps = where(lessEqual(i, s - 1), i, where(lessEqual(e - s + 1, i), sub(i, e), mul(i, 0)))
    return mul(steps, axis.spacing)
  })
  const offsetLattice = lattice(
    offsets.map((coordinates, j) => ({
      ...(axes[j] as Axis),
      coordinates: coordinates as Tensor,
      size: embedded[j] as number,
    })),
  )
  const first = reshape(base.k(offsetLattice, zeros([dims])), embedded)
  const spectrum = fftn(
    first,
    undefined,
    Array.from({ length: dims }, (_, j) => j),
  )
  const spectrumColumn = { re: expandDims(spectrum.re, -1), im: expandDims(spectrum.im, -1) }
  const transform = Array.from({ length: dims }, (_, j) => j)
  const gridProduct = (v: Tensor): Tensor => {
    const t = v.shape[1] ?? 1
    const shaped = reshape(v, [...sizes, t])
    const product = cMul(fftn(shaped, embedded, transform), spectrumColumn)
    let out: Value = ifftn(product, undefined, transform).re
    sizes.forEach((s, j) => {
      out = sliceAxis(out, j, 0, s)
    })
    return reshape(out, [-1, t]) as Tensor
  }
  const block = (b: Tensor): Tensor => {
    const core = spmm(w, gridProduct(spmm(wt, b) as Tensor)) as Tensor
    return (noise === 0 ? core : add(core, mul(b, noise))) as Tensor
  }
  return {
    shape: [n, n],
    block,
    nodes: sizes.reduce((acc, s) => acc * s, 1),
    matvec: (v) => reshape(block(reshape(promoteFloat(v)[0] as Value, [n, 1]) as Tensor), [n]),
  }
}
