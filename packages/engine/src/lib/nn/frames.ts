/**
 * Frames for symmetry without symmetric layers (Puny et al., Frame Averaging): the PCA frames of a point cloud, the
 * single canonical pose of canonicalisation, the change of coordinates into a frame, and the average of any function over the
 * frames of its input, which is invariant (or equivariant) to rotations, reflections and translations of the cloud however the
 * function is built. Points are rows: a cloud is `[..., n, d]` and a transformation acts as x -> x Q^T + b.
 */

import { OmaiError } from '../base/index.ts'
import { det, eigh } from '../numerics/linalg/index.ts'
import {
  abs,
  add,
  arange,
  argmin,
  concat,
  equal,
  expandDims,
  flip,
  floor,
  greaterEqual,
  less,
  matmul,
  mean,
  mod,
  mul,
  pow,
  promoteFloat,
  reshape,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'

/** The group a frame set is for: all orthogonal maps (rotations and reflections) or the rotations alone. */
export type FrameGroup = 'O' | 'SO'

/** Options of {@link pcaFrames} and {@link canonicalPose}. */
export interface FrameOptions {
  /** `'O'` (default): 2^d frames, every sign choice. `'SO'`: the 2^(d-1) with determinant +1. */
  readonly group?: FrameGroup
  /** Centre the cloud first, so the frames are invariant to translation too (default true). */
  readonly translate?: boolean
}

/** The frames of a cloud. */
export interface PcaFrames {
  /** The frame rotations `[..., k, d, d]`, the principal axes as columns, each with its own sign choice. */
  readonly rotations: Value
  /** The origin of the frame `[..., d]`: the centroid, or zero without `translate`. */
  readonly origins: Value
  /** The covariance eigenvalues `[..., d]`, largest first; the frames are only equivariant when these are distinct. */
  readonly eigenvalues: Value
}

/** The single canonical pose of a cloud. */
export interface CanonicalPose {
  /** The frame rotation `[..., d, d]`. */
  readonly rotation: Value
  /** The origin `[..., d]`. */
  readonly origin: Value
  /** The covariance eigenvalues `[..., d]`, largest first. */
  readonly eigenvalues: Value
}

/** Options of {@link frameAverage}. */
export interface FrameAverageOptions {
  /**
   * `'invariant'` (default): the output does not change when the input is transformed, and is averaged as it is.
   * `'equivariant'`: the output is a set of vectors `[..., n, d]` that rotates with the input, and each frame's output is turned
   * back by that frame. `'positions'`: as equivariant, and the frame's origin is added back, so the output is a set of points that
   * also moves with the translation.
   */
  readonly output?: 'invariant' | 'equivariant' | 'positions'
}

const lift = (x: TensorLike): Value => promoteFloat(x)[0] as Value

function checkCloud(points: Value, who: string): { readonly n: number; readonly d: number } {
  if (points.shape.length < 2) throw new OmaiError('shape', `${who}: points must be [..., n, d]`)
  const n = points.shape[points.shape.length - 2] as number
  if (n < 2) throw new OmaiError('value', `${who}: a frame needs at least two points`)
  return { n, d: points.shape[points.shape.length - 1] as number }
}

/** Principal axes (largest variance first) as columns `[..., d, d]`, the origin, the eigenvalues and the centred cloud. */
function principal(
  points: Value,
  translate: boolean,
  who: string,
): { axes: Value; origin: Value; values: Value; centred: Value } {
  const { n } = checkCloud(points, who)
  const centroid = mean(points, -2)
  const origin = translate ? centroid : mul(centroid, 0)
  const centred = sub(points, expandDims(origin, -2))
  const decomposition = eigh(mul(matmul(swapaxes(centred, -1, -2), centred), 1 / n))
  return {
    axes: flip(decomposition.eigenvectors as Value, -1),
    origin,
    values: flip(decomposition.eigenvalues as Value, -1),
    centred,
  }
}

/** A matrix of columns with the sign of its determinant made +1 by negating its last column where needed. */
function properRotation(axes: Value): Value {
  const d = axes.shape[axes.shape.length - 1] as number
  const negative = reshape(less(det(axes), 0), [...axes.shape.slice(0, -2), 1, 1])
  const last = reshape(equal(arange(d), d - 1), [1, d])
  return mul(axes, where(mul(negative, last), -1, 1))
}

/** The sign vectors of a frame set `[k, d]`: every combination, or those with an even number of minus signs. */
function signTable(d: number, group: FrameGroup): Value {
  const free = group === 'SO' ? d - 1 : d
  const index = reshape(arange(2 ** free), [-1, 1])
  const bits = mod(floor(mul(index, pow(0.5, reshape(arange(free), [1, free])))), 2)
  const signs = sub(1, mul(bits, 2))
  return group === 'O' ? signs : concat([signs, sub(1, mul(mod(sum(bits, -1, true), 2), 2))], -1)
}

/**
 * The PCA frames of a point cloud (Puny et al. 2022): the centroid as origin and the principal axes of the covariance, with
 * every choice of the axes' signs: 2^d orthogonal frames for O(d) or the 2^(d-1) with determinant +1 for SO(d). Transforming
 * the cloud by Q and b transforms the set of frames by Q (and the origin by Q and b), so a function of the cloud in each frame,
 * averaged over the frames, is invariant to the group. The cloud may have leading batch axes.
 *
 * @param points - The cloud `[..., n, d]` with n at least 2.
 * @param options - The group (`'O'` or `'SO'`) and whether to centre the cloud.
 * @returns The rotations `[..., k, d, d]`, the origins `[..., d]` and the eigenvalues `[..., d]`, largest first.
 * @throws OmaiError with code `shape` or `value` for a cloud that is not `[..., n, d]` with n at least 2.
 * @concept symmetry
 * @index function PCA frames of a point cloud: the principal axes with every sign choice, for frame averaging.
 * @example
 * ```ts
 * import { pcaFrames } from 'omai-engine/nn'
 * const frames = pcaFrames([[2, 0], [-2, 0], [0, 1], [0, -1]])
 * frames.rotations.shape // => [4, 2, 2]
 * pcaFrames([[2, 0], [-2, 0], [0, 1], [0, -1]], { group: 'SO' }).rotations.shape // => [2, 2, 2]
 * ```
 */
export function pcaFrames(points: TensorLike, options: FrameOptions = {}): PcaFrames {
  const x = lift(points)
  const group = options.group ?? 'O'
  const { axes, origin, values } = principal(x, options.translate ?? true, 'pcaFrames')
  const d = axes.shape[axes.shape.length - 1] as number
  const base = group === 'SO' ? properRotation(axes) : axes
  const signs = reshape(signTable(d, group), [-1, 1, d])
  return { rotations: mul(expandDims(base, -3), signs), origins: origin, eigenvalues: values }
}

/**
 * The one canonical pose of a point cloud: the principal axes with each axis pointing the way the cloud's third moment along
 * it is positive (the axes of a PCA frame are only defined up to sign, and this picks the sign from the data, so the choice
 * follows a rotation of the cloud, unlike a fixed convention of the eigen-solver). For `'SO'` the axis whose third moment is
 * smallest in magnitude, the most ambiguous, is flipped when the determinant would be -1. It needs distinct eigenvalues and
 * non-zero third moments: a symmetric cloud has no canonical pose, and {@link pcaFrames} with {@link frameAverage} is the
 * answer there.
 *
 * @param points - The cloud `[..., n, d]` with n at least 2.
 * @param options - The group and whether to centre the cloud.
 * @returns The rotation `[..., d, d]`, the origin and the eigenvalues.
 * @throws OmaiError with code `shape` or `value` for a cloud that is not `[..., n, d]` with n at least 2.
 * @concept symmetry
 * @index function Canonical pose of a point cloud: principal axes signed by the third moment.
 * @example
 * ```ts
 * import { canonicalPose, toFrame } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * const cloud = [[3, 0], [-1, 1], [-1, -1], [0, 0.5]]
 * const pose = canonicalPose(cloud)
 * // The long axis of the cloud points along +x in its own frame, with the skewed tail on the left.
 * (toArray(toFrame(cloud, pose.rotation, pose.origin)) as number[][]).map((p) => Math.sign(p[0] as number)) // => [1, -1, -1, -1]
 * ```
 */
export function canonicalPose(points: TensorLike, options: FrameOptions = {}): CanonicalPose {
  const x = lift(points)
  const group = options.group ?? 'O'
  const { axes, origin, values, centred } = principal(x, options.translate ?? true, 'canonicalPose')
  const d = axes.shape[axes.shape.length - 1] as number
  const coordinates = matmul(centred, axes)
  const skew = sum(mul(mul(coordinates, coordinates), coordinates), -2)
  let sign = where(greaterEqual(skew, 0), 1, -1)
  if (group === 'SO') {
    const proper = reshape(less(det(mul(axes, expandDims(sign, -2))), 0), [...skew.shape.slice(0, -1), 1])
    const weakest = equal(arange(d), expandDims(argmin(abs(skew), -1), -1))
    sign = mul(sign, where(mul(proper, weakest), -1, 1))
  }
  return { rotation: mul(axes, expandDims(sign, -2)), origin, eigenvalues: values }
}

/**
 * The coordinates of a cloud in a frame: R^T (x - t) for each point, written for rows as (x - t) R. A cloud transformed by Q
 * and b has the same coordinates in the frame that Q and b carry along (the frame's rotation Q R and origin Q t + b).
 *
 * @param points - The cloud `[..., n, d]`.
 * @param rotation - The frame's rotation `[..., d, d]`.
 * @param origin - The frame's origin `[..., d]` (default zero).
 * @returns The coordinates `[..., n, d]`.
 * @throws OmaiError with code `shape` unless the rotation is `[..., d, d]` for the points' last axis d.
 * @concept symmetry
 * @index function Coordinates of a point cloud in a frame: R^T (x - t).
 * @example
 * ```ts
 * import { toFrame } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * // A frame turned a quarter turn: the point (1, 0) is at (0, -1) in it.
 * toArray(toFrame([[1, 0]], [[0, -1], [1, 0]])) // => [[0, -1]]
 * ```
 */
export function toFrame(points: TensorLike, rotation: TensorLike, origin?: TensorLike): Value {
  const x = lift(points)
  const r = lift(rotation)
  const d = x.shape[x.shape.length - 1] as number
  if (r.shape.length < 2 || r.shape[r.shape.length - 1] !== d || r.shape[r.shape.length - 2] !== d)
    throw new OmaiError('shape', 'toFrame: the rotation must be [..., d, d] for points [..., n, d]')
  const centred = origin === undefined ? x : sub(x, expandDims(lift(origin), -2))
  return matmul(centred, r)
}

/**
 * Average a function over the frames of its input (frame averaging): the function is applied to the cloud's coordinates in
 * every frame, all frames at once as one extra axis in front of the point axis, and the results are averaged. For a
 * function of any kind this gives an output that is exactly invariant to the group (`'invariant'`), or equivariant
 * (`'equivariant'`, `'positions'`) when each frame's output is turned back by its frame, whatever the function is inside.
 *
 * @param f - The function, from coordinates `[..., k, n, d]` to an output `[..., k, ...]` (it keeps the leading axes, k
 *   included, as every layer of the library does); equivariant outputs are `[..., k, n, d]`.
 * @param points - The cloud `[..., n, d]`.
 * @param frames - The frames of the cloud, from {@link pcaFrames} (or the one pose of {@link canonicalPose} as a set of one).
 * @param options - The kind of output.
 * @returns The average over the k frames, `[...]` followed by the output's own shape.
 * @throws OmaiError with code `shape` when an equivariant output is not `[..., k, n, d]`.
 * @concept symmetry
 * @index function Average a function over PCA frames: exactly invariant or equivariant output.
 * @example
 * ```ts
 * import { frameAverage, pcaFrames } from 'omai-engine/nn'
 * import { exp, mul, sum, toArray, type Value } from 'omai-engine/tensor'
 * const cloud = [[2, 0.1], [-2, 0.3], [0, 1], [0.2, -1.5]]
 * // A function that is not invariant at all (it reads the first coordinate)...
 * const f = (c: Value): Value => sum(exp(mul(c, [1, 0])), [-2, -1])
 * // ...is invariant to a quarter turn of the cloud once averaged over the frames.
 * const turned = [[-0.1, 2], [-0.3, -2], [-1, 0], [1.5, 0.2]]
 * const a = toArray(frameAverage(f, cloud, pcaFrames(cloud))) as number
 * const b = toArray(frameAverage(f, turned, pcaFrames(turned))) as number
 * Math.abs(a - b) < 1e-9 // => true
 * ```
 */
export function frameAverage(
  f: (coordinates: Value) => Value,
  points: TensorLike,
  frames: PcaFrames,
  options: FrameAverageOptions = {},
): Value {
  const x = lift(points)
  checkCloud(x, 'frameAverage')
  const kind = options.output ?? 'invariant'
  const rotations = frames.rotations
  const frameAxis = x.shape.length - 2
  const centred = sub(expandDims(x, -3), expandDims(expandDims(frames.origins, -2), -2))
  const out = f(matmul(centred, rotations))
  if (kind === 'invariant') return mean(out, frameAxis)
  if (out.shape.length !== x.shape.length + 1 || out.shape[out.shape.length - 1] !== x.shape[x.shape.length - 1])
    throw new OmaiError('shape', 'frameAverage: an equivariant output must be [..., k, n, d]')
  const back = mean(matmul(out, swapaxes(rotations, -1, -2)), frameAxis)
  return kind === 'positions' ? add(back, expandDims(frames.origins, -2)) : back
}
