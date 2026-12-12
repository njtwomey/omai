/**
 * Steerable kernel bases for the plane groups (Weiler and Cesa 2019; the e2cnn and escnn libraries): the kernels
 * K(x) that map a feature field of one type to a feature field of another so that turning the input turns the output,
 * K(g x) = rho_out(g) K(x) rho_in(g)^-1 for every g in a subgroup of O(2) (cyclic, dihedral, SO(2) or O(2)). The solutions
 * are found as the null space of the constraint on the coefficients of the angular harmonics, per angular frequency, and
 * sampled on a pixel grid with Gaussian rings as radial profiles, so a convolution with a combination of them is
 * equivariant. Field types are given by their representation matrices (trivial, sign, the two-dimensional rotation
 * irreps, direct sums, the regular representation of a cyclic group).
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  arctan2,
  cast,
  concat,
  cos,
  einsum,
  exp,
  eye,
  greater,
  kron,
  matmul,
  mul,
  onesLike,
  reshape,
  roll,
  sin,
  sliceAxis,
  sqrt,
  sub,
  swapaxes,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { blockDiag, eigh } from '../linalg/index.ts'

/** A subgroup of O(2): the cyclic group of rotations by multiples of 2 pi / order, the dihedral group (those and the reflection across the x axis), SO(2) or O(2). */
export type PlaneGroup =
  | { readonly kind: 'cyclic' | 'dihedral'; readonly order: number }
  | { readonly kind: 'so2' | 'o2' }

/** A field type: an orthogonal representation of the plane group on `dim` components. */
export interface PlaneRepresentation {
  readonly dim: number
  /** The angular frequencies of the irreps it contains (needed for SO(2) and O(2), where they bound the harmonics that can matter). */
  readonly frequencies: readonly number[]
  /** The matrix of the counter-clockwise rotation by `theta`, `[dim, dim]`. */
  readonly rotation: (theta: number) => Value
  /** The matrix of the reflection across the x axis, `[dim, dim]`, when the type has one (it is needed for dihedral groups and O(2)). */
  readonly reflection?: Value
}

/**
 * The trivial field type: a scalar field, unchanged by rotations and reflections.
 *
 * @returns The one-dimensional type.
 * @concept steerable-filters
 * @index function Trivial field type of a steerable CNN.
 * @example
 * ```ts
 * import { trivialRepresentation } from 'omai-engine/numerics/geometry'
 * trivialRepresentation().dim // => 1
 * ```
 */
export function trivialRepresentation(): PlaneRepresentation {
  return { dim: 1, frequencies: [0], rotation: () => eye(1), reflection: eye(1) }
}

/**
 * The sign field type: unchanged by rotations and negated by a reflection (a pseudo-scalar, such as a curl).
 *
 * @returns The one-dimensional type.
 * @concept steerable-filters
 * @index function Sign field type of a steerable CNN.
 * @example
 * ```ts
 * import { signRepresentation } from 'omai-engine/numerics/geometry'
 * signRepresentation().dim // => 1
 * ```
 */
export function signRepresentation(): PlaneRepresentation {
  return { dim: 1, frequencies: [0], rotation: () => eye(1), reflection: mul(eye(1), -1) }
}

/**
 * The two-dimensional irrep of frequency j: a rotation by theta turns the pair by j theta, and a reflection across the x
 * axis flips the sign of the second component. Frequency 1 is the type of a vector field.
 *
 * @param frequency - The frequency j, a positive integer.
 * @returns The two-dimensional type.
 * @throws OmaiError with code `value` unless the frequency is a positive integer.
 * @concept steerable-filters
 * @index function Two-dimensional rotation irrep of a steerable CNN.
 * @example
 * ```ts
 * import { rotationRepresentation } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(rotationRepresentation(1).rotation(Math.PI)).map((row) => row.map((v) => Math.round(v))) // => [[-1, 0], [0, -1]]
 * ```
 */
export function rotationRepresentation(frequency: number): PlaneRepresentation {
  if (!(Number.isInteger(frequency) && frequency >= 1))
    throw new OmaiError('value', 'rotationRepresentation: the frequency must be a positive integer')
  return {
    dim: 2,
    frequencies: [frequency],
    rotation: (theta) => {
      const c = Math.cos(frequency * theta)
      const s = Math.sin(frequency * theta)
      return tensor([
        [c, -s],
        [s, c],
      ])
    },
    reflection: tensor([
      [1, 0],
      [0, -1],
    ]),
  }
}

/**
 * The regular representation of the cyclic group of order N: N components that a rotation by a multiple of 2 pi / N shifts
 * cyclically (the type of the orientation axis of a p4 feature map for N = 4). Only rotations by multiples of 2 pi / N are
 * defined.
 *
 * @param order - N.
 * @returns The N-dimensional type.
 * @throws OmaiError with code `value` for an order below 1, or (when it is called) an angle that is not a multiple of 2 pi / N.
 * @concept steerable-filters
 * @index function Regular representation of a cyclic group.
 * @example
 * ```ts
 * import { regularRepresentation } from 'omai-engine/numerics/geometry'
 * regularRepresentation(4).dim // => 4
 * ```
 */
export function regularRepresentation(order: number): PlaneRepresentation {
  if (!(Number.isInteger(order) && order >= 1))
    throw new OmaiError('value', 'regularRepresentation: the order must be a positive integer')
  return {
    dim: order,
    frequencies: Array.from(toFlat(arange(Math.floor(order / 2) + 1))),
    rotation: (theta) => {
      const steps = (theta * order) / (2 * Math.PI)
      if (Math.abs(steps - Math.round(steps)) > 1e-9)
        throw new OmaiError('value', `regularRepresentation: ${theta} is not a multiple of 2 pi / ${order}`)
      return roll(eye(order), Math.round(steps), 0)
    },
  }
}

/**
 * The direct sum of field types: the components of each one after the other, rotated and reflected together.
 *
 * @param types - The types.
 * @returns The sum, with a reflection only if every part has one.
 * @concept steerable-filters
 * @index function Direct sum of steerable field types.
 * @example
 * ```ts
 * import { directSum, rotationRepresentation, trivialRepresentation } from 'omai-engine/numerics/geometry'
 * directSum([trivialRepresentation(), rotationRepresentation(1)]).dim // => 3
 * ```
 */
export function directSum(types: readonly PlaneRepresentation[]): PlaneRepresentation {
  const reflections = types.map((t) => t.reflection)
  const all = reflections.every((r): r is Value => r !== undefined)
  return {
    dim: types.reduce((total, t) => total + t.dim, 0),
    frequencies: types.flatMap((t) => [...t.frequencies]),
    rotation: (theta) => blockDiag(...types.map((t) => t.rotation(theta))),
    ...(all ? { reflection: blockDiag(...(reflections as Value[])) } : {}),
  }
}

/** A basis of steerable kernels between two field types, sampled on a pixel grid. */
export interface SteerableKernelBasis {
  /** The kernels `[K, out, in, size, size]`: rows run from bottom (y smallest) to top, columns from left to right, as in `circularHarmonicBasis`. */
  readonly basis: Value
  /** The angular frequency of each kernel. */
  readonly frequency: readonly number[]
  /** The radius of the ring each kernel lives on. */
  readonly ring: readonly number[]
}

/** Options of {@link e2KernelBasis}. */
export interface E2KernelOptions {
  /** The highest angular frequency of the harmonics tried (default: the sum of the highest frequencies in the two types). */
  readonly maxFrequency?: number
  /** The radii of the rings (default 0, 1, ..., floor((size - 1) / 2); only frequency 0 lives on radius 0). */
  readonly rings?: readonly number[]
  /** The width of the Gaussian profile of a ring in pixels (default 0.6). */
  readonly sigma?: number
}

/** The null space of the equivariance constraint at one frequency, as one (A, B) pair of `[out, in]` matrices per solution (B only for frequency above 0). */
function solutions(
  frequency: number,
  generators: readonly { readonly rotation?: number; readonly reflection?: boolean }[],
  inType: PlaneRepresentation,
  outType: PlaneRepresentation,
): { a: Value; b: Value | undefined }[] {
  const n = outType.dim * inType.dim
  const width = frequency === 0 ? n : 2 * n
  const rows: Value[] = []
  for (const g of generators) {
    const t =
      g.reflection === true
        ? kron(outType.reflection as Value, inType.reflection as Value)
        : kron(outType.rotation(g.rotation as number), inType.rotation(g.rotation as number))
    if (frequency === 0) rows.push(sub(eye(n), t))
    else {
      const angle = frequency * (g.rotation ?? 0)
      const turn =
        g.reflection === true
          ? tensor([
              [1, 0],
              [0, -1],
            ])
          : tensor([
              [Math.cos(angle), Math.sin(angle)],
              [-Math.sin(angle), Math.cos(angle)],
            ])
      rows.push(sub(kron(turn, eye(n)), kron(eye(2), t)))
    }
  }
  if (rows.length === 0) rows.push(zeros([1, width]))
  // The constraint has entries of order one, so the null space is the eigenvectors of M^T M with eigenvalues near zero (an
  // SVD cut relative to the largest singular value would count the rounding noise of an all-zero constraint as rank).
  const constraint = concat(rows, 0)
  const { eigenvalues, eigenvectors } = eigh(matmul(swapaxes(constraint, -1, -2), constraint))
  const small = toFlat(eigenvalues as Value).filter((v) => v < 1e-9).length
  return Array.from({ length: small }, (_, k) => {
    const v = reshape(sliceAxis(eigenvectors as Value, 1, k, k + 1), [-1])
    return {
      a: reshape(sliceAxis(v, 0, 0, n), [outType.dim, inType.dim]),
      b: frequency === 0 ? undefined : reshape(sliceAxis(v, 0, n, 2 * n), [outType.dim, inType.dim]),
    }
  })
}

/**
 * A basis of the kernels that map a field of type `inType` to a field of type `outType` equivariantly under a subgroup of
 * O(2), sampled on a `size` by `size` pixel grid. Each kernel is a Gaussian ring profile times a harmonic of one angular
 * frequency with matrix coefficients: `K(x) = R(r) (A cos(f phi) + B sin(f phi))`, where (A, B) span the null space of the
 * constraint `K(g x) = rho_out(g) K(x) rho_in(g)^-1` for the generators of the group (for SO(2) and O(2) it is imposed
 * under the rotation by 2 pi / M with M large enough that no frequency in play aliases). The number of kernels per ring
 * agrees with the theory: for SO(2), 1 between scalars, 2 between a scalar and a frequency-j irrep and 4 between two
 * irreps; for O(2) half of those. A convolution whose kernel is a combination of the basis (see {@link steerableKernel})
 * commutes with the group: for the cyclic and dihedral groups of order 4 and 8 it is exact on the grid.
 *
 * @param group - The group.
 * @param inType - The type of the input field.
 * @param outType - The type of the output field.
 * @param size - The grid size (positive).
 * @param options - The highest frequency, the rings and their width.
 * @returns The kernels with their frequency and ring.
 * @throws OmaiError with code `value` for a bad group order or size, or a type without the reflection a dihedral group or O(2) needs.
 * @concept steerable-filters
 * @reference Weiler and Cesa (2019), General E(2)-equivariant steerable CNNs.
 * @index function Steerable kernel basis between two field types for a plane group.
 * @example
 * ```ts
 * import { e2KernelBasis, rotationRepresentation, trivialRepresentation } from 'omai-engine/numerics/geometry'
 * // Scalar to vector under SO(2): two kernels (the gradient of a ring and its quarter turn) on each ring.
 * const k = e2KernelBasis({ kind: 'so2' }, trivialRepresentation(), rotationRepresentation(1), 5, { rings: [1] })
 * k.basis.shape // => [2, 2, 1, 5, 5]
 * k.frequency // => [1, 1]
 * ```
 */
export function e2KernelBasis(
  group: PlaneGroup,
  inType: PlaneRepresentation,
  outType: PlaneRepresentation,
  size: number,
  options: E2KernelOptions = {},
): SteerableKernelBasis {
  if (!(Number.isInteger(size) && size >= 1))
    throw new OmaiError('value', 'e2KernelBasis: size must be a positive integer')
  const finite = group.kind === 'cyclic' || group.kind === 'dihedral'
  const reflecting = group.kind === 'dihedral' || group.kind === 'o2'
  if (finite && !(Number.isInteger(group.order) && group.order >= 1))
    throw new OmaiError('value', 'e2KernelBasis: the order of a cyclic or dihedral group must be a positive integer')
  if (reflecting && (inType.reflection === undefined || outType.reflection === undefined))
    throw new OmaiError('value', 'e2KernelBasis: this group has reflections, so both types need one')
  const top = (t: PlaneRepresentation): number => t.frequencies.reduce((a, b) => Math.max(a, b), 0)
  const maxFrequency = options.maxFrequency ?? top(inType) + top(outType)
  // The rotation that generates the group; for SO(2) and O(2) a finite subgroup so large that no harmonic in play aliases.
  const turns = finite ? group.order : 2 * (maxFrequency + top(inType) + top(outType)) + 3
  const generators: { rotation?: number; reflection?: boolean }[] = []
  if (turns > 1) generators.push({ rotation: (2 * Math.PI) / turns })
  if (reflecting) generators.push({ reflection: true })
  const centre = (size - 1) / 2
  const axis = sub(arange(size), centre)
  const x = reshape(axis, [1, size])
  const y = reshape(axis, [size, 1])
  const r = sqrt(add(mul(x, x), mul(y, y)))
  const phi = arctan2(add(mul(x, 0), y), add(mul(y, 0), x))
  // The angular harmonics of a positive frequency have no value at the centre pixel.
  const away = cast(greater(r, 0), 'float64')
  const sigma = options.sigma ?? 0.6
  const rings = options.rings ?? Array.from(toFlat(arange(Math.floor(centre) + 1)))
  const kernels: Value[] = []
  const frequency: number[] = []
  const radius: number[] = []
  for (let f = 0; f <= maxFrequency; f++) {
    const found = solutions(f, generators, inType, outType)
    if (found.length === 0) continue
    const c = f === 0 ? undefined : mul(cos(mul(phi, f)), away)
    const s = f === 0 ? undefined : mul(sin(mul(phi, f)), away)
    for (const rho of rings) {
      if (rho === 0 && f > 0) continue
      const profile = exp(mul(mul(sub(r, rho), sub(r, rho)), -1 / (2 * sigma * sigma)))
      for (const { a, b } of found) {
        const angular =
          c === undefined || s === undefined || b === undefined
            ? einsum('ab,xy->abxy', a, onesLike(r))
            : add(einsum('ab,xy->abxy', a, c), einsum('ab,xy->abxy', b, s))
        kernels.push(mul(angular, profile))
        frequency.push(f)
        radius.push(rho)
      }
    }
  }
  const basis =
    kernels.length === 0
      ? zeros([0, outType.dim, inType.dim, size, size])
      : concat(
          kernels.map((k) => reshape(k, [1, outType.dim, inType.dim, size, size])),
          0,
        )
  return { basis, frequency, ring: radius }
}

/**
 * The kernel `[out, in, size, size]` with the given weights on a steerable basis, ready for a convolution.
 *
 * @param basis - The basis from {@link e2KernelBasis}.
 * @param weights - One weight per kernel `[K]`.
 * @returns The kernel.
 * @concept steerable-filters
 * @index function Steerable convolution kernel from weights on a basis.
 * @example
 * ```ts
 * import { e2KernelBasis, steerableKernel, trivialRepresentation } from 'omai-engine/numerics/geometry'
 * const basis = e2KernelBasis({ kind: 'cyclic', order: 4 }, trivialRepresentation(), trivialRepresentation(), 3)
 * steerableKernel(basis, [1, 0]).shape // => [1, 1, 3, 3]
 * ```
 */
export function steerableKernel(basis: SteerableKernelBasis, weights: Parameters<typeof einsum>[1]): Value {
  return einsum('k,kabxy->abxy', weights, basis.basis)
}
