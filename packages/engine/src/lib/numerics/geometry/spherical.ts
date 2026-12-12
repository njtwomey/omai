/**
 * Real spherical harmonics and the representation theory of SO(3) built on them: the harmonics of a batch of directions
 * (differentiable, from the recurrences in Cartesian coordinates), the Wigner D-matrices that rotate them, the
 * Clebsch-Gordan (Wigner 3j) coupling tensors in the real basis, and the irrep strings of equivariant networks ('8x0e +
 * 8x1o + 4x2e'). The harmonics of degree l are indexed l^2 + l + m for m = -l..l, with the cosine kind for m > 0 and the
 * sine kind for m < 0 and no Condon-Shortley phase, so degree 1 is (y, z, x) up to the factor and degree 2 begins with xy.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  concat,
  cos,
  div,
  einsum,
  eye,
  kron,
  matmul,
  maximum,
  mul,
  norm,
  onesLike,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  sub,
  swapaxes,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { eigh } from '../linalg/index.ts'
import { gaussLegendre } from '../quadrature/index.ts'
import { rotationFromRotvec } from './transforms.ts'

/** How the harmonics of one degree are scaled. */
export type HarmonicNormalisation = 'integral' | 'component' | 'norm'

/** Options of {@link sphericalHarmonics}. */
export interface SphericalHarmonicsOptions {
  /** Divide each direction by its length first (default true); false gives the solid harmonics r^l Y of the input. */
  readonly normalize?: boolean
  /**
   * `'integral'` (default): orthonormal on the sphere. `'component'`: the squared norm of a degree-l block is 2l + 1 on the
   * unit sphere (each component has mean square 1). `'norm'`: the block has norm 1.
   */
  readonly normalization?: HarmonicNormalisation
}

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

function factorial(n: number): number {
  let out = 1
  for (let i = 2; i <= n; i++) out *= i
  return out
}

/**
 * The real spherical harmonics up to degree lMax of a batch of directions, `[..., (lMax + 1)^2]`: Y_{l,m} = N_lm P_l^m(cos
 * theta) cos(m phi) for m > 0, N_l0 P_l for m = 0 and N_l|m| P_l^|m| sin(|m| phi) for m < 0, with the factor sqrt(2) for
 * m != 0, built from the three-term recurrence in z and the powers of x + iy, so it is differentiable and takes traced values.
 *
 * @param lMax - The highest degree (a non-negative integer).
 * @param directions - Vectors `[..., 3]` (x, y, z).
 * @param options - Whether to normalise the directions, and the scale of each degree.
 * @returns The values `[..., (lMax + 1)^2]`, degree by degree.
 * @throws OmaiError with code `shape` unless the last axis has length 3, `value` for a bad degree.
 * @concept spherical-harmonics
 * @index function Real spherical harmonics of directions, differentiable.
 * @example
 * ```ts
 * import { sphericalHarmonics } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * // Degree 0 is the constant 1 / sqrt(4 pi); degree 1 is sqrt(3 / (4 pi)) times (y, z, x).
 * const y = toArray(sphericalHarmonics(1, [0, 0, 1])) as number[]
 * y.map((v) => Math.round(v * 1e9) / 1e9) // => [0.282094792, 0, 0.488602512, 0]
 * ```
 */
export function sphericalHarmonics(
  lMax: number,
  directions: TensorLike,
  options: SphericalHarmonicsOptions = {},
): Value {
  if (!(Number.isInteger(lMax) && lMax >= 0))
    throw new OmaiError('value', 'sphericalHarmonics: lMax must be a non-negative integer')
  const d = fl(directions)
  if (d.shape[d.shape.length - 1] !== 3)
    throw new OmaiError('shape', 'sphericalHarmonics: directions must have a last axis of length 3')
  const r = options.normalize === false ? d : div(d, maximum(norm(d, 2, -1, true), 1e-300))
  const x = sliceAxis(r, -1, 0, 1)
  const y = sliceAxis(r, -1, 1, 2)
  const z = sliceAxis(r, -1, 2, 3)
  const rr = add(add(mul(x, x), mul(y, y)), mul(z, z))
  const one = onesLike(z)
  // Re and Im of (x + iy)^m.
  const cosines: Value[] = [one]
  const sines: Value[] = [mul(one, 0)]
  for (let m = 1; m <= lMax; m++) {
    const c = cosines[m - 1] as Value
    const s = sines[m - 1] as Value
    cosines.push(sub(mul(x, c), mul(y, s)))
    sines.push(add(mul(x, s), mul(y, c)))
  }
  // P~[m][l] = r^(l - m) P_l^m(cos theta) / sin^m, without the Condon-Shortley phase.
  const legendre: Value[][] = []
  for (let m = 0; m <= lMax; m++) {
    const column: Value[] = []
    let doubleFactorial = 1
    for (let k = 2 * m - 1; k > 1; k -= 2) doubleFactorial *= k
    column[m] = mul(one, doubleFactorial)
    if (m + 1 <= lMax) column[m + 1] = mul(mul(z, 2 * m + 1), column[m] as Value)
    for (let l = m + 2; l <= lMax; l++)
      column[l] = div(
        sub(mul(mul(z, 2 * l - 1), column[l - 1] as Value), mul(mul(rr, l + m - 1), column[l - 2] as Value)),
        l - m,
      )
    legendre[m] = column
  }
  const normalisation = options.normalization ?? 'integral'
  const terms: Value[] = []
  for (let l = 0; l <= lMax; l++) {
    const scale =
      normalisation === 'integral'
        ? 1
        : normalisation === 'component'
          ? Math.sqrt(4 * Math.PI)
          : Math.sqrt((4 * Math.PI) / (2 * l + 1))
    for (let m = -l; m <= l; m++) {
      const k = Math.abs(m)
      const n =
        Math.sqrt(((2 * l + 1) / (4 * Math.PI)) * (factorial(l - k) / factorial(l + k))) *
        (k === 0 ? 1 : Math.SQRT2) *
        scale
      const angular = k === 0 ? one : m > 0 ? (cosines[k] as Value) : (sines[k] as Value)
      terms.push(mul(mul(angular, (legendre[k] as Value[])[l] as Value), n))
    }
  }
  return concat(terms, -1)
}

/** The quadrature on the sphere that integrates polynomials up to degree 2l + 1 exactly: Gauss-Legendre in z, uniform in phi. */
function sphereRule(l: number): { readonly points: Value; readonly weights: Value } {
  const rule = gaussLegendre(l + 1)
  const azimuths = 2 * l + 1
  const z = reshape(rule.nodes, [l + 1, 1])
  const s = sqrt(maximum(sub(1, mul(z, z)), 0))
  const phi = reshape(mul(add(arange(azimuths), 0.5), (2 * Math.PI) / azimuths), [1, azimuths])
  const x = reshape(mul(s, cos(phi)), [-1, 1])
  const y = reshape(mul(s, sin(phi)), [-1, 1])
  const zs = reshape(add(mul(z, 0), mul(z, onesLike(phi))), [-1, 1])
  const w = reshape(mul(mul(reshape(rule.weights, [l + 1, 1]), onesLike(phi)), (2 * Math.PI) / azimuths), [-1, 1])
  return { points: concat([x, y, zs], -1), weights: w }
}

/**
 * The Wigner D-matrix of degree l in the real basis of {@link sphericalHarmonics}, the matrix with Y_l(R r) = D_l(R) Y_l(r), for
 * rotations R `[..., 3, 3]`. It is the integral over the sphere of Y_l(R r) Y_l(r)^T, evaluated exactly by a quadrature
 * rule, so it is differentiable in R and needs no Euler angles. D_0 = 1, D_1 is R in the order (y, z, x), and D_l(R1 R2) =
 * D_l(R1) D_l(R2).
 *
 * @param l - The degree.
 * @param rotation - Rotation matrices `[..., 3, 3]`.
 * @returns The matrices `[..., 2l + 1, 2l + 1]`.
 * @throws OmaiError with code `shape` unless the last two axes are 3 by 3.
 * @concept spherical-harmonics
 * @index function Wigner D-matrix of a rotation in the real spherical-harmonic basis.
 * @example
 * ```ts
 * import { wignerD } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * // A quarter turn about z takes (x, y, z) to (-y, x, z): in the (y, z, x) order of degree 1, y -> x and x -> -y.
 * const d = toArray(wignerD(1, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])) as number[][]
 * d.map((row) => row.map((v) => Math.round(v * 1e9) / 1e9 + 0)) // => [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
 * ```
 */
export function wignerD(l: number, rotation: TensorLike): Value {
  if (!(Number.isInteger(l) && l >= 0)) throw new OmaiError('value', 'wignerD: l must be a non-negative integer')
  const r = fl(rotation)
  if (r.shape.length < 2 || r.shape[r.shape.length - 1] !== 3 || r.shape[r.shape.length - 2] !== 3)
    throw new OmaiError('shape', 'wignerD: rotation must be [..., 3, 3]')
  const { points, weights } = sphereRule(l)
  const block = (p: Value): Value => sliceAxis(sphericalHarmonics(l, p), -1, l * l, (l + 1) * (l + 1))
  const turned = matmul(points, swapaxes(r, -1, -2))
  const weighted = mul(block(turned), weights)
  return matmul(swapaxes(weighted, -1, -2), block(points))
}

const couplings = new Map<string, Value>()

/**
 * The Clebsch-Gordan coupling tensor of three degrees in the real basis of {@link sphericalHarmonics}: the array C
 * `[2 l1 + 1, 2 l2 + 1, 2 l3 + 1]` that is invariant under rotation, sum C[i, j, k] D_l1(R)[a, i] D_l2(R)[b, j] D_l3(R)[c, k] =
 * C[a, b, c] (the real Wigner 3j symbol). It exists, and is unique up to its scale, when l3 lies between |l1 - l2| and l1 + l2,
 * and is zero otherwise. It is found as the null space of the invariance constraint under two generic rotations, scaled to unit
 * Frobenius norm with the sign that makes its largest entry positive, so it equals the usual coefficients up to that sign and
 * the order of the real basis. Results are cached.
 *
 * @param l1 - The first degree.
 * @param l2 - The second degree.
 * @param l3 - The coupled degree.
 * @returns The tensor, zeros when the triangle condition fails.
 * @throws OmaiError with code `value` for a degree that is not a non-negative integer.
 * @concept spherical-harmonics
 * @index function Real Clebsch-Gordan coupling tensor, the rotation-invariant array of three degrees.
 * @example
 * ```ts
 * import { clebschGordan } from 'omai-engine/numerics/geometry'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two vectors couple to a scalar by the dot product: the identity matrix over sqrt(3).
 * const c = toFlat(clebschGordan(1, 1, 0)).map((v) => Math.round(v * 1e6) / 1e6)
 * c // => [0.57735, 0, 0, 0, 0.57735, 0, 0, 0, 0.57735]
 * ```
 */
export function clebschGordan(l1: number, l2: number, l3: number): Value {
  for (const l of [l1, l2, l3])
    if (!(Number.isInteger(l) && l >= 0))
      throw new OmaiError('value', 'clebschGordan: degrees must be non-negative integers')
  const shape = [2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1]
  const keyed = `${l1},${l2},${l3}`
  const cached = couplings.get(keyed)
  if (cached !== undefined) return cached
  let out: Value
  if (l3 < Math.abs(l1 - l2) || l3 > l1 + l2) out = zeros(shape)
  else {
    const n = (2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1)
    let constraint: Value = zeros([n, n])
    for (const rotvec of [
      [0.4, 0.8, 1.2],
      [-1.8, 0.9, 0.45],
    ]) {
      const r = rotationFromRotvec(rotvec).asMatrix()
      const action = kron(kron(wignerD(l1, r), wignerD(l2, r)), wignerD(l3, r))
      const residual = sub(action, eye(n))
      constraint = add(constraint, matmul(swapaxes(residual, -1, -2), residual))
    }
    const vectors = eigh(constraint).eigenvectors as Value
    const c = reshape(sliceAxis(vectors, -1, 0, 1), shape)
    const flatC = reshape(c, [-1])
    const peak = toFlat(flatC).reduce((best, v) => (Math.abs(v) > Math.abs(best) + 1e-9 ? v : best), 0)
    out = mul(c, peak < 0 ? -1 : 1)
  }
  couplings.set(keyed, out)
  return out
}

/** One block of an {@link Irreps} list: `mul` copies of the degree-`l` irrep with the given parity. */
export interface IrrepBlock {
  readonly mul: number
  readonly l: number
  /** 1 for even (`e`), -1 for odd (`o`). */
  readonly parity: 1 | -1
}

/** A list of irreducible representations of O(3) with multiplicities, the layout of an equivariant feature vector. */
export interface Irreps {
  readonly blocks: readonly IrrepBlock[]
  /** The total number of components: the sum of mul (2 l + 1). */
  readonly dim: number
}

/**
 * Parse an irrep string such as `'8x0e + 8x1o + 4x2e'` (multiplicity x degree and parity, e for even and o for odd; the
 * multiplicity may be left out) into its blocks and total dimension. A feature vector of these irreps stores each block as
 * `mul` consecutive rows of `2 l + 1` components.
 *
 * @param spec - The string.
 * @returns The blocks and the dimension.
 * @throws OmaiError with code `value` for a malformed block.
 * @concept spherical-harmonics
 * @index function Parse an irrep string like '8x0e + 4x1o' into blocks and a dimension.
 * @example
 * ```ts
 * import { parseIrreps } from 'omai-engine/numerics/geometry'
 * const irreps = parseIrreps('8x0e + 8x1o + 4x2e')
 * irreps.dim // => 52
 * irreps.blocks[1] // => { mul: 8, l: 1, parity: -1 }
 * ```
 */
export function parseIrreps(spec: string): Irreps {
  const blocks: IrrepBlock[] = []
  for (const part of spec.split('+')) {
    const text = part.trim()
    if (text === '') continue
    const match = /^(?:(\d+)\s*x\s*)?(\d+)([eo])$/.exec(text)
    if (match === null) throw new OmaiError('value', `parseIrreps: cannot read the irrep '${text}'`)
    blocks.push({ mul: Number(match[1] ?? 1), l: Number(match[2]), parity: match[3] === 'e' ? 1 : -1 })
  }
  return { blocks, dim: blocks.reduce((total, b) => total + b.mul * (2 * b.l + 1), 0) }
}

/** The tensor product of two feature vectors of known irreps: the features and the irreps that describe them. */
export interface TensorProduct {
  readonly features: Value
  readonly irreps: Irreps
}

/**
 * The equivariant tensor product of two feature tensors `[..., dim]` laid out by irreps: for every pair of blocks and every
 * degree l3 between |l1 - l2| and l1 + l2 the outer product of the multiplicities coupled by the Clebsch-Gordan tensor, with
 * parity the product of the two. Rotating or reflecting both inputs rotates the output by the Wigner matrices of the
 * returned irreps. There are no learned weights: those are the caller's, applied to the multiplicity axis.
 *
 * @param x - The first features `[..., irrepsX.dim]`.
 * @param y - The second features `[..., irrepsY.dim]`, with the same leading axes.
 * @param irrepsX - The layout of `x`.
 * @param irrepsY - The layout of `y`.
 * @returns The coupled features and their irreps (one block per pair and degree, in order).
 * @throws OmaiError with code `shape` when a last axis does not match its irreps.
 * @concept spherical-harmonics
 * @index function Equivariant tensor product of two irrep feature vectors via Clebsch-Gordan.
 * @example
 * ```ts
 * import { parseIrreps, tensorProduct } from 'omai-engine/numerics/geometry'
 * import { tensor } from 'omai-engine/tensor'
 * const vectors = parseIrreps('1x1o')
 * const { irreps } = tensorProduct(tensor([1, 0, 0]), tensor([0, 1, 0]), vectors, vectors)
 * irreps.blocks.map((b) => `${b.l}${b.parity === 1 ? 'e' : 'o'}`) // => ['0e', '1e', '2e']
 * ```
 */
export function tensorProduct(x: TensorLike, y: TensorLike, irrepsX: Irreps, irrepsY: Irreps): TensorProduct {
  const a = fl(x)
  const b = fl(y)
  if (a.shape[a.shape.length - 1] !== irrepsX.dim || b.shape[b.shape.length - 1] !== irrepsY.dim)
    throw new OmaiError('shape', 'tensorProduct: the last axes must match the dimensions of their irreps')
  const lead = a.shape.slice(0, -1)
  const pieces: Value[] = []
  const blocks: IrrepBlock[] = []
  let at = 0
  for (const bx of irrepsX.blocks) {
    const sizeX = bx.mul * (2 * bx.l + 1)
    const px = reshape(sliceAxis(a, -1, at, at + sizeX), [-1, bx.mul, 2 * bx.l + 1])
    at += sizeX
    let bt = 0
    for (const by of irrepsY.blocks) {
      const sizeY = by.mul * (2 * by.l + 1)
      const py = reshape(sliceAxis(b, -1, bt, bt + sizeY), [-1, by.mul, 2 * by.l + 1])
      bt += sizeY
      for (let l3 = Math.abs(bx.l - by.l); l3 <= bx.l + by.l; l3++) {
        const coupled = einsum('bui,bvj,ijk->buvk', px, py, clebschGordan(bx.l, by.l, l3))
        pieces.push(reshape(coupled, [...lead, bx.mul * by.mul * (2 * l3 + 1)]))
        blocks.push({ mul: bx.mul * by.mul, l: l3, parity: (bx.parity * by.parity) as 1 | -1 })
      }
    }
  }
  const dim = blocks.reduce((total, k) => total + k.mul * (2 * k.l + 1), 0)
  return { features: concat(pieces, -1), irreps: { blocks, dim } }
}

/**
 * Apply a rotation (or a rotation with an inversion) to feature tensors laid out by irreps: each block's `2 l + 1` components
 * are multiplied by the Wigner matrix of its degree, and under an inversion also by its parity (`e` is unchanged, `o` changes sign).
 * It is the action that the equivariant layers commute with.
 *
 * @param features - `[..., irreps.dim]`.
 * @param irreps - The layout.
 * @param rotation - A rotation matrix `[3, 3]`.
 * @param options - `improper`: the transformation is the rotation followed by the inversion (so the parity of each block applies).
 * @returns The transformed features, the same shape.
 * @throws OmaiError with code `shape` when the last axis does not match the irreps.
 * @concept spherical-harmonics
 * @index function Rotate features laid out by irreducible representations.
 * @example
 * ```ts
 * import { parseIrreps, rotateIrreps } from 'omai-engine/numerics/geometry'
 * import { toFlat } from 'omai-engine/tensor'
 * // A vector (1o) turned a quarter turn about z, in the (y, z, x) order: x = 1 becomes y = 1; the inversion flips it.
 * const turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
 * toFlat(rotateIrreps([0, 0, 1], parseIrreps('1x1o'), turn)).map((v) => Math.round(v) + 0) // => [1, 0, 0]
 * toFlat(rotateIrreps([0, 0, 1], parseIrreps('1x1o'), turn, { improper: true })).map((v) => Math.round(v) + 0) // => [-1, 0, 0]
 * ```
 */
export function rotateIrreps(
  features: TensorLike,
  irreps: Irreps,
  rotation: TensorLike,
  options: { readonly improper?: boolean } = {},
): Value {
  const f = fl(features)
  if (f.shape[f.shape.length - 1] !== irreps.dim)
    throw new OmaiError('shape', 'rotateIrreps: the last axis must match the dimension of the irreps')
  const lead = f.shape.slice(0, -1)
  const pieces: Value[] = []
  let at = 0
  for (const b of irreps.blocks) {
    const width = b.mul * (2 * b.l + 1)
    const block = reshape(sliceAxis(f, -1, at, at + width), [-1, b.mul, 2 * b.l + 1])
    at += width
    const d = mul(wignerD(b.l, rotation), options.improper === true ? b.parity : 1)
    pieces.push(reshape(einsum('ij,buj->bui', d, block), [...lead, width]))
  }
  return concat(pieces, -1)
}
