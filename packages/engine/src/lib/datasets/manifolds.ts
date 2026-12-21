/**
 * Manifold-learning datasets with their intrinsic coordinates as latents: the Swiss roll (optionally with a hole) and
 * S-curve of scikit-learn, the severed sphere of its manifold comparison, and a torus. The embedding functions from
 * intrinsic coordinates are exported too.
 */

import {
  type DatasetGenerator,
  type GeneratorKnobs,
  type NoTruthFields,
  type RegressionData,
  type Truth,
  type TruthRecord,
  xy,
} from '../data/index.ts'
import { foldIn, type Key, normal, randint, uniform } from '../random/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import { asTensor, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { matrix, stamp, vector } from './_util.ts'

/**
 * The Swiss roll embedding of intrinsic coordinates: `(t cos t, height, t sin t)` (sklearn's make_swiss_roll).
 *
 * @param t - Positions along the roll.
 * @param height - Positions across it.
 * @returns The points `[n, 3]`.
 * @example
 * ```ts
 * import { swissRollEmbedding } from 'omai-engine/datasets'
 * swissRollEmbedding([Math.PI], [2]).data[1] // => 2
 * ```
 */
export function swissRollEmbedding(t: TensorLike, height: TensorLike): Tensor {
  const tt = toFlat(asTensor(t))
  const hh = toFlat(asTensor(height))
  return matrix(
    tt.flatMap((v, i) => [v * Math.cos(v), hh[i] ?? 0, v * Math.sin(v)]),
    tt.length,
    3,
  )
}

/**
 * The S-curve embedding of intrinsic coordinates: `(sin t, height, sign(t) (cos t - 1))` (sklearn's make_s_curve).
 *
 * @param t - Positions along the curve, in `[-3 pi / 2, 3 pi / 2]`.
 * @param height - Positions across it.
 * @returns The points `[n, 3]`.
 * @example
 * ```ts
 * import { sCurveEmbedding } from 'omai-engine/datasets'
 * Array.from(sCurveEmbedding([0], [1]).data) // => [0, 1, 0]
 * ```
 */
export function sCurveEmbedding(t: TensorLike, height: TensorLike): Tensor {
  const tt = toFlat(asTensor(t))
  const hh = toFlat(asTensor(height))
  return matrix(
    tt.flatMap((v, i) => [Math.sin(v), hh[i] ?? 0, Math.sign(v) * (Math.cos(v) - 1)]),
    tt.length,
    3,
  )
}

function manifoldData<N extends string, E extends TruthRecord = NoTruthFields>(
  name: string,
  description: string,
  knobs: GeneratorKnobs,
  k: Key,
  clean: Tensor,
  colour: readonly number[],
  coordinates: readonly (readonly number[])[],
  latentNames: readonly N[],
  extra: E = {} as E,
) {
  const noise = knobs['noise'] as number
  const [n = 0, d = 3] = clean.shape
  const z = normal(foldIn(k, 50), [n, d]).data
  const x = matrix(
    Float64Array.from(clean.data as ArrayLike<number>, (v, i) => v + noise * (z[i] ?? 0)),
    n,
    d,
  )
  const named: Record<string, Tensor> = {}
  for (const [j, nm] of latentNames.entries()) named[nm] = vector(coordinates.map((c) => c[j] ?? 0))
  const latents = {
    coordinates: matrix(coordinates.flat(), n, coordinates[0]?.length ?? 0),
    clean,
    ...(named as Record<N, Tensor>),
  }
  return {
    data: xy(x, vector(colour), {
      ...stamp(name, description, knobs),
      featureNames: ['x', 'y', 'z'].slice(0, d),
      targetNames: [latentNames[0] ?? 't'],
    }),
    truth: { latents, noiseScale: noise, extra: { intrinsicDimension: coordinates[0]?.length ?? 0, ...extra } },
  }
}

/** The roll seen end on: the x and z columns of its three-dimensional rows, the spiral without its height. */
function endOn(roll: Tensor): Tensor {
  const [n = 0] = roll.shape
  const flat = toFlat(roll)
  return matrix(
    Float64Array.from({ length: 2 * n }, (_, i) => flat[3 * Math.floor(i / 2) + (i % 2 === 0 ? 0 : 2)] ?? 0),
    n,
    2,
  )
}

const n = int(1, 100_000, { description: 'The number of rows.', default: 100, label: 'samples' })
const noise = real(0, 5, {
  description: 'The standard deviation of the Gaussian noise.',
  default: 0,
  label: 'noise standard deviation',
})

/** The truth of {@link swissRoll}. */
export type SwissRollTruth = Truth<
  {
    readonly coordinates: Tensor
    readonly clean: Tensor
    readonly t: Tensor
    readonly height: Tensor
  },
  {
    readonly intrinsicDimension: number
  }
>

/**
 * The Swiss roll (sklearn.datasets.make_swiss_roll), optionally with a hole: a rolled-up rectangle in 3-D with the
 * rectangle coordinates `t` (also the target, sklearn's colour) and `height` as `truth.latents`. With `dimension: 2` the rows are the
 * spiral seen end on (the x and z columns), the two-dimensional form of the roll.
 *
 * @index dataset The Swiss roll in 3-D (sklearn make_swiss_roll), optionally with a hole.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { swissRoll } from 'omai-engine/datasets'
 * generate(swissRoll, { knobs: { n: 10 } }).data.x.shape // => [10, 3]
 * generate(swissRoll, { knobs: { n: 10, dimension: 2 } }).data.x.shape // => [10, 2]
 * ```
 */
export const swissRoll: DatasetGenerator<RegressionData, SwissRollTruth> = {
  name: 'swissRoll',
  kind: 'regression',
  description: 'A rolled-up rectangle in three dimensions (sklearn make_swiss_roll), optionally with a hole.',
  knobs: dict({
    n,
    noise,
    hole: bool({
      description: 'Remove a rectangle from the middle of the sheet.',
      default: false,
      label: 'cut a hole',
    }),
    dimension: int(2, 3, {
      description: 'Rows in three dimensions, or the two-dimensional spiral the roll makes seen end on (its x and z).',
      default: 3,
      label: 'dimensions',
    }),
  }),
  generate: (k, knobs) => {
    const m = knobs['n'] as number
    let t: number[]
    let h: number[]
    if (knobs['hole'] === true) {
      const corners: [number, number][] = []
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) if (!(i === 1 && j === 1)) corners.push([Math.PI * (1.5 + i), j * 7])
      const which = randint(foldIn(k, 0), [m], 0, 8).data
      const u = uniform(foldIn(k, 1), [2, m]).data
      t = Array.from({ length: m }, (_, i) => (corners[which[i] ?? 0]?.[0] ?? 0) + (u[i] ?? 0) * Math.PI)
      h = Array.from({ length: m }, (_, i) => (corners[which[i] ?? 0]?.[1] ?? 0) + (u[m + i] ?? 0) * 7)
    } else {
      t = Array.from(uniform(foldIn(k, 0), [m]).data, (u) => 1.5 * Math.PI * (1 + 2 * u))
      h = Array.from(uniform(foldIn(k, 1), [m]).data, (u) => 21 * u)
    }
    return manifoldData(
      'swissRoll',
      swissRoll.description,
      knobs,
      k,
      knobs['dimension'] === 2 ? endOn(swissRollEmbedding(t, h)) : swissRollEmbedding(t, h),
      t,
      t.map((v, i) => [v, h[i] ?? 0]),
      ['t', 'height'],
    )
  },
}

/** The truth of {@link sCurve}. */
export type SCurveTruth = Truth<
  {
    readonly coordinates: Tensor
    readonly clean: Tensor
    readonly t: Tensor
    readonly height: Tensor
  },
  {
    readonly intrinsicDimension: number
  }
>

/**
 * The S-curve (sklearn.datasets.make_s_curve) with its intrinsic coordinates `t` (the target) and `height`.
 *
 * @index dataset S-curve manifold.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { sCurve } from 'omai-engine/datasets'
 * generate(sCurve).truth.extra?.['intrinsicDimension'] // => 2
 * ```
 */
export const sCurve: DatasetGenerator<RegressionData, SCurveTruth> = {
  name: 'sCurve',
  kind: 'regression',
  description: 'An S-shaped surface in three dimensions (sklearn make_s_curve).',
  knobs: dict({ n, noise }),
  generate: (k, knobs) => {
    const m = knobs['n'] as number
    const t = Array.from(uniform(foldIn(k, 0), [m]).data, (u) => 3 * Math.PI * (u - 0.5))
    const h = Array.from(uniform(foldIn(k, 1), [m]).data, (u) => 2 * u)
    return manifoldData(
      'sCurve',
      sCurve.description,
      knobs,
      k,
      sCurveEmbedding(t, h),
      t,
      t.map((v, i) => [v, h[i] ?? 0]),
      ['t', 'height'],
    )
  },
}

/** The truth of {@link severedSphere}. */
export type SeveredSphereTruth = Truth<
  {
    readonly coordinates: Tensor
    readonly clean: Tensor
    readonly phi: Tensor
    readonly theta: Tensor
  },
  {
    readonly intrinsicDimension: number
  }
>

/**
 * The severed sphere of scikit-learn's manifold-learning comparison: points on the unit sphere with the poles and a
 * slice removed, so it can be unrolled; latents are the polar angle `theta` and the azimuth `phi` (the target).
 * Rows are drawn until `n` survive the cuts.
 *
 * @index dataset Severed sphere manifold.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { severedSphere } from 'omai-engine/datasets'
 * generate(severedSphere, { knobs: { n: 50 } }).data.x.shape // => [50, 3]
 * ```
 */
export const severedSphere: DatasetGenerator<RegressionData, SeveredSphereTruth> = {
  name: 'severedSphere',
  kind: 'regression',
  description: 'The unit sphere without its poles and with a slice removed.',
  knobs: dict({ n, noise }),
  generate: (k, knobs) => {
    const m = knobs['n'] as number
    const phi: number[] = []
    const theta: number[] = []
    for (let round = 0; phi.length < m; round++) {
      const p = uniform(foldIn(k, 2 * round), [2 * m]).data
      const q = uniform(foldIn(k, 2 * round + 1), [2 * m]).data
      for (let i = 0; i < 2 * m && phi.length < m; i++) {
        const a = (p[i] ?? 0) * (2 * Math.PI - 0.55)
        const b = (q[i] ?? 0) * Math.PI
        if (b < Math.PI - Math.PI / 8 && b > Math.PI / 8) {
          phi.push(a)
          theta.push(b)
        }
      }
    }
    const clean = matrix(
      theta.flatMap((t, i) => [Math.sin(t) * Math.cos(phi[i] ?? 0), Math.sin(t) * Math.sin(phi[i] ?? 0), Math.cos(t)]),
      m,
      3,
    )
    return manifoldData(
      'severedSphere',
      severedSphere.description,
      knobs,
      k,
      clean,
      phi,
      phi.map((p, i) => [p, theta[i] ?? 0]),
      ['phi', 'theta'],
    )
  },
}

/** The truth of {@link torus}. */
export type TorusTruth = Truth<
  {
    readonly coordinates: Tensor
    readonly clean: Tensor
    readonly u: Tensor
    readonly v: Tensor
  },
  {
    readonly intrinsicDimension: number
    readonly majorRadius: number
    readonly minorRadius: number
  }
>

/**
 * A torus with major radius `R` and minor radius `r`: angles `u` (around the hole, the target) and `v` (around the
 * tube) uniform, `((R + r cos v) cos u, (R + r cos v) sin u, r sin v)`. The angles are `truth.latents`.
 *
 * @index dataset Torus manifold.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { torus } from 'omai-engine/datasets'
 * generate(torus, { knobs: { n: 20 } }).data.featureNames // => ['x', 'y', 'z']
 * ```
 */
export const torus: DatasetGenerator<RegressionData, TorusTruth> = {
  name: 'torus',
  kind: 'regression',
  description: 'Points on a torus with uniform angles.',
  knobs: dict({
    n,
    noise,
    majorRadius: real(0.1, 100, {
      description: 'The distance from the centre of the tube to the centre of the torus.',
      default: 2,
      label: 'R',
    }),
    minorRadius: real(0.01, 100, { description: 'The radius of the tube.', default: 0.5, label: 'r' }),
  }),
  generate: (k, knobs) => {
    const m = knobs['n'] as number
    const big = knobs['majorRadius'] as number
    const small = knobs['minorRadius'] as number
    const u = Array.from(uniform(foldIn(k, 0), [m]).data, (a) => 2 * Math.PI * a)
    const v = Array.from(uniform(foldIn(k, 1), [m]).data, (a) => 2 * Math.PI * a)
    const clean = matrix(
      u.flatMap((a, i) => {
        const b = v[i] ?? 0
        return [
          (big + small * Math.cos(b)) * Math.cos(a),
          (big + small * Math.cos(b)) * Math.sin(a),
          small * Math.sin(b),
        ]
      }),
      m,
      3,
    )
    return manifoldData(
      'torus',
      torus.description,
      knobs,
      k,
      clean,
      u,
      u.map((a, i) => [a, v[i] ?? 0]),
      ['u', 'v'],
      {
        majorRadius: big,
        minorRadius: small,
      },
    )
  },
}
