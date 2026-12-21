/**
 * Synthetic classification generators with exact class posteriors and Bayes errors: Gaussian blobs, moons and circles
 * (scikit-learn's `make_blobs`, `make_moons`, `make_circles`), XOR, spirals, a checkerboard, Gaussian quantiles and
 * Hastie's problem 10.2. The noise-free point sets behind the sklearn generators are exported too.
 */

import { largestRemainder, OmaiError } from '../base/index.ts'
import {
  type BareTruth,
  type ClassificationData,
  type DatasetGenerator,
  type Generated,
  type GeneratorKnobs,
  type NoTruthFields,
  type Truth,
  take,
  xyClasses,
} from '../data/index.ts'
import { multivariateNormal } from '../dists/index.ts'
import { cholesky, solveTriangular } from '../numerics/linalg/index.ts'
import { gammaincinv, ndtr } from '../numerics/special/index.ts'
import { categorical, foldIn, type Key, normal, permutation, uniform } from '../random/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  concat,
  div,
  expandDims,
  eye,
  floor,
  fromStorage,
  full,
  greater,
  item,
  log,
  logSoftmax,
  matmul,
  mean,
  mod,
  mul,
  oneHot,
  reshape,
  sliceAxis,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take as takeRows,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { isotropicLogDensities, mixtureTruth, monteCarloBayesError, withLazyBayesError } from './_mixtures.ts'
import { column, evenSplit, labels, matrix, stamp, vector } from './_util.ts'

/** Shuffle rows of a generated dataset (and its row-aligned latents) when asked. */
function finish<T extends Truth, R extends Readonly<Record<string, Tensor>> = NoTruthFields>(
  name: string,
  description: string,
  knobs: GeneratorKnobs,
  k: Key,
  x: Tensor,
  y: readonly number[],
  truth: T,
  latentRows: R = {} as R,
  classes?: readonly string[],
  bayes?: () => number,
): Generated<ClassificationData, T & Truth<R>> {
  const data = xyClasses(x, labels(y), {
    ...stamp(name, description, knobs),
    ...(classes === undefined ? {} : { classes }),
  })
  const shuffle = knobs['shuffle'] !== false
  const n = y.length
  const order = shuffle ? permutation(foldIn(k, 99), n) : undefined
  const rows = order === undefined ? data : take(data, order)
  const latents: Record<string, unknown> = { ...(truth.latents ?? {}) }
  for (const [key, v] of Object.entries(latentRows)) {
    latents[key] = order === undefined ? v : (takeRows(v, order, 0) as Tensor)
  }
  const clusters =
    truth.clusters === undefined
      ? undefined
      : order === undefined
        ? truth.clusters
        : labels(Array.from(order.data, (i) => truth.clusters?.data[i] ?? 0))
  const out = { ...truth, ...(clusters === undefined ? {} : { clusters }), latents } as T & Truth<R>
  return { data: rows, truth: bayes === undefined ? out : withLazyBayesError(out, bayes) }
}

const nKnob = int(2, 100_000, {
  description: 'The number of rows, split evenly between the centres.',
  default: 100,
  label: 'samples',
})
const shuffleKnob = bool({
  description: 'Shuffle the rows; otherwise they come grouped by blob.',
  default: true,
  label: 'shuffle rows',
})

// ---------------------------------------------------------------------------------------------------------------
// Blobs

/** Centres on a regular polygon of the given circumradius in the first two coordinates (the rest zero), the first at angle 0. */
function polygonCentres(k: number, radius: number, d: number): number[][] {
  return Array.from({ length: k }, (_, i) => {
    const t = (2 * Math.PI * i) / k
    return Array.from({ length: d }, (_, j) => (j === 0 ? radius * Math.cos(t) : j === 1 ? radius * Math.sin(t) : 0))
  })
}

/** Isotropic blobs at given centres with given counts and spreads, and the exact mixture truth. */
function blobsAt(
  name: string,
  description: string,
  knobs: GeneratorKnobs,
  k: Key,
  means: readonly (readonly number[])[],
  counts: readonly number[],
  sds: readonly number[],
) {
  const c = means.length
  const d = means[0]?.length ?? 0
  const n = counts.reduce((a, b) => a + b, 0)
  const y = counts.flatMap((m, ci) => Array.from({ length: m }, () => ci))
  const rows = labels(y)
  const sameSd = sds.every((s) => s === sds[0])
  const sigma = sameSd ? (sds[0] ?? 1) : sds
  const z = normal(foldIn(k, 1), [n, d])
  const spread = reshape(takeRows(tensor(sds as number[]), rows, 0), [n, 1])
  const x = add(takeRows(tensor(means as number[][]), rows, 0), mul(spread, z)) as Tensor
  const model = {
    logDensities: isotropicLogDensities(means, sigma),
    isotropic: { means, sigma },
    classOf: means.map((_, i) => i),
    logWeights: counts.map((m) => Math.log(m / n)),
    nClasses: c,
  }
  const exact = mixtureTruth(model)
  const draw = (key: Key, m: number): Value => {
    const cls = Array.from(uniform(foldIn(key, 0), [m]).data, (u) => {
      let acc = 0
      for (const [ci, cnt] of counts.entries()) {
        acc += cnt / n
        if (u < acc) return ci
      }
      return c - 1
    })
    const at = labels(cls)
    const e = normal(foldIn(key, 1), [m, d])
    return add(
      takeRows(tensor(means as number[][]), at, 0),
      mul(reshape(takeRows(tensor(sds as number[]), at, 0), [m, 1]), e),
    )
  }
  const truth = {
    ...exact,
    clusters: rows,
    latents: { centers: means.map((r) => [...r]) },
    extra: { priors: counts.map((m) => m / n), stds: [...sds] },
  } satisfies Truth
  return finish(name, description, knobs, k, x, y, truth, {}, undefined, () =>
    monteCarloBayesError(exact.posterior, draw, foldIn(k, 2), c),
  )
}

/** Options of {@link makeBlobs}. */
export interface BlobsOptions {
  /** The number of rows (default 100), split evenly between the centres; `counts` overrides it. */
  readonly n?: number
  /** The number of centres (default 3), or their rows `[k, d]`. */
  readonly centers?: number | TensorLike
  /** The rows of each centre (scikit-learn's `n_samples` given as a list). */
  readonly counts?: readonly number[]
  /** The standard deviation of every blob along each axis, or one per centre (default 1). */
  readonly sd?: number | readonly number[]
  /** The number of features when `centers` is a count (default 2). */
  readonly nFeatures?: number
  /**
   * Where counted centres go: `box` (default) uniform in `[-boxSize, boxSize]` along each axis; `polygon` on a
   * regular polygon about the origin in the first two coordinates, the first on the positive x axis.
   */
  readonly layout?: 'box' | 'polygon'
  /** The half-width of the box (default 10). */
  readonly boxSize?: number
  /** For `polygon`: the distance between neighbouring centres in units of the mean standard deviation (default 4). */
  readonly separation?: number
  /** Shuffle the rows (default true); otherwise they come grouped by centre. */
  readonly shuffle?: boolean
}

/**
 * Isotropic Gaussian blobs (sklearn.datasets.make_blobs): centres given as rows, drawn uniformly in a box or placed on a
 * regular polygon; rows split evenly or given per centre; one standard deviation or one per centre. The truth has the
 * exact class posterior of the mixture (priors from the counts), its log density, the centres
 * (`truth.latents.centers`), the priors and standard deviations (`truth.extra`), and a Monte Carlo Bayes error
 * computed on first access.
 *
 * @param key - The random key.
 * @param options - Centres, counts, spreads and layout.
 * @returns The data and its truth.
 * @throws OmaiError with code `value` for counts or standard deviations that do not match the centres.
 * @index dataset Gaussian blobs at given centres, counts and spreads (make_blobs).
 * @example
 * ```ts
 * import { makeBlobs } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const { data, truth } = makeBlobs(key(0), { centers: [[0, 0], [3, 0]], counts: [30, 10], sd: [0.5, 1] })
 * data.x.shape // => [40, 2]
 * truth.extra?.['priors'] // => [0.75, 0.25]
 * const square = makeBlobs(key(0), { centers: 4, layout: 'polygon', separation: 2, sd: 0.5 })
 * const corners = square.truth.latents?.['centers'] as number[][]
 * corners[0] // => [0.7071067811865476, 0]
 * ```
 */
export function makeBlobs(key: Key, options: BlobsOptions = {}): Generated<ClassificationData> {
  const given = options.centers ?? 3
  const box = options.boxSize ?? 10
  let means: number[][]
  if (typeof given === 'number') {
    const c = given
    const d = options.nFeatures ?? 2
    const sdMean =
      typeof options.sd === 'object'
        ? options.sd.reduce((a, b) => a + b, 0) / Math.max(1, options.sd.length)
        : (options.sd ?? 1)
    if (options.layout === 'polygon') {
      const gap = (options.separation ?? 4) * sdMean
      means = polygonCentres(c, c < 2 ? 0 : gap / (2 * Math.sin(Math.PI / c)), Math.max(d, 2))
    } else {
      const centres = uniform(foldIn(key, 0), [c, d], { low: -box, high: box }).data
      means = Array.from({ length: c }, (_, i) => Array.from(centres.slice(i * d, (i + 1) * d)))
    }
  } else {
    const t = asTensor(given)
    if (t.shape.length !== 2) throw new OmaiError('value', 'makeBlobs: centers must be a count or rows [k, d]')
    const flat = toFlat(t)
    const d = t.shape[1] ?? 0
    means = Array.from({ length: t.shape[0] ?? 0 }, (_, i) => flat.slice(i * d, (i + 1) * d))
  }
  const c = means.length
  const counts = options.counts === undefined ? evenSplit(options.n ?? 100, c) : [...options.counts]
  if (counts.length !== c) throw new OmaiError('value', `makeBlobs: ${counts.length} counts for ${c} centres`)
  const sd = options.sd ?? 1
  const sds = typeof sd === 'number' ? means.map(() => sd) : [...sd]
  if (sds.length !== c) throw new OmaiError('value', `makeBlobs: ${sds.length} standard deviations for ${c} centres`)
  const knobs: GeneratorKnobs = { n: counts.reduce((a, b) => a + b, 0), centers: c, shuffle: options.shuffle !== false }
  return blobsAt('blobs', blobs.description, knobs, key, means, counts, sds)
}

/** The truth of {@link blobs}. */
export type BlobsTruth = Truth<
  {
    readonly centers: number[][]
  },
  {
    readonly priors: number[]
    readonly stds: number[]
  }
>

/**
 * Isotropic Gaussian blobs (sklearn.datasets.make_blobs): centres uniform in a box or on a regular polygon, an even
 * split of rows between centres, and the exact class posterior of the mixture (with priors from the split), its log
 * density and a Monte Carlo Bayes error. The centres are in `truth.latents.centers`. {@link makeBlobs} takes the
 * centres as rows, counts per centre and one spread per centre.
 *
 * @index dataset Isotropic Gaussian blobs with the exact class posterior.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { blobs } from 'omai-engine/datasets'
 * generate(blobs, { knobs: { n: 30, centers: 3 } }).data.classes // => ['0', '1', '2']
 * ```
 */
export const blobs: DatasetGenerator<ClassificationData, BlobsTruth> = {
  name: 'blobs',
  kind: 'classification',
  description: 'Isotropic Gaussian blobs with centres uniform in a box (sklearn make_blobs).',
  knobs: dict({
    n: nKnob,
    nFeatures: int(1, 100, { description: 'The number of features (dimensions).', default: 2, label: 'features' }),
    centers: int(1, 1000, { description: 'The number of Gaussian blobs.', default: 3, label: 'centres' }),
    clusterStd: real(0.01, 20, {
      description: 'The standard deviation of each blob along each axis.',
      default: 1,
      label: 'cluster standard deviation',
    }),
    layout: choice(['box', 'polygon'], {
      description: 'Centres uniform in a box, or on a regular polygon about the origin.',
      default: 'box',
      label: 'centre layout',
    }),
    boxSize: real(0.1, 100, {
      description: 'Centres are drawn uniformly in [-boxSize, boxSize] along each axis.',
      default: 10,
      label: 'centre box half-width',
    }),
    separation: real(0.1, 100, {
      description: 'For the polygon: the distance between neighbouring centres, in standard deviations.',
      default: 4,
      label: 'polygon separation',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const c = knobs['centers'] as number
    const d = knobs['nFeatures'] as number
    const sd = knobs['clusterStd'] as number
    const box = knobs['boxSize'] as number
    let means: number[][]
    if (knobs['layout'] === 'polygon') {
      const gap = (knobs['separation'] as number) * sd
      means = polygonCentres(c, c < 2 ? 0 : gap / (2 * Math.sin(Math.PI / c)), Math.max(d, 2))
    } else {
      const centres = uniform(foldIn(k, 0), [c, d], { low: -box, high: box }).data
      means = Array.from({ length: c }, (_, i) => Array.from(centres.slice(i * d, (i + 1) * d)))
    }
    const counts = evenSplit(knobs['n'] as number, c)
    return blobsAt(
      'blobs',
      blobs.description,
      knobs,
      k,
      means,
      counts,
      counts.map(() => sd),
    )
  },
}

/** The truth of {@link gaussianRing}. */
export type GaussianRingTruth = Truth<
  {
    readonly centers: number[][]
  },
  {
    readonly priors: number[]
    readonly stds: number[]
  }
>

/**
 * Isotropic Gaussian modes evenly spaced on a circle (the mode-coverage test of generative models, eight modes by
 * default): the blobs of {@link makeBlobs} on a regular polygon given by its radius. The centres are in
 * `truth.latents.centers` and the class of each row is its mode, with the exact mixture posterior.
 *
 * @index dataset Gaussian modes on a circle, labelled by mode, with their centres.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { gaussianRing } from 'omai-engine/datasets'
 * const ring = generate(gaussianRing, { knobs: { n: 40, modes: 4, radius: 1 } })
 * const centres = ring.truth.latents?.['centers'] as number[][]
 * centres[0] // => [1, 0]
 * ```
 */
export const gaussianRing: DatasetGenerator<ClassificationData, GaussianRingTruth> = {
  name: 'gaussianRing',
  kind: 'classification',
  description: 'Isotropic Gaussian modes evenly spaced on a circle, labelled by mode.',
  knobs: dict({
    n: nKnob,
    modes: int(1, 1000, { description: 'The number of modes on the circle.', default: 8, label: 'modes' }),
    radius: real(0, 1000, { description: 'The radius of the circle of modes.', default: 2, label: 'radius' }),
    sd: real(0.001, 100, {
      description: 'The standard deviation of each mode along each axis.',
      default: 0.05,
      label: 'mode standard deviation',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const c = knobs['modes'] as number
    const counts = evenSplit(knobs['n'] as number, c)
    const sd = knobs['sd'] as number
    const means = polygonCentres(c, knobs['radius'] as number, 2)
    return blobsAt(
      'gaussianRing',
      gaussianRing.description,
      knobs,
      k,
      means,
      counts,
      counts.map(() => sd),
    )
  },
}

// ---------------------------------------------------------------------------------------------------------------
// Moons and circles: points at evenly spaced angles plus Gaussian noise, so the posterior is an exact mixture.

/**
 * The noise-free moons of sklearn.datasets.make_moons (unshuffled): `n // 2` points on the upper arc (class 0) and the
 * rest on the shifted lower arc (class 1).
 *
 * @param n - The number of points.
 * @returns The points `[n, 2]` and their classes.
 * @example
 * ```ts
 * import { moonPoints } from 'omai-engine/datasets'
 * moonPoints(4).y // => [0, 0, 1, 1]
 * ```
 */
export function moonPoints(n: number): { readonly x: Tensor; readonly y: number[]; readonly angle: number[] } {
  const nOut = Math.floor(n / 2)
  const nIn = n - nOut
  const x = new Float64Array(2 * n)
  const y: number[] = []
  const angle: number[] = []
  const at = (m: number, i: number) => (m === 1 ? 0 : (Math.PI * i) / (m - 1))
  for (let i = 0; i < nOut; i++) {
    const t = at(nOut, i)
    x[2 * i] = Math.cos(t)
    x[2 * i + 1] = Math.sin(t)
    y.push(0)
    angle.push(t)
  }
  for (let i = 0; i < nIn; i++) {
    const t = at(nIn, i)
    x[2 * (nOut + i)] = 1 - Math.cos(t)
    x[2 * (nOut + i) + 1] = 1 - Math.sin(t) - 0.5
    y.push(1)
    angle.push(t)
  }
  return { x: matrix(x, n, 2), y, angle }
}

/**
 * The noise-free circles of sklearn.datasets.make_circles (unshuffled): `n // 2` points on the unit circle (class 0)
 * and the rest on a circle of radius `factor` (class 1), at evenly spaced angles.
 *
 * @param n - The number of points.
 * @param factor - The inner radius (default 0.8).
 * @returns The points `[n, 2]` and their classes.
 * @example
 * ```ts
 * import { circlePoints } from 'omai-engine/datasets'
 * circlePoints(4, 0.5).y // => [0, 0, 1, 1]
 * ```
 */
export function circlePoints(
  n: number,
  factor = 0.8,
): { readonly x: Tensor; readonly y: number[]; readonly angle: number[] } {
  const nOut = Math.floor(n / 2)
  const nIn = n - nOut
  const x = new Float64Array(2 * n)
  const y: number[] = []
  const angle: number[] = []
  for (let i = 0; i < nOut; i++) {
    const t = (2 * Math.PI * i) / nOut
    x[2 * i] = Math.cos(t)
    x[2 * i + 1] = Math.sin(t)
    y.push(0)
    angle.push(t)
  }
  for (let i = 0; i < nIn; i++) {
    const t = (2 * Math.PI * i) / nIn
    x[2 * (nOut + i)] = factor * Math.cos(t)
    x[2 * (nOut + i) + 1] = factor * Math.sin(t)
    y.push(1)
    angle.push(t)
  }
  return { x: matrix(x, n, 2), y, angle }
}

/** Data and truth for points at fixed positions plus isotropic noise. */
function noisyPoints(
  name: string,
  description: string,
  knobs: GeneratorKnobs,
  k: Key,
  base: { readonly x: Tensor; readonly y: number[]; readonly angle: number[] },
) {
  const noise = knobs['noise'] as number
  const n = base.y.length
  const sigma = Math.max(noise, 1e-3)
  const means = Array.from({ length: n }, (_, i) => [base.x.data[2 * i] ?? 0, base.x.data[2 * i + 1] ?? 0])
  const model = {
    logDensities: isotropicLogDensities(means, sigma),
    isotropic: { means, sigma },
    classOf: base.y,
    logWeights: base.y.map(() => -Math.log(n)),
    nClasses: 2,
  }
  const exact = mixtureTruth(model)
  const z = normal(foldIn(k, 0), [n, 2]).data
  const x = matrix(
    Float64Array.from(base.x.data, (v, i) => v + noise * (z[i] ?? 0)),
    n,
    2,
  )
  const draw = (key: Key, m: number): Value => {
    const pick = Array.from(uniform(foldIn(key, 0), [m]).data, (u) => Math.min(n - 1, Math.floor(u * n)))
    const e = normal(foldIn(key, 1), [m, 2]).data
    return matrix(
      Float64Array.from(e, (v, i) => (means[pick[Math.floor(i / 2)] ?? 0]?.[i % 2] ?? 0) + noise * v),
      m,
      2,
    )
  }
  const truth = {
    ...exact,
    noiseScale: noise,
  } satisfies Truth
  return finish(
    name,
    description,
    knobs,
    k,
    x,
    base.y,
    truth,
    { angle: fromStorage(Float64Array.from(base.angle), [n], 'float64') },
    undefined,
    () => (noise === 0 ? 0 : monteCarloBayesError(exact.posterior, draw, foldIn(k, 1), n)),
  )
}

/** The truth of {@link moons}. */
export type MoonsTruth = Truth<
  {
    readonly angle: Tensor
  },
  NoTruthFields
>

/**
 * Two interleaving half circles (sklearn.datasets.make_moons): points at evenly spaced angles on each arc plus
 * Gaussian noise, so the class posterior is an exact mixture over the arc points. With `spacing: 'random'` the angles
 * are uniform on each arc and the posterior integrates them out (400-point midpoint rule). The angle of each point is
 * `truth.latents.angle`.
 *
 * @index dataset Two interleaving half circles.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { moons } from 'omai-engine/datasets'
 * generate(moons, { knobs: { n: 50, noise: 0.1 } }).data.x.shape // => [50, 2]
 * ```
 */
export const moons: DatasetGenerator<ClassificationData, MoonsTruth> = {
  name: 'moons',
  kind: 'classification',
  description: 'Two interleaving half circles with Gaussian noise (sklearn make_moons).',
  knobs: dict({
    n: nKnob,
    noise: real(0, 2, {
      description: 'The standard deviation of the Gaussian noise added to the points.',
      default: 0.1,
      label: 'noise standard deviation',
    }),
    spacing: choice(['even', 'random'], {
      description: 'Points at evenly spaced angles along each arc (scikit-learn), or at uniform random angles.',
      default: 'even',
      label: 'spacing along the arcs',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) =>
    knobs['spacing'] === 'random'
      ? randomMoons(k, knobs)
      : noisyPoints('moons', moons.description, knobs, k, moonPoints(knobs['n'] as number)),
}

/** The point of moon `cls` (0 upper, 1 lower) at angle `t` in [0, pi]. */
function moonAt(cls: number, t: number): [number, number] {
  return cls === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 1 - Math.sin(t) - 0.5]
}

/**
 * Moons at uniform random angles: the class posterior integrates the angle out by the midpoint rule with 400 points
 * per arc, so it is exact to quadrature accuracy.
 */
function randomMoons(k: Key, knobs: GeneratorKnobs) {
  const n = knobs['n'] as number
  const noise = knobs['noise'] as number
  const counts = [Math.floor(n / 2), n - Math.floor(n / 2)]
  const y = counts.flatMap((m, c) => Array.from({ length: m }, () => c))
  const angle = uniform(foldIn(k, 2), [n], { low: 0, high: Math.PI }).data
  const base = matrix(
    y.flatMap((c, i) => moonAt(c, angle[i] ?? 0)),
    n,
    2,
  )
  const x = add(base, mul(normal(foldIn(k, 0), [n, 2]), noise)) as Tensor
  const grid = 400
  const sigma = Math.max(noise, 1e-3)
  const means = [0, 1].flatMap((c) => Array.from({ length: grid }, (_, g) => moonAt(c, (Math.PI * (g + 0.5)) / grid)))
  const classOf = means.map((_, j) => (j < grid ? 0 : 1))
  const exact = mixtureTruth({
    logDensities: isotropicLogDensities(means, sigma),
    isotropic: { means, sigma },
    classOf,
    logWeights: classOf.map((c) => Math.log((counts[c] ?? 0) / n / grid)),
    nClasses: 2,
  })
  const draw = (key: Key, m: number): Value => {
    const u = uniform(foldIn(key, 0), [m]).data
    const t = uniform(foldIn(key, 1), [m], { low: 0, high: Math.PI }).data
    const points = matrix(
      Array.from(u).flatMap((v, i) => moonAt(v < (counts[0] ?? 0) / n ? 0 : 1, t[i] ?? 0)),
      m,
      2,
    )
    return add(points, mul(normal(foldIn(key, 2), [m, 2]), noise))
  }
  return finish(
    'moons',
    moons.description,
    knobs,
    k,
    x,
    y,
    { ...exact, noiseScale: noise },
    { angle: vector(angle) },
    undefined,
    () => (noise === 0 ? 0 : monteCarloBayesError(exact.posterior, draw, foldIn(k, 1), means.length)),
  )
}

/** The truth of {@link circles}. */
export type CirclesTruth = Truth<
  {
    readonly angle: Tensor<'float64'>
  },
  NoTruthFields
>

/**
 * A large circle containing a smaller one (sklearn.datasets.make_circles), with the exact mixture posterior.
 *
 * @index dataset A large circle containing a smaller one.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { circles } from 'omai-engine/datasets'
 * generate(circles, { knobs: { n: 40, factor: 0.5 } }).data.classes // => ['0', '1']
 * ```
 */
export const circles: DatasetGenerator<ClassificationData, CirclesTruth> = {
  name: 'circles',
  kind: 'classification',
  description: 'A large circle containing a smaller circle, with Gaussian noise (sklearn make_circles).',
  knobs: dict({
    n: nKnob,
    noise: real(0, 2, {
      description: 'The standard deviation of the Gaussian noise added to the points.',
      default: 0.05,
      label: 'noise standard deviation',
    }),
    factor: real(0, 0.999, {
      description: 'The radius of the inner circle relative to the outer (1).',
      default: 0.8,
      label: 'inner radius',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) =>
    noisyPoints(
      'circles',
      circles.description,
      knobs,
      k,
      circlePoints(knobs['n'] as number, knobs['factor'] as number),
    ),
}

// ---------------------------------------------------------------------------------------------------------------
// XOR, spirals, checkerboards

/**
 * The XOR problem: four Gaussian blobs at `(±s, ±s)`, labelled by whether the signs of the two coordinates differ,
 * with the exact posterior and Bayes error (each coordinate's sign is misjudged with probability `Φ(-s / σ)`).
 *
 * @index dataset The XOR problem as four Gaussian blobs.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { xor } from 'omai-engine/datasets'
 * generate(xor, { knobs: { separation: 1, noise: 0.5 } }).truth.bayesError // => 0.0445
 * ```
 */
export const xor: DatasetGenerator<ClassificationData, BareTruth> = {
  name: 'xor',
  kind: 'classification',
  description: 'Four Gaussian blobs at the corners of a square, labelled exclusive-or.',
  knobs: dict({
    n: nKnob,
    separation: real(0.1, 10, {
      description: 'The distance of each blob’s centre from the origin along each axis.',
      default: 1,
      label: 'corner distance',
    }),
    noise: real(0.01, 5, {
      description: 'The standard deviation of each blob.',
      default: 0.3,
      label: 'blob standard deviation',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const s = knobs['separation'] as number
    const sd = knobs['noise'] as number
    const corners = [
      [s, s],
      [-s, -s],
      [s, -s],
      [-s, s],
    ]
    const cls = [0, 0, 1, 1]
    const counts = evenSplit(n, 4)
    const z = normal(foldIn(k, 0), [n, 2]).data
    const x = new Float64Array(2 * n)
    const y: number[] = []
    let r = 0
    for (const [c, m] of counts.entries()) {
      for (let i = 0; i < m; i++, r++) {
        x[2 * r] = (corners[c]?.[0] ?? 0) + sd * (z[2 * r] ?? 0)
        x[2 * r + 1] = (corners[c]?.[1] ?? 0) + sd * (z[2 * r + 1] ?? 0)
        y.push(cls[c] ?? 0)
      }
    }
    const exact = mixtureTruth({
      logDensities: isotropicLogDensities(corners, sd),
      classOf: cls,
      logWeights: counts.map((m) => Math.log(m / n)),
      nClasses: 2,
    })
    // An error happens when exactly one coordinate's sign is wrong (the posterior is symmetric).
    const q = item(ndtr(-s / sd))
    const truth = { ...exact, bayesError: Math.round(2 * q * (1 - q) * 1e4) / 1e4, clusters: labels(y) } satisfies Truth
    return finish('xor', xor.description, knobs, k, matrix(x, n, 2), y, truth)
  },
}

/** The truth of {@link spirals}. */
export type SpiralsTruth = Truth<
  {
    readonly t: Tensor<'float64'>
  },
  NoTruthFields
>

/**
 * Interleaved spiral arms (the "two spirals" benchmark, generalised to several arms): position `t` uniform on [0, 1],
 * radius `t`, angle `2π (turns t + arm / arms)`, plus Gaussian noise. The posterior integrates over `t` by a
 * 400-point quadrature along each arm, so it is exact to quadrature accuracy; `truth.latents.t` holds the positions.
 *
 * @index dataset Interleaved spiral arms.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { spirals } from 'omai-engine/datasets'
 * generate(spirals, { knobs: { n: 60, arms: 3 } }).data.classes // => ['0', '1', '2']
 * ```
 */
export const spirals: DatasetGenerator<ClassificationData, SpiralsTruth> = {
  name: 'spirals',
  kind: 'classification',
  description: 'Interleaved spiral arms with Gaussian noise.',
  knobs: dict({
    n: nKnob,
    arms: int(2, 10, { label: 'arms', description: 'The number of spiral arms (one class each).', default: 2 }),
    turns: real(0.25, 5, { description: 'How many turns each arm makes.', default: 1.5, label: 'turns per arm' }),
    noise: real(0.005, 1, {
      description: 'The standard deviation of the Gaussian noise added to the points.',
      default: 0.05,
      label: 'noise standard deviation',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const arms = knobs['arms'] as number
    const turns = knobs['turns'] as number
    const sd = knobs['noise'] as number
    const at = (t: number, a: number): [number, number] => {
      const th = 2 * Math.PI * (turns * t + a / arms)
      return [t * Math.cos(th), t * Math.sin(th)]
    }
    const counts = evenSplit(n, arms)
    const tt = uniform(foldIn(k, 0), [n]).data
    const z = normal(foldIn(k, 1), [n, 2]).data
    const x = new Float64Array(2 * n)
    const y: number[] = []
    let r = 0
    for (const [a, m] of counts.entries()) {
      for (let i = 0; i < m; i++, r++) {
        const [px, py] = at(tt[r] ?? 0, a)
        x[2 * r] = px + sd * (z[2 * r] ?? 0)
        x[2 * r + 1] = py + sd * (z[2 * r + 1] ?? 0)
        y.push(a)
      }
    }
    const grid = 400
    const means: number[][] = []
    const classOf: number[] = []
    const logWeights: number[] = []
    for (const [a, m] of counts.entries()) {
      for (let g = 0; g < grid; g++) {
        means.push(at((g + 0.5) / grid, a))
        classOf.push(a)
        logWeights.push(Math.log(m / n / grid))
      }
    }
    const exact = mixtureTruth({
      logDensities: isotropicLogDensities(means, sd),
      isotropic: { means, sigma: sd },
      classOf,
      logWeights,
      nClasses: arms,
    })
    const draw = (key: Key, m: number): Value => {
      const arm = Array.from(uniform(foldIn(key, 0), [m]).data, (u) => Math.min(arms - 1, Math.floor(u * arms)))
      const t = uniform(foldIn(key, 1), [m]).data
      const e = normal(foldIn(key, 2), [m, 2]).data
      const out = new Float64Array(2 * m)
      for (let i = 0; i < m; i++) {
        const [px, py] = at(t[i] ?? 0, arm[i] ?? 0)
        out[2 * i] = px + sd * (e[2 * i] ?? 0)
        out[2 * i + 1] = py + sd * (e[2 * i + 1] ?? 0)
      }
      return matrix(out, m, 2)
    }
    const truth = {
      ...exact,
      noiseScale: sd,
    } satisfies Truth
    return finish(
      'spirals',
      spirals.description,
      knobs,
      k,
      matrix(x, n, 2),
      y,
      truth,
      { t: fromStorage(Float64Array.from(tt), [n], 'float64') },
      undefined,
      () => monteCarloBayesError(exact.posterior, draw, foldIn(k, 2), means.length),
    )
  },
}

/** The truth of {@link pinwheel}. */
export type PinwheelTruth = Truth<
  {
    readonly radius: Tensor
  },
  NoTruthFields
>

/**
 * A labelled pinwheel: `arms` curved arms, one class each. A point of arm `j` has radius `r` uniform on [0.4, 2.4) and
 * angle `2π j / arms + twist r`, plus isotropic Gaussian noise. The posterior integrates the radius out by a 400-point
 * midpoint rule along each arm, so it is exact to quadrature accuracy; `truth.latents.radius` holds the radii.
 * (`pinwheelDensity` is the unlabelled density of Johnson et al. 2016, a different shape.)
 *
 * @index dataset Pinwheel arms labelled by arm, with the exact posterior.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { pinwheel } from 'omai-engine/datasets'
 * generate(pinwheel, { knobs: { n: 50, arms: 5 } }).data.classes.length // => 5
 * ```
 */
export const pinwheel: DatasetGenerator<ClassificationData, PinwheelTruth> = {
  name: 'pinwheel',
  kind: 'classification',
  description: 'Curved arms of a pinwheel, one class each, with Gaussian noise.',
  knobs: dict({
    n: nKnob,
    arms: int(2, 20, { label: 'arms', description: 'The number of arms (one class each).', default: 5 }),
    twist: real(0, 10, {
      description: 'How far an arm turns per unit of radius, in radians.',
      default: 1,
      label: 'twist',
    }),
    noise: real(0.005, 2, {
      description: 'The standard deviation of the Gaussian noise added to the points.',
      default: 0.1,
      label: 'noise standard deviation',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const arms = knobs['arms'] as number
    const twist = knobs['twist'] as number
    const sd = knobs['noise'] as number
    const at = (r: number, a: number): [number, number] => {
      const th = (2 * Math.PI * a) / arms + twist * r
      return [r * Math.cos(th), r * Math.sin(th)]
    }
    const counts = evenSplit(n, arms)
    const y = counts.flatMap((m, a) => Array.from({ length: m }, () => a))
    const radius = uniform(foldIn(k, 0), [n], { low: 0.4, high: 2.4 }).data
    const base = matrix(
      y.flatMap((a, i) => at(radius[i] ?? 0, a)),
      n,
      2,
    )
    const x = add(base, mul(normal(foldIn(k, 1), [n, 2]), sd)) as Tensor
    const grid = 400
    const means = counts.flatMap((_, a) => Array.from({ length: grid }, (_, g) => at(0.4 + (2 * (g + 0.5)) / grid, a)))
    const classOf = means.map((_, j) => Math.floor(j / grid))
    const exact = mixtureTruth({
      logDensities: isotropicLogDensities(means, sd),
      isotropic: { means, sigma: sd },
      classOf,
      logWeights: classOf.map((a) => Math.log((counts[a] ?? 0) / n / grid)),
      nClasses: arms,
    })
    const draw = (key: Key, m: number): Value => {
      const arm = Array.from(uniform(foldIn(key, 0), [m]).data, (u) => Math.min(arms - 1, Math.floor(u * arms)))
      const r = uniform(foldIn(key, 1), [m], { low: 0.4, high: 2.4 }).data
      const points = matrix(
        arm.flatMap((a, i) => at(r[i] ?? 0, a)),
        m,
        2,
      )
      return add(points, mul(normal(foldIn(key, 2), [m, 2]), sd))
    }
    return finish(
      'pinwheel',
      pinwheel.description,
      knobs,
      k,
      x,
      y,
      { ...exact, noiseScale: sd },
      { radius: vector(radius) },
      undefined,
      () => monteCarloBayesError(exact.posterior, draw, foldIn(k, 2), means.length),
    )
  },
}

/** The truth of {@link checkerboard}. */
export type CheckerboardTruth = Truth<
  NoTruthFields,
  {
    readonly cells: number
    readonly score: (v: Value) => Value
  }
>

/**
 * A checkerboard: features uniform on `[0, cells)^2`, the class the parity of the cell, and labels flipped with
 * probability `labelNoise`, so the Bayes error is exactly `min(labelNoise, 1 - labelNoise)`. The truth has the posterior
 * and the Bayes log-odds of class 1 (`truth.extra.score`).
 *
 * @index dataset Checkerboard classification data.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { checkerboard } from 'omai-engine/datasets'
 * generate(checkerboard, { knobs: { labelNoise: 0.1 } }).truth.bayesError // => 0.1
 * ```
 */
export const checkerboard: DatasetGenerator<ClassificationData, CheckerboardTruth> = {
  name: 'checkerboard',
  kind: 'classification',
  description: 'Uniform points on a checkerboard, labelled by the colour of their cell.',
  knobs: dict({
    n: nKnob,
    cells: int(1, 20, { description: 'The number of cells along each side.', default: 4, label: 'cells per side' }),
    labelNoise: real(0, 1, {
      description: 'The probability that each label is flipped.',
      default: 0,
      label: 'label flip probability',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const cells = knobs['cells'] as number
    const flip = knobs['labelNoise'] as number
    const x = uniform(foldIn(k, 0), [n, 2], { low: 0, high: cells })
    const u = uniform(foldIn(k, 1), [n]).data
    const y = Array.from({ length: n }, (_, i) => {
      const c = (Math.floor(x.data[2 * i] ?? 0) + Math.floor(x.data[2 * i + 1] ?? 0)) % 2
      return (u[i] ?? 1) < flip ? 1 - c : c
    })
    const posterior = (v: Value): Value => {
      const parity = mod(add(floor(column(v, 0)), floor(column(v, 1))), 2)
      const p1 = add(mul(parity, 1 - 2 * flip), flip)
      return stack([sub(1, p1), p1], 1)
    }
    // The Bayes log-odds of class 1: +-log((1 - flip) / flip) by the parity of the cell.
    const score = (v: Value): Value => {
      const p1 = column(posterior(v), 1)
      return sub(log(p1), log(sub(1, p1)))
    }
    const truth = { posterior, bayesError: Math.min(flip, 1 - flip), extra: { cells, score } } satisfies Truth
    return finish('checkerboard', checkerboard.description, { ...knobs, shuffle: false }, k, x, y, truth)
  },
}

/**
 * Class labels of sklearn.datasets.make_gaussian_quantiles for given rows: rows sorted by squared distance from the
 * mean, then split into `nClasses` equal groups (the last takes the remainder).
 *
 * @param x - The rows `[n, d]`.
 * @param nClasses - The number of classes.
 * @param mean - The centre (default the origin).
 * @returns A class per row.
 * @example
 * ```ts
 * import { gaussianQuantileLabels } from 'omai-engine/datasets'
 * gaussianQuantileLabels([[3], [0.1], [-1], [2]], 2) // => [1, 0, 0, 1]
 * ```
 */
export function gaussianQuantileLabels(
  x: Value | readonly (readonly number[])[],
  nClasses: number,
  mean?: readonly number[],
): number[] {
  const t = Array.isArray(x) ? tensor(x as number[][]) : (x as Value)
  const d = t.shape[1] ?? 1
  const flat = toFlat(t)
  const n = flat.length / d
  const dist = Array.from({ length: n }, (_, i) => {
    let s = 0
    for (let j = 0; j < d; j++) s += ((flat[i * d + j] ?? 0) - (mean?.[j] ?? 0)) ** 2
    return s
  })
  const order = toFlat(arange(n)).sort((a, b) => (dist[a] ?? 0) - (dist[b] ?? 0) || a - b)
  const step = Math.floor(n / nClasses)
  const out = new Array<number>(n).fill(nClasses - 1)
  for (const [rank, i] of order.entries()) out[i] = Math.min(nClasses - 1, Math.floor(rank / Math.max(1, step)))
  return out
}

/** The truth of {@link gaussianQuantiles}. */
export type GaussianQuantilesTruth = Truth<
  NoTruthFields,
  {
    readonly thresholds: number[]
  }
>

/**
 * Nested classes by Gaussian quantiles (sklearn.datasets.make_gaussian_quantiles): `x ~ N(mean, σ² I)`, rows split
 * into equal groups by their distance from the mean. The population truth thresholds the squared distance at the
 * chi-squared quantiles `σ² χ²_d(k / K)`, so the Bayes error is 0.
 *
 * @index dataset Nested classes by Gaussian quantiles.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { gaussianQuantiles } from 'omai-engine/datasets'
 * generate(gaussianQuantiles, { knobs: { n: 30 } }).truth.bayesError // => 0
 * ```
 */
export const gaussianQuantiles: DatasetGenerator<ClassificationData, GaussianQuantilesTruth> = {
  name: 'gaussianQuantiles',
  kind: 'classification',
  description:
    'Classes nested by quantiles of the distance from the centre of a Gaussian (sklearn make_gaussian_quantiles).',
  knobs: dict({
    n: nKnob,
    nFeatures: int(1, 100, { description: 'The number of feature columns.', default: 2, label: 'features' }),
    nClasses: int(2, 20, {
      description: 'The number of classes (nested shells of equal probability).',
      default: 3,
      label: 'classes',
    }),
    cov: real(0.01, 100, {
      description: 'The variance of the isotropic Gaussian along each axis.',
      default: 1,
      label: 'variance',
    }),
    shuffle: shuffleKnob,
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const d = knobs['nFeatures'] as number
    const nc = knobs['nClasses'] as number
    const v = knobs['cov'] as number
    const x = matrix(
      Float64Array.from(normal(foldIn(k, 0), [n, d]).data, (z) => Math.sqrt(v) * z),
      n,
      d,
    )
    const y = gaussianQuantileLabels(x, nc)
    const thresholds = Array.from({ length: nc - 1 }, (_, c) => v * 2 * item(gammaincinv(d / 2, (c + 1) / nc)))
    const posterior = (val: Value): Value => {
      const r2 = toFlat(sum(square(val), 1))
      const cls = r2.map((r) => thresholds.filter((t) => r > t).length)
      return oneHot(tensor(cls, { dtype: 'int32' }), nc)
    }
    const truth = { posterior, bayesError: 0, extra: { thresholds } } satisfies Truth
    return finish('gaussianQuantiles', gaussianQuantiles.description, knobs, k, x, y, truth)
  },
}

/**
 * Hastie, Tibshirani and Friedman's binary problem 10.2 (sklearn.datasets.make_hastie_10_2): ten standard normal
 * features, class 1 when the squared norm exceeds 9.34 (the chi-squared median), so the Bayes error is 0.
 *
 * @index dataset Hastie's 10-feature binary problem.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { hastie10_2 } from 'omai-engine/datasets'
 * generate(hastie10_2).data.x.shape // => [100, 10]
 * ```
 */
export const hastie10_2: DatasetGenerator<ClassificationData, BareTruth> = {
  name: 'hastie10_2',
  kind: 'classification',
  description: 'Ten standard normal features; class 1 when the squared norm exceeds 9.34 (sklearn make_hastie_10_2).',
  knobs: dict({ n: int(2, 100_000, { description: 'The number of rows.', default: 100, label: 'samples' }) }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const x = normal(k, [n, 10])
    const y = toFlat(greater(sum(square(x), 1), 9.34)).map((v) => (v ? 1 : 0))
    const posterior = (v: Value): Value => oneHot(cast(greater(sum(square(v), 1), 9.34), 'int32'), 2)
    return finish(
      'hastie10_2',
      hastie10_2.description,
      { ...knobs, shuffle: false },
      k,
      x,
      y,
      {
        posterior,
        bayesError: 0,
      },
      {},
      ['-1', '1'],
    )
  },
}

// ---------------------------------------------------------------------------------------------------------------
// Gaussian classes at given means

/** Options of {@link gaussianClasses}. */
export interface GaussianClassesOptions {
  /** The class means `[k, d]`. */
  readonly means: TensorLike
  /** The number of rows (default 200), split by the class weights; or the rows of each class. */
  readonly n?: number | readonly number[]
  /** One shared covariance `[d, d]` or one per class `[k, d, d]` (default `sd² I`). */
  readonly covariances?: TensorLike
  /** The standard deviation along each axis when no covariances are given (default 1). */
  readonly sd?: number
  /**
   * Rescale the means about their centroid so that the closest pair is this Mahalanobis distance apart (under the mean
   * of the class covariances).
   */
  readonly separation?: number
  /** For two classes: the share of class 1. */
  readonly prevalence?: number
  /** Class weights, normalised to sum to one (default equal). */
  readonly classWeights?: readonly number[]
  /** Shuffle the rows (default true); otherwise they come grouped by class. */
  readonly shuffle?: boolean
  /**
   * Draws of the Monte Carlo Bayes error, used when there is no closed form (default up to 20,000). Fewer draws make
   * reading `truth.bayesError` cheaper in many dimensions, with a standard error of at most `0.5 / √draws`.
   */
  readonly bayesErrorSamples?: number
}

/**
 * Gaussian classes at given means with given covariances, the textbook model of discriminant analysis, and its
 * truth: the exact class posterior and log density, the Bayes log-odds score (`truth.extra.score`: `[n]` for two
 * classes, the log posterior `[n, k]` for more) and the Bayes error, exact for two classes with a shared covariance,
 * `π0 Φ(-Δ/2 + ln(π1/π0)/Δ) + π1 Φ(-Δ/2 - ln(π1/π0)/Δ)` with `Δ` the Mahalanobis distance between the means
 * (`truth.extra.mahalanobis`), and a Monte Carlo estimate otherwise. The class priors are the weights (or the
 * shares of the given counts). `withLabelNoise` composes with it.
 *
 * @param key - The random key.
 * @param options - Means, covariances, class sizes or weights, and an optional separation.
 * @returns The data and its truth.
 * @throws OmaiError with code `value` for shapes that do not match, or a prevalence with more than two classes.
 * @index dataset Gaussian classes at given means and covariances, with the exact Bayes error.
 * @example
 * ```ts
 * import { gaussianClasses } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const two = gaussianClasses(key(0), { means: [[0, 0], [2, 0]], n: 100 })
 * two.data.x.shape // => [100, 2]
 * // The Bayes error is Phi(-1) for means two standard deviations apart.
 * Math.round((two.truth.bayesError ?? 0) * 1e6) / 1e6 // => 0.158655
 * ```
 */
export function gaussianClasses(key: Key, options: GaussianClassesOptions): Generated<ClassificationData> {
  const given = asTensor(options.means)
  if (given.shape.length !== 2) throw new OmaiError('value', 'gaussianClasses: the means must be rows [k, d]')
  const k = given.shape[0] ?? 0
  const d = given.shape[1] ?? 0
  const sd = options.sd ?? 1
  const cov = options.covariances === undefined ? undefined : asTensor(options.covariances)
  const sharedShape = cov === undefined || (cov.shape.length === 2 && cov.shape[0] === d && cov.shape[1] === d)
  if (!sharedShape && !(cov?.shape.length === 3 && cov.shape[0] === k && cov.shape[1] === d && cov.shape[2] === d))
    throw new OmaiError('value', `gaussianClasses: the covariances must be [${d}, ${d}] or [${k}, ${d}, ${d}]`)
  const covs = Array.from({ length: k }, (_, c): Value => {
    if (cov === undefined) return mul(eye(d), sd * sd)
    return cov.shape.length === 2 ? cov : reshape(sliceAxis(cov, 0, c, c + 1), [d, d])
  })
  const pooled = div(sum(stack(covs, 0), 0), k)
  const pooledTril = cholesky(pooled)
  // Whitened differences: the Mahalanobis distance of a difference v is |L^-1 v| under the pooled covariance.
  const distance = (v: Value): number => Math.sqrt(item(sum(square(solveTriangular(pooledTril, v, { lower: true })))))
  let means: Value = cast(given, 'float64')
  if (options.separation !== undefined && k >= 2) {
    const centroid = mean(means, 0)
    const centred = sub(means, centroid)
    let closest = Number.POSITIVE_INFINITY
    for (let i = 0; i < k; i++)
      for (let j = i + 1; j < k; j++) {
        const gap = sub(sliceAxis(centred, 0, i, i + 1), sliceAxis(centred, 0, j, j + 1))
        closest = Math.min(closest, distance(reshape(gap, [d, 1])))
      }
    if (closest > 0) means = add(centroid, mul(centred, options.separation / closest))
  }
  if (options.prevalence !== undefined && k !== 2)
    throw new OmaiError('value', 'gaussianClasses: a prevalence needs exactly two classes')
  const raw =
    options.classWeights ??
    (options.prevalence === undefined ? toFlat(full([k], 1)) : [1 - options.prevalence, options.prevalence])
  if (raw.length !== k) throw new OmaiError('value', `gaussianClasses: ${raw.length} class weights for ${k} classes`)
  const totalWeight = raw.reduce((a, b) => a + b, 0)
  const weights = raw.map((w) => w / totalWeight)
  const sizes = options.n ?? 200
  const counts =
    typeof sizes === 'number'
      ? largestRemainder(
          weights.map((w) => w * sizes),
          sizes,
        )
      : [...sizes]
  if (counts.length !== k)
    throw new OmaiError('value', `gaussianClasses: ${counts.length} class sizes for ${k} classes`)
  const total = counts.reduce((a, b) => a + b, 0)
  const priors = typeof sizes === 'number' ? weights : counts.map((m) => m / total)
  const trils = covs.map((s) => cholesky(s))
  const z = normal(foldIn(key, 1), [total, d])
  const blocks: Value[] = []
  let start = 0
  for (const [c, m] of counts.entries()) {
    const rowsOf = sliceAxis(z, 0, start, start + m)
    blocks.push(add(matmul(rowsOf, transpose(trils[c] as Value)), sliceAxis(means, 0, c, c + 1)))
    start += m
  }
  const x = concat(blocks, 0) as Tensor
  const y = counts.flatMap((m, c) => Array.from({ length: m }, () => c))
  const components = trils.map((l, c) =>
    multivariateNormal(reshape(sliceAxis(means, 0, c, c + 1), [d]), { scaleTril: l }),
  )
  const logDensities = (v: Value): Value =>
    stack(
      components.map((m) => m.logProb(v)),
      1,
    )
  const logPriors = tensor(priors.map(Math.log))
  const exact = mixtureTruth({
    logDensities,
    classOf: priors.map((_, c) => c),
    logWeights: priors.map(Math.log),
    nClasses: k,
  })
  const joint = (v: Value): Value => add(logDensities(v), logPriors)
  const score =
    k === 2
      ? (v: Value): Value => {
          const j = joint(v)
          return sub(column(j, 1), column(j, 0))
        }
      : (v: Value): Value => logSoftmax(joint(v), 1)
  const shared = cov === undefined || cov.shape.length === 2
  const delta =
    k === 2 ? distance(reshape(sub(sliceAxis(means, 0, 1, 2), sliceAxis(means, 0, 0, 1)), [d, 1])) : undefined
  let bayesError: number | undefined
  if (shared && delta !== undefined) {
    const p0 = priors[0] ?? 0.5
    const p1 = priors[1] ?? 0.5
    const lr = Math.log(p1 / p0)
    bayesError =
      delta === 0
        ? Math.min(p0, p1)
        : p0 * item(ndtr(-delta / 2 + lr / delta)) + p1 * item(ndtr(-delta / 2 - lr / delta))
  }
  const trilStack = stack(trils, 0)
  const draw = (k2: Key, m: number): Value => {
    const cls = categorical(foldIn(k2, 0), priors, [m])
    const e = expandDims(normal(foldIn(k2, 1), [m, d]), -1)
    return add(takeRows(means, cls, 0), reshape(matmul(takeRows(trilStack, cls, 0), e), [m, d]))
  }
  const truth = {
    ...exact,
    ...(bayesError === undefined ? {} : { bayesError }),
    clusters: labels(y),
    extra: {
      priors,
      means: toArray(means),
      covariances: covs.map((s) => toArray(s)),
      score,
      ...(delta === undefined ? {} : { mahalanobis: delta }),
    },
  } satisfies Truth
  const knobs: GeneratorKnobs = { n: total, classes: k, features: d, shuffle: options.shuffle !== false }
  const description = 'Gaussian classes at given means and covariances.'
  return finish(
    'gaussianClasses',
    description,
    knobs,
    key,
    x,
    y,
    truth,
    {},
    undefined,
    bayesError === undefined
      ? () => monteCarloBayesError(exact.posterior, draw, foldIn(key, 2), k, options.bayesErrorSamples)
      : undefined,
  )
}
