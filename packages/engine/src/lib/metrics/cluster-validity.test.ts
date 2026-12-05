import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { cdist, type DistanceMetric } from '../numerics/geometry/index.ts'
import { fromStorage, type TensorLike } from '../tensor/index.ts'
import { labelValues, sortLabels } from './_labels.ts'
import { dunnIndex, silhouetteSamples, silhouetteScore } from './cluster-validity.ts'
import { type MetricInput, shapedArray } from './metric.ts'

// The silhouette and Dunn computations before they went through row blocks, kept as the reference: the whole n by n
// matrix of one call to cdist, then the same sums in the same order.
type Metric = DistanceMetric | 'precomputed' | undefined

function referenceClusters(x: TensorLike, labels: MetricInput): { idx: Int32Array; k: number; n: number } {
  const points = shapedArray(x)
  const l = labelValues(labels)
  const n = points.shape[0] ?? 0
  const classes = sortLabels(l)
  const pos = new Map(classes.map((c, i) => [c, i]))
  return { idx: Int32Array.from(l, (v) => pos.get(v) ?? 0), k: classes.length, n }
}

function referenceDistances(x: TensorLike, n: number, metric: Metric): Float64Array {
  if (metric === 'precomputed') return shapedArray(x).data
  const d = shapedArray(cdist(x, x, metric ?? 'euclidean')).data
  if (d.length !== n * n) throw new OmaiError('shape', 'distance matrix has the wrong size')
  return d
}

function referenceSilhouettes(x: TensorLike, labels: MetricInput, metric: Metric): Float64Array {
  const c = referenceClusters(x, labels)
  if (c.k < 2 || c.k > c.n - 1) throw new OmaiError('value', 'silhouette: needs 2 to n_samples - 1 clusters')
  const d = referenceDistances(x, c.n, metric)
  const sizes = new Float64Array(c.k)
  for (const i of c.idx) sizes[i] = (sizes[i] ?? 0) + 1
  return Float64Array.from({ length: c.n }, (_, i) => {
    const sums = new Float64Array(c.k)
    for (let j = 0; j < c.n; j++) sums[c.idx[j] ?? 0] = (sums[c.idx[j] ?? 0] ?? 0) + (d[i * c.n + j] ?? 0)
    const own = c.idx[i] ?? 0
    const size = sizes[own] ?? 1
    if (size <= 1) return 0
    const a = (sums[own] ?? 0) / (size - 1)
    let b = Number.POSITIVE_INFINITY
    for (let q = 0; q < c.k; q++) if (q !== own) b = Math.min(b, (sums[q] ?? 0) / (sizes[q] ?? 1))
    const m = Math.max(a, b)
    return m === 0 ? 0 : (b - a) / m
  })
}

function referenceDunn(x: TensorLike, labels: MetricInput, metric: Metric): number {
  const c = referenceClusters(x, labels)
  if (c.k < 2) throw new OmaiError('value', 'dunnIndex: needs at least 2 clusters')
  const d = referenceDistances(x, c.n, metric)
  let separation = Number.POSITIVE_INFINITY
  let diameter = 0
  for (let i = 0; i < c.n; i++) {
    for (let j = i + 1; j < c.n; j++) {
      const v = d[i * c.n + j] ?? 0
      if (c.idx[i] === c.idx[j]) diameter = Math.max(diameter, v)
      else separation = Math.min(separation, v)
    }
  }
  return diameter === 0 ? Number.POSITIVE_INFINITY : separation / diameter
}

/** A small deterministic generator of uniform numbers in [0, 1). */
function uniforms(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** The values of a function, or its refusal, so that errors are compared too. */
function outcome<T>(f: () => T): T | 'throws' {
  try {
    return f()
  } catch {
    return 'throws'
  }
}

function sameAsReference(x: TensorLike, labels: number[], metric: Metric, label: string): void {
  const options = metric === undefined ? {} : { metric }
  const want = outcome(() => Array.from(referenceSilhouettes(x, labels, metric)))
  const got = outcome(() => Array.from(silhouetteSamples(x, labels, options).data))
  expect(got, `silhouette ${label}`).toEqual(want)
  if (want !== 'throws') {
    const mean = want.reduce((a, b) => a + b, 0) / want.length
    expect(silhouetteScore(x, labels, options).estimate.value, `silhouette score ${label}`).toBe(mean)
  }
  expect(
    outcome(() => dunnIndex(x, labels, options).estimate.value),
    `dunn ${label}`,
  ).toEqual(outcome(() => referenceDunn(x, labels, metric)))
}

describe('silhouette and Dunn indices in row blocks against the whole distance matrix', () => {
  it('give the same values for every distance, on sizes around the block of 256 rows', () => {
    const rand = uniforms(9)
    const metrics: Metric[] = [
      undefined,
      'euclidean',
      'sqeuclidean',
      'cityblock',
      'chebyshev',
      'cosine',
      'correlation',
      'canberra',
      'braycurtis',
      'seuclidean',
      'mahalanobis',
    ]
    for (const [n, d, k] of [
      [3, 1, 2],
      [10, 2, 3],
      [255, 3, 4],
      [256, 3, 3],
      [257, 2, 5],
      [300, 4, 2],
      [513, 3, 6],
    ] as const) {
      const data = fromStorage(
        Float64Array.from({ length: n * d }, () => rand() * 10 - 5),
        [n, d],
        'float64',
      )
      const labels = Array.from({ length: n }, () => Math.floor(rand() * k))
      for (const metric of metrics) sameAsReference(data, labels, metric, `n=${n} d=${d} k=${k} ${metric}`)
    }
  })

  it('give the same values with ties, duplicate points, zero distances and singleton clusters', () => {
    const rand = uniforms(14)
    const n = 300
    // Integer coordinates in a small range: many equal distances and many identical samples (distance zero).
    const grid = fromStorage(
      Float64Array.from({ length: n * 2 }, () => Math.floor(rand() * 4)),
      [n, 2],
      'float64',
    )
    const labels = Array.from({ length: n }, () => Math.floor(rand() * 3))
    for (const metric of [undefined, 'cityblock', 'chebyshev', 'sqeuclidean'] as const)
      sameAsReference(grid, labels, metric, `grid ${metric}`)
    // Samples at one point only: every distance is zero, so the Dunn diameter is zero and the silhouettes are zero.
    const same = fromStorage(new Float64Array(n * 2), [n, 2], 'float64')
    sameAsReference(same, labels, undefined, 'one point')
    // Two clusters of one sample each beside a large one, and a cluster of two.
    const odd = Array.from({ length: n }, (_, i) => (i === 0 ? 1 : i === 7 ? 2 : i === 100 || i === 101 ? 3 : 0))
    sameAsReference(grid, odd, undefined, 'singletons')
    sameAsReference(grid, odd, 'cosine', 'singletons cosine')
  })

  it('give the same values for a precomputed distance matrix, for integer and float32 samples, and refuse the same inputs', () => {
    const rand = uniforms(31)
    const n = 270
    const points = Float64Array.from({ length: n * 2 }, () => rand() * 6)
    const matrix = shapedArray(cdist(fromStorage(points, [n, 2], 'float64'), fromStorage(points, [n, 2], 'float64')))
    const labels = Array.from({ length: n }, () => Math.floor(rand() * 4))
    sameAsReference(fromStorage(matrix.data, [n, n], 'float64'), labels, 'precomputed', 'precomputed')
    const ints = fromStorage(
      Int32Array.from({ length: n * 3 }, () => Math.floor(rand() * 9)),
      [n, 3],
      'int32',
    )
    sameAsReference(ints, labels, undefined, 'int32')
    const floats = fromStorage(
      Float32Array.from({ length: n * 3 }, () => rand()),
      [n, 3],
      'float32',
    )
    sameAsReference(floats, labels, undefined, 'float32')
    sameAsReference(floats, labels, 'seuclidean', 'float32 seuclidean')
    // One label, and a vector instead of a matrix of samples.
    sameAsReference(
      ints,
      Array.from({ length: n }, () => 0),
      undefined,
      'one cluster',
    )
    sameAsReference(
      fromStorage(
        Float64Array.from({ length: n }, () => rand()),
        [n],
        'float64',
      ),
      labels,
      undefined,
      'vector',
    )
  })
})
