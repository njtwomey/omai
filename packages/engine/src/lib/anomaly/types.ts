/**
 * Synthetic anomalies of four kinds (ADBench, Han et al. 2022) around normal data that is a Gaussian mixture, so that
 * every density is known and the best possible score of each row can be computed: local (the clusters spread wider),
 * global (uniform over a box), dependency (each feature on its own) and clustered (the clusters moved away).
 */

import { OmaiError } from '../base/index.ts'
import { asGenerated, type ClassificationData, type Generated, xyClasses } from '../data/index.ts'
import { mixture } from '../dists/compose/index.ts'
import { type Distribution, multivariateNormal, normal } from '../dists/index.ts'
import { gaussianMixture } from '../mixture/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  diagonal,
  greaterEqual,
  lessEqual,
  log,
  logicalAnd,
  max,
  min,
  mul,
  reshape,
  sigmoid,
  sliceAxis,
  sqrt,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toArray,
  type Value,
  where,
} from '../tensor/index.ts'

/** The four kinds of synthetic anomaly. */
export type AnomalyType = 'local' | 'global' | 'dependency' | 'clustered'

/** A Gaussian mixture that normal rows come from. */
export interface NormalMixture {
  readonly weights: TensorLike
  /** `[k, d]`. */
  readonly means: TensorLike
  /** `[k, d, d]`. */
  readonly covariances: TensorLike
}

/** Options of {@link anomalyTypes}. */
export interface AnomalyTypesOptions {
  readonly type: AnomalyType
  /** Rows in all (default 400). */
  readonly n?: number
  /** The share of them that are anomalies, in (0, 0.5] (default 0.05). */
  readonly contamination?: number
  /**
   * ADBench's factor: of the covariances for local (default 5), of each feature's range ends for global (default 1.1)
   * and of the means for clustered (default 5). Dependency anomalies have none.
   */
  readonly alpha?: number
  /** For rows as `normal`: the largest number of components tried, the best by BIC kept (default 5). */
  readonly maxComponents?: number
  readonly key: Key
}

const ALPHA: Readonly<Record<AnomalyType, number>> = { local: 5, global: 1.1, dependency: 1, clustered: 5 }

const isMixture = (normal: TensorLike | NormalMixture): normal is NormalMixture =>
  typeof normal === 'object' && normal !== null && 'means' in normal

/** The mixture given, or one fitted to the rows with the number of components that BIC prefers. */
function mixtureFor(rows: TensorLike | NormalMixture, most: number, key: Key): NormalMixture {
  if (isMixture(rows)) return rows
  const x = asTensor(rows, 'float64') as Tensor
  if (x.shape.length !== 2) throw new OmaiError('shape', 'anomalyTypes: the normal rows must be [n, d]')
  const fits = Array.from({ length: Math.min(most, x.shape[0] ?? 1) }, (_, k) =>
    gaussianMixture.with({ nComponents: k + 1 }).fit({ x }, { key: foldIn(key, k) }),
  )
  return fits.reduce((best, f) => (f.bic(x) < best.bic(x) ? f : best)).params
}

/** The mixture as a distribution over rows, and the marginal of each feature. */
function distributions(
  spec: NormalMixture,
  covariance = 1,
  mean = 1,
): { joint: Distribution; marginals: Distribution[] } {
  const weights = toArray(asTensor(spec.weights, 'float64')) as number[]
  const means = mul(asTensor(spec.means, 'float64'), mean) as Tensor
  const covariances = mul(asTensor(spec.covariances, 'float64'), covariance) as Tensor
  const [k = 0, d = 0] = means.shape
  const meanRows = toArray(means) as number[][]
  const matrices = toArray(covariances) as number[][][]
  const joint = mixture(
    { probs: weights },
    Array.from({ length: k }, (_, c) => multivariateNormal(meanRows[c] ?? [], { covariance: matrices[c] ?? [] })),
  )
  const spreads = matrices.map((m) => toArray(sqrt(diagonal(asTensor(m, 'float64') as Tensor))) as number[])
  const marginals = Array.from({ length: d }, (_, j) =>
    mixture(
      { probs: weights },
      Array.from({ length: k }, (_, c) => normal(meanRows[c]?.[j] ?? 0, spreads[c]?.[j] ?? 1)),
    ),
  )
  return { joint, marginals }
}

const column = (x: Value, j: number): Value => reshape(sliceAxis(x as Tensor, 1, j, j + 1), [-1])

/**
 * Normal rows from a Gaussian mixture and anomalies of one of ADBench's four kinds, with the exact log likelihood
 * ratio of anomaly to normal. Given rows instead of a mixture, a mixture is fitted to them first and both the normal
 * rows and the anomalies are drawn from the fit, as ADBench does.
 *
 * @param normal - The mixture of normal rows, or normal rows `[n, d]` to fit one to.
 * @param options - The kind, the number of rows, the share of anomalies, the factor and a key.
 * @returns Labelled rows (classes `normal` and `anomaly`; the normal rows come first). `truth.logRatio` is
 *   `log p(x | anomaly) - log p(x | normal)`, `-Infinity` outside the box of global anomalies, and `truth.posterior`
 *   the class probabilities at the drawn share of anomalies.
 * @throws OmaiError `value` for a contamination outside (0, 0.5] or too few rows.
 * @reference S. Han, X. Hu, H. Huang, M. Jiang and Y. Zhao, ADBench: anomaly detection benchmark (NeurIPS 2022).
 * @index dataset Local, global, dependency and clustered synthetic anomalies with the oracle score.
 * @example
 * ```ts
 * import { anomalyTypes } from 'omai-engine/anomaly'
 * import { key } from 'omai-engine/random'
 * const normal = { weights: [1], means: [[0, 0]], covariances: [[[1, 0.8], [0.8, 1]]] }
 * const d = anomalyTypes(normal, { type: 'dependency', n: 100, contamination: 0.1, key: key(0) })
 * d.data.x.shape // => [100, 2]
 * ```
 */
export function anomalyTypes(
  normalRows: TensorLike | NormalMixture,
  options: AnomalyTypesOptions,
): Generated<ClassificationData> {
  const { type, key } = options
  const n = options.n ?? 400
  const contamination = options.contamination ?? 0.05
  if (!(contamination > 0 && contamination <= 0.5))
    throw new OmaiError('value', 'anomalyTypes: the contamination must lie in (0, 0.5]')
  const m = Math.max(1, Math.round(contamination * n))
  if (n - m < 2) throw new OmaiError('value', 'anomalyTypes: too few rows for any to be normal')
  const alpha = options.alpha ?? ALPHA[type]
  const spec = mixtureFor(normalRows, options.maxComponents ?? 5, foldIn(key, 0))
  const usual = distributions(spec)
  const d = usual.marginals.length
  const usualRows = usual.joint.sample(foldIn(key, 1), [n - m]) as Tensor

  let anomalies: Tensor
  let anomalyLogDensity: (x: Value) => Value
  if (type === 'local' || type === 'clustered') {
    const other = distributions(spec, type === 'local' ? alpha : 1, type === 'clustered' ? alpha : 1)
    anomalies = other.joint.sample(foldIn(key, 2), [m]) as Tensor
    anomalyLogDensity = (x) => other.joint.logProb(x)
  } else if (type === 'dependency') {
    // Each feature from its own draw of the mixture, so the features are independent with the normal marginals.
    const parts = usual.marginals.map((q, j) => q.sample(foldIn(foldIn(key, 2), j), [m]) as Tensor)
    anomalies = stack(parts, 1) as Tensor
    anomalyLogDensity = (x) => usual.marginals.map((q, j) => q.logProb(column(x, j))).reduce((a, b) => add(a, b))
  } else {
    const low = mul(min(usualRows, 0), alpha) as Tensor
    const high = mul(max(usualRows, 0), alpha) as Tensor
    anomalies = add(low, mul(uniform(foldIn(key, 2), [m, d]), sub(high, low))) as Tensor
    const volume = -(toArray(sum(log(sub(high, low)))) as number)
    anomalyLogDensity = (x) => {
      const inside = logicalAnd(greaterEqual(x as Tensor, low), lessEqual(x as Tensor, high))
      return where(greaterEqual(sum(where(inside, 1, 0), 1), d), volume, Number.NEGATIVE_INFINITY)
    }
  }
  const logRatio = (x: Value): Value => sub(anomalyLogDensity(x), usual.joint.logProb(x))
  const prior = m / n
  const posterior = (x: Value): Value => {
    const p = sigmoid(add(logRatio(x), Math.log(prior / (1 - prior)))) as Tensor
    return stack([sub(1, p) as Tensor, p], 1)
  }
  const labels = Array.from({ length: n }, (_, i) => (i < n - m ? 0 : 1))
  const data = xyClasses(concat([usualRows, anomalies], 0), labels, { classes: ['normal', 'anomaly'] })
  return asGenerated(data, { logRatio, posterior, extra: { type, alpha, mixture: spec, prior } })
}
