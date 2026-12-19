/**
 * Metrics of how well a learned code separates the generative factors of its data. The ones that read a table of codes
 * and known factor levels: the mutual information gap (Chen et al. 2018), DCI disentanglement, completeness and
 * informativeness (Eastwood and Williams 2018) from the importance of each code dimension in predicting each factor,
 * the SAP score (Kumar et al. 2018) and modularity (Ridgeway and Mohamed 2018). The ones that intervene on the data:
 * the beta-VAE score (Higgins et al. 2017) and the FactorVAE score (Kim and Mnih 2018), which draw groups of
 * observations that share one factor's value and see whether the code shows which factor it was.
 * `disentanglementMetrics` runs the table-based ones together.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { randomForestRegressor } from '../ensembles/index.ts'
import { matrixView } from '../estimator/validation.ts'
import { plugInEntropy, plugInMutualInformation } from '../information/index.ts'
import { multinomial } from '../linear/index.ts'
import { lstsq } from '../numerics/linalg/index.ts'
import { lassoCoordinateDescent } from '../optim/index.ts'
import { foldIn, type Key, permutation, uniform } from '../random/index.ts'
import { corrcoef } from '../stats/index.ts'
import {
  abs,
  asTensor,
  concat,
  div,
  floor,
  greater,
  log,
  matmul,
  max,
  maximum,
  mean,
  min,
  minimum,
  mul,
  ones,
  reshape,
  sliceAxis,
  square,
  stack,
  std,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
  variance,
  where,
} from '../tensor/index.ts'

/** How a code dimension's importance for a factor is read in {@link dciScores}. */
export type ImportanceRegressor = 'linear' | 'lasso' | 'forest'

/** Options shared by the table-based scores. */
export interface DisentanglementOptions {
  /** Equal-width bins per code dimension for the mutual information estimates (default 20). */
  readonly bins?: number
  /** What predicts each factor from the code in DCI: the absolute weights of `'linear'` (default) or `'lasso'` regression, or a `'forest'`'s feature importances. */
  readonly regressor?: ImportanceRegressor
  /** The lasso strength in the scaling of scikit-learn's `Lasso` (default 0.002). */
  readonly alpha?: number
  /** Trees of the forest (default 20). */
  readonly trees?: number
  /** The share of rows held out to score the regressors' informativeness (default 0.25). */
  readonly testFraction?: number
  /** The key of the split and of the forest (default `key(0)`). */
  readonly key?: Key
}

/** DCI scores with the importance matrix they come from. */
export interface DciScores {
  /** The weighted mean over code dimensions of 1 minus the entropy of its importance across factors (base K). */
  readonly disentanglement: number
  /** The mean over factors of 1 minus the entropy of the importance across code dimensions (base D). */
  readonly completeness: number
  /** The mean held-out R squared of the regressors (negative when worse than the mean). */
  readonly informativeness: number
  /** The importance of code dimension j for factor k, `[d, k]`. */
  readonly importance: Tensor
  /** Each code dimension's disentanglement, `[d]`. */
  readonly perCode: number[]
  /** Each factor's completeness, `[k]`. */
  readonly perFactor: number[]
}

/** All the table-based scores. */
export interface DisentanglementScores {
  readonly mig: number
  readonly migPerFactor: number[]
  readonly dci: DciScores
  readonly sap: number
  readonly sapPerFactor: number[]
  readonly modularity: number
}

interface Table {
  readonly z: Value
  readonly factors: Value
  readonly n: number
  readonly d: number
  readonly k: number
}

function tableOf(who: string, z: TensorLike, factors: TensorLike): Table {
  const a = matrixView(z, who, { minSamples: 3 })
  const b = matrixView(factors, who, { minSamples: 3 })
  if (a.n !== b.n) throw new OmaiError('shape', `${who}: one row of factor levels for each row of the code`)
  return { z: asTensor(z), factors: asTensor(factors), n: a.n, d: a.d, k: b.d }
}

const column = (t: Value, j: number): number[] => toFlat(sliceAxis(t, 1, j, j + 1))

/** The code's columns cut into equal-width bins between their minimum and maximum, as bin indices. */
function binnedColumns(z: Value, bins: number): number[][] {
  if (!(Number.isInteger(bins) && bins >= 2)) throw new OmaiError('value', 'bins must be an integer of at least 2')
  const lo = min(z, 0, true)
  const width = maximum(div(sub(max(z, 0, true), lo), bins), 1e-300)
  const index = minimum(floor(div(sub(z, lo), width)), bins - 1)
  return Array.from({ length: (z.shape[1] as number) ?? 0 }, (_, j) => column(index, j))
}

/** The mutual information of each binned code dimension with each factor, `[d][k]`, and the factors' entropies. */
function informationTable(t: Table, bins: number): { readonly mi: number[][]; readonly entropy: number[] } {
  const codes = binnedColumns(t.z, bins)
  const levels = Array.from({ length: t.k }, (_, j) => column(t.factors, j))
  return {
    mi: codes.map((c) => levels.map((f) => plugInMutualInformation(c, f))),
    entropy: levels.map((f) => plugInEntropy(f)),
  }
}

const mean1 = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0) / v.length

/**
 * The mutual information gap (Chen, Li, Grosse and Duvenaud 2018): for each factor, the gap between the two code
 * dimensions most informative about it, as a share of the factor's entropy, so a factor that one dimension carries alone
 * scores 1 and one split across dimensions scores near 0. Code dimensions are binned in equal-width bins; factors are
 * discrete levels.
 *
 * @param z - The code `[n, d]`.
 * @param factors - The factor levels `[n, k]`, integers or labels.
 * @param options - The number of bins.
 * @returns The mean over factors, and each factor's gap (NaN for a factor with a single level).
 * @concept disentanglement
 * @index function Mutual information gap of a code against known factors.
 * @example
 * ```ts
 * import { mutualInformationGap } from 'omai-engine/explain'
 * // Each factor sits in its own code dimension: the gap is the whole entropy.
 * const z = [[0, 0.1], [0, 0.9], [1, 0.2], [1, 0.8]]
 * mutualInformationGap(z, [[0, 0], [0, 1], [1, 0], [1, 1]], { bins: 2 }).mig // => 1
 * ```
 */
export function mutualInformationGap(
  z: TensorLike,
  factors: TensorLike,
  options: Pick<DisentanglementOptions, 'bins'> = {},
): { readonly mig: number; readonly perFactor: number[] } {
  const t = tableOf('mutualInformationGap', z, factors)
  const { mi, entropy } = informationTable(t, options.bins ?? 20)
  const perFactor = entropy.map((h, k) => {
    if (!(h > 0)) return Number.NaN
    const sorted = mi.map((row) => row[k] as number).sort((a, b) => b - a)
    return ((sorted[0] as number) - (sorted[1] ?? 0)) / h
  })
  const finite = perFactor.filter(Number.isFinite)
  return { mig: finite.length === 0 ? Number.NaN : mean1(finite), perFactor }
}

/**
 * Modularity (Ridgeway and Mohamed 2018): each code dimension should carry information about at most one factor. For
 * dimension j with mutual informations m_jk, the ideal template holds its largest value at one factor and zero elsewhere,
 * and the deviation is the squared distance to it over its largest value squared times (k - 1); modularity is 1 minus the
 * mean deviation.
 *
 * @param z - The code `[n, d]`.
 * @param factors - The factor levels `[n, k]`.
 * @param options - The number of bins.
 * @returns The modularity, 1 when every dimension is informative about one factor only.
 * @concept disentanglement
 * @example
 * ```ts
 * import { modularity } from 'omai-engine/explain'
 * const z = [[0, 0.1], [0, 0.9], [1, 0.2], [1, 0.8]]
 * modularity(z, [[0, 0], [0, 1], [1, 0], [1, 1]], { bins: 2 }) // => 1
 * ```
 */
export function modularity(
  z: TensorLike,
  factors: TensorLike,
  options: Pick<DisentanglementOptions, 'bins'> = {},
): number {
  const t = tableOf('modularity', z, factors)
  if (t.k < 2) throw new OmaiError('value', 'modularity needs at least two factors')
  const { mi } = informationTable(t, options.bins ?? 20)
  const deviations = mi
    .filter((row) => Math.max(...row) > 0)
    .map((row) => {
      const top = Math.max(...row)
      const best = row.indexOf(top)
      const off = row.reduce((s, m, k) => s + (k === best ? 0 : m * m), 0)
      return off / (top * top * (t.k - 1))
    })
  return deviations.length === 0 ? Number.NaN : 1 - mean1(deviations)
}

/**
 * The SAP score (Kumar, Sattigeri and Balakrishnan 2018): for each factor, the gap between the two code dimensions that
 * predict it best singly, here by squared correlation between the dimension and the factor's level (ordinal), averaged over
 * factors. A constant dimension predicts nothing.
 *
 * @param z - The code `[n, d]`.
 * @param factors - The factor levels `[n, k]`, numeric.
 * @returns The mean gap and each factor's gap.
 * @concept disentanglement
 * @example
 * ```ts
 * import { sapScore } from 'omai-engine/explain'
 * // Each factor is the code dimension of its own, exactly.
 * sapScore([[0, 5], [0, 5.5], [1, 5], [1, 5.5]], [[0, 0], [0, 1], [1, 0], [1, 1]]).sap // => 1
 * ```
 */
export function sapScore(z: TensorLike, factors: TensorLike): { readonly sap: number; readonly perFactor: number[] } {
  const t = tableOf('sapScore', z, factors)
  const corr = toFlat(corrcoef(t.z, t.factors, { rowvar: false }))
  const width = t.d + t.k
  const perFactor = Array.from({ length: t.k }, (_, k) => {
    const scores = Array.from({ length: t.d }, (_, j) => {
      const r = corr[j * width + t.d + k] as number
      return Number.isFinite(r) ? r * r : 0
    }).sort((a, b) => b - a)
    return (scores[0] as number) - (scores[1] ?? 0)
  })
  return { sap: mean1(perFactor), perFactor }
}

/** Entropy of each row of a row-stochastic matrix, in the given base (0 for base 1: a single outcome has no entropy). */
function rowEntropy(p: Value, base: number): Value {
  if (base <= 1) return mul(sum(p, 1), 0)
  const plogp = where(greater(p, 0), mul(p, log(where(greater(p, 0), p, 1))), 0)
  return div(mul(sum(plogp, 1), -1), Math.log(base))
}

/**
 * DCI (Eastwood and Williams 2018): regress each factor on the code and read the importance R[j, k] of code dimension j
 * for factor k from the absolute coefficients (linear or lasso regression on standardised codes) or a random forest's
 * feature importances. Disentanglement is the importance-weighted mean over code dimensions of 1 minus the entropy (base
 * K) of its importance across factors; completeness is the mean over factors of 1 minus the entropy (base D) of its
 * importance across code dimensions; informativeness is the held-out R squared of the regressors.
 *
 * @param z - The code `[n, d]`.
 * @param factors - The factor levels `[n, k]`, numeric (ordinal).
 * @param options - The regressor, its strength, the held-out share and the key.
 * @returns The three scores with the importance matrix and the per-dimension and per-factor scores.
 * @concept disentanglement
 * @index function DCI disentanglement, completeness and informativeness of a code.
 * @example
 * ```ts
 * import { dciScores } from 'omai-engine/explain'
 * import { key } from 'omai-engine/random'
 * // The code is the factors, in the other order, with a little unrelated wiggle: both scores are near 1.
 * const factors = [[0, 0], [1, 3], [2, 1], [3, 2], [0, 2], [1, 1], [2, 3], [3, 0], [0, 1], [1, 2], [2, 0], [3, 3]]
 * const z = factors.map(([a, b], i) => [(b as number) + 0.01 * ((i * 7) % 5), (a as number) + 0.01 * ((i * 3) % 4)])
 * const { disentanglement, completeness } = dciScores(z, factors, { key: key(0) })
 * disentanglement > 0.98 && completeness > 0.98 // => true
 * ```
 */
export function dciScores(z: TensorLike, factors: TensorLike, options: DisentanglementOptions = {}): DciScores {
  const t = tableOf('dciScores', z, factors)
  const regressor = options.regressor ?? 'linear'
  const theKey = resolveKey(options, 'dciScores')
  const testFraction = options.testFraction ?? 0.25
  if (!(testFraction > 0 && testFraction < 1)) throw new OmaiError('value', 'dciScores: testFraction must be in (0, 1)')
  const order = permutation(theKey, t.n)
  const nTest = Math.max(1, Math.round(t.n * testFraction))
  const test = sliceAxis(order, 0, 0, nTest)
  const train = sliceAxis(order, 0, nTest, t.n)
  // Both sides go through the training rows' standardisation, so the held-out R squared is on the factors' own scale up to it.
  const zRows = take(t.z, train, 0)
  const yRows = take(t.factors, train, 0)
  const spread = (x: Value): Value => {
    const sd = std(x, 0, { keepDims: true, ddof: 0 })
    return where(greater(sd, 0), sd, 1)
  }
  const zMean = mean(zRows, 0, true)
  const zSpread = spread(zRows)
  const yMean = mean(yRows, 0, true)
  const ySpread = spread(yRows)
  const zTrain = div(sub(zRows, zMean), zSpread)
  const yTrain = div(sub(yRows, yMean), ySpread)
  const zTest = div(sub(take(t.z, test, 0), zMean), zSpread)
  const yTest = div(sub(take(t.factors, test, 0), yMean), ySpread)

  let weights: Value[]
  let predicted: Value
  if (regressor === 'linear') {
    const withIntercept = (x: Value): Value => concat([x, ones([(x.shape[0] as number) ?? 0, 1])], 1)
    const w = lstsq(withIntercept(zTrain), yTrain)
    weights = Array.from({ length: t.k }, (_, k) => sliceAxis(sliceAxis(w, 0, 0, t.d), 1, k, k + 1))
    predicted = matmul(withIntercept(zTest), w)
  } else if (regressor === 'lasso') {
    const lambda = t.n * (options.alpha ?? 0.002)
    weights = Array.from(
      { length: t.k },
      (_, k) => lassoCoordinateDescent(zTrain, sliceAxis(yTrain, 1, k, k + 1), lambda).coef,
    )
    predicted = matmul(zTest, stack(weights, 1))
  } else {
    const models = Array.from({ length: t.k }, (_, k) =>
      randomForestRegressor({ nEstimators: options.trees ?? 20 }).fit(
        { x: zTrain, y: column(yTrain, k) },
        { key: foldIn(theKey, k + 1) },
      ),
    )
    weights = models.map((m) => asTensor([...m.featureImportances]))
    predicted = stack(
      models.map((m) => m.predict(zTest)),
      1,
    )
  }
  const importance = stack(
    weights.map((w) => reshape(abs(w), [t.d])),
    1,
  )
  const sse = sum(square(sub(yTest, predicted)), 0)
  const sst = sum(square(sub(yTest, mean(yTest, 0, true))), 0)
  const r2 = toFlat(sub(1, div(sse, where(greater(sst, 0), sst, 1))))

  const total = toFlat(sum(importance))[0] as number
  if (!(total > 0)) throw new OmaiError('value', 'dciScores: no code dimension has any importance for any factor')
  const rowSum = sum(importance, 1, true)
  const colSum = sum(importance, 0, true)
  const byCode = div(importance, where(greater(rowSum, 0), rowSum, 1))
  const byFactor = div(importance, where(greater(colSum, 0), colSum, 1))
  const perCode = toFlat(sub(1, rowEntropy(byCode, t.k)))
  const share = toFlat(div(sum(importance, 1), total))
  const perFactor = toFlat(sub(1, rowEntropy(transpose(byFactor), t.d)))
  return {
    disentanglement: perCode.reduce((s, v, j) => s + v * (share[j] as number), 0),
    completeness: mean1(perFactor),
    informativeness: mean1(r2),
    importance: importance as Tensor,
    perCode,
    perFactor,
  }
}

/**
 * Every table-based score of a code against known factor levels: the mutual information gap, DCI (with the regressor of
 * the options), SAP and modularity (the latter only when there are at least two factors).
 *
 * @param z - The code `[n, d]`.
 * @param factors - The factor levels `[n, k]`, numeric.
 * @param options - Bins, regressor, strength, held-out share and key.
 * @returns The scores, with the per-factor and per-dimension detail.
 * @concept disentanglement
 * @index function MIG, DCI, SAP and modularity of a code against known factors.
 * @example
 * ```ts
 * import { disentanglementMetrics } from 'omai-engine/explain'
 * // A full factorial design of two four-level factors, and a code that is the factors swapped.
 * const factors = Array.from({ length: 16 }, (_, i) => [Math.floor(i / 4), i % 4])
 * const z = factors.map(([a, b]) => [b, a])
 * const s = disentanglementMetrics(z, factors, { bins: 4 })
 * s.mig > 0.99 && s.sap > 0.99 && s.modularity > 0.99 // => true
 * ```
 */
export function disentanglementMetrics(
  z: TensorLike,
  factors: TensorLike,
  options: DisentanglementOptions = {},
): DisentanglementScores {
  const gap = mutualInformationGap(z, factors, options)
  const sap = sapScore(z, factors)
  const t = tableOf('disentanglementMetrics', z, factors)
  return {
    mig: gap.mig,
    migPerFactor: gap.perFactor,
    dci: dciScores(z, factors, options),
    sap: sap.sap,
    sapPerFactor: sap.perFactor,
    modularity: t.k < 2 ? Number.NaN : modularity(z, factors, options),
  }
}

/**
 * Draws observations and the factors that made them. With `fixed`, the factor at that index takes that level in every
 * draw and the others vary as usual.
 */
export type FactorSampler = (
  key: Key,
  n: number,
  options?: { readonly fixed?: readonly [factor: number, level: number] },
) => { readonly inputs: TensorLike; readonly factors: TensorLike }

/** Maps observations `[n, ...]` to codes `[n, d]`. */
export type CodeEncoder = (inputs: Value) => TensorLike

/** Options of the intervention scores. */
export interface InterventionOptions {
  /** The key of every draw. */
  readonly key: Key
  /** Groups drawn: points for the beta-VAE score, votes for the FactorVAE score. */
  readonly points?: number
  /** Pairs per point (beta-VAE score, default 16) or observations per group (FactorVAE score, default 50). */
  readonly pairs?: number
  /** Observations used to find the levels each factor takes and the spread of each code dimension (default 1000). */
  readonly reference?: number
}

/** What the intervention scores need from an unconstrained draw: the levels of each factor, and the code's spread. */
function referenceOf(
  encoder: CodeEncoder,
  sampler: FactorSampler,
  key: Key,
  n: number,
): {
  readonly levels: number[][]
  readonly spread: Value
} {
  const { inputs, factors } = sampler(foldIn(key, 0), n)
  const f = asTensor(factors)
  const levels = Array.from({ length: (f.shape[1] as number) ?? 0 }, (_, j) =>
    [...new Set(column(f, j))].sort((a, b) => a - b),
  )
  const code = asTensor(encoder(asTensor(inputs)))
  const sd = std(code, 0, { ddof: 0 })
  return { levels, spread: where(greater(sd, 0), sd, 1) }
}

/** For each group, a factor and one of its levels, drawn from the reference levels. */
function groupsOf(key: Key, count: number, levels: readonly number[][]): { factor: number[]; level: number[] } {
  const u = toFlat(uniform(foldIn(key, 1), [count, 2]))
  const factor = Array.from({ length: count }, (_, i) =>
    Math.min(levels.length - 1, Math.floor((u[2 * i] as number) * levels.length)),
  )
  const level = factor.map((f, i) => {
    const options = levels[f] as number[]
    return options[Math.min(options.length - 1, Math.floor((u[2 * i + 1] as number) * options.length))] as number
  })
  return { factor, level }
}

/**
 * The beta-VAE score (Higgins et al. 2017): for each of `points` groups choose a factor and a level, draw `pairs` pairs of
 * observations that both take that level of that factor and differ in the rest, and take the mean absolute difference of
 * the pair's codes as one feature vector. A linear classifier then predicts the chosen factor from the feature vectors; its
 * accuracy on held-out groups is the score. A code that keeps each factor in dimensions of its own shows a small difference
 * there.
 *
 * @param encoder - Observations to codes.
 * @param sampler - Draws observations with their factors, one factor optionally fixed.
 * @param options - The key, the number of groups (default 200), pairs per group (default 16) and the reference draw.
 * @returns The held-out accuracy of the factor classifier, in [0, 1].
 * @concept disentanglement
 * @index function Beta-VAE disentanglement score by factor classification.
 * @example
 * ```ts
 * import { betaVaeScore } from 'omai-engine/explain'
 * import { uniform } from 'omai-engine/random'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two factors on three levels; the observation is the factor pair itself and the code reads it as it is.
 * const sampler = (k, n, { fixed } = {}) => {
 *   const f = toFlat(uniform(k, [n, 2])).map((u) => Math.floor(3 * u))
 *   const factors = Array.from({ length: n }, (_, i) => [f[2 * i], f[2 * i + 1]])
 *   if (fixed) for (const row of factors) row[fixed[0]] = fixed[1]
 *   return { inputs: factors, factors }
 * }
 * betaVaeScore((x) => x, sampler, { key: key(0), points: 100 }) // => 1
 * ```
 */
export function betaVaeScore(encoder: CodeEncoder, sampler: FactorSampler, options: InterventionOptions): number {
  const points = options.points ?? 200
  const pairs = options.pairs ?? 16
  const { levels } = referenceOf(encoder, sampler, options.key, options.reference ?? 1000)
  const { factor, level } = groupsOf(options.key, points, levels)
  const features = Array.from({ length: points }, (_, m) => {
    const draw = sampler(foldIn(options.key, 10 + m), 2 * pairs, { fixed: [factor[m] as number, level[m] as number] })
    const code = asTensor(encoder(asTensor(draw.inputs)))
    const first = sliceAxis(code, 0, 0, pairs)
    const second = sliceAxis(code, 0, pairs, 2 * pairs)
    return mean(abs(sub(first, second)), 0)
  })
  const x = stack(features, 0)
  const train = Math.max(2, Math.round(points * 0.6))
  const model = multinomial({ alpha: 0.01 }).fit(
    { x: sliceAxis(x, 0, 0, train), y: factor.slice(0, train) },
    { explain: false },
  )
  return model.score({ x: sliceAxis(x, 0, train, points), y: factor.slice(train) })
}

/**
 * The FactorVAE score (Kim and Mnih 2018): for each of `votes` groups choose a factor and a level, draw `pairs` observations
 * (the group size) that share it, scale every code dimension by its standard deviation over a reference draw and find the
 * dimension whose scaled variance within the group is smallest. A majority-vote classifier from that dimension to the factor
 * is learned on half the votes; its accuracy on the other half is the score. Unlike the beta-VAE score it needs no trained
 * classifier and cannot be fooled by a dimension that is merely small.
 *
 * @param encoder - Observations to codes.
 * @param sampler - Draws observations with their factors, one factor optionally fixed.
 * @param options - The key, the number of votes (default 400), the group size (`pairs`, default 50) and the reference draw.
 * @returns The held-out accuracy of the majority vote, in [0, 1].
 * @concept disentanglement
 * @index function FactorVAE disentanglement score by majority vote.
 * @example
 * ```ts
 * import { factorVaeScore } from 'omai-engine/explain'
 * import { key, uniform } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const sampler = (k, n, { fixed } = {}) => {
 *   const f = toFlat(uniform(k, [n, 2])).map((u) => Math.floor(3 * u))
 *   const factors = Array.from({ length: n }, (_, i) => [f[2 * i], f[2 * i + 1]])
 *   if (fixed) for (const row of factors) row[fixed[0]] = fixed[1]
 *   return { inputs: factors, factors }
 * }
 * factorVaeScore((x) => x, sampler, { key: key(0), points: 100 }) // => 1
 * ```
 */
export function factorVaeScore(encoder: CodeEncoder, sampler: FactorSampler, options: InterventionOptions): number {
  const votes = options.points ?? 400
  const size = options.pairs ?? 50
  if (size < 2) throw new OmaiError('value', 'factorVaeScore: a group needs at least two observations')
  const { levels, spread } = referenceOf(encoder, sampler, options.key, options.reference ?? 1000)
  const { factor, level } = groupsOf(options.key, votes, levels)
  const dimensions = (spread.shape[0] as number) ?? 0
  const winner = Array.from({ length: votes }, (_, m) => {
    const draw = sampler(foldIn(options.key, 10 + m), size, { fixed: [factor[m] as number, level[m] as number] })
    const code = div(asTensor(encoder(asTensor(draw.inputs))), spread)
    const variances = toFlat(variance(code, 0, { ddof: 1 }))
    return variances.indexOf(Math.min(...variances))
  })
  const half = Math.floor(votes / 2)
  const counts = Array.from({ length: dimensions }, () => Array.from({ length: levels.length }, () => 0))
  for (let m = 0; m < half; m++) {
    const row = counts[winner[m] as number] as number[]
    row[factor[m] as number] = (row[factor[m] as number] ?? 0) + 1
  }
  const predict = counts.map((row) => row.indexOf(Math.max(...row)))
  let right = 0
  for (let m = half; m < votes; m++) if (predict[winner[m] as number] === factor[m]) right++
  return right / (votes - half)
}
