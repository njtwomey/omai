/**
 * Latent-factor generators with their factors as truth: independent non-Gaussian sources mixed linearly (for
 * independent component analysis), two views of a shared latent signal (for canonical correlation and partial least
 * squares), sparse features with importances (the toy model of superposition), sparse non-negative codes written
 * into a lower-dimensional space through a dictionary of unit directions (what a sparse autoencoder must recover), and
 * signals with exactly `nonzeros` signed atoms each over a unit-norm dictionary (what dictionary learning and sparse
 * coding must recover).
 */

import { type DatasetGenerator, type NoTruthFields, type RegressionData, type Truth, xy } from '../data/index.ts'
import { inv, sqrtm, svdvals } from '../numerics/linalg/index.ts'
import { foldIn, laplace, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { add, concat, eye, matmul, mul, type Tensor, tanh, toFlat, transpose, type Value } from '../tensor/index.ts'
import { matrix, stamp } from './_util.ts'

/** The source signals of {@link mixedSources}. */
export type SourceKind = 'laplace' | 'uniform' | 'sawtooth' | 'sine'

/** The truth of {@link mixedSources}. */
export type MixedSourcesTruth = Truth<
  {
    readonly sources: Tensor
  },
  {
    readonly mixing: Tensor<'float64'>
    readonly unmixing: Value
    readonly kind: SourceKind
  }
>

/**
 * Independent sources mixed linearly: `x = A s (+ noise)`, with unit-variance non-Gaussian sources (Laplace, uniform,
 * sawtooth or sine waves of different frequencies) and a random mixing matrix. Features are the mixtures and the
 * targets the sources, so a recovery can be scored; the truth has the sources, the mixing matrix and its inverse
 * (`mixing` and `unmixing`), and the sources' kind (non-Gaussian sources are what make the mixing identifiable, up to
 * order, sign and scale).
 *
 * @index dataset Linearly mixed independent sources.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { mixedSources } from 'omai-engine/datasets'
 * generate(mixedSources, { knobs: { n: 20, sources: 3 } }).data.x.shape // => [20, 3]
 * ```
 */
export const mixedSources: DatasetGenerator<RegressionData, MixedSourcesTruth> = {
  name: 'mixedSources',
  kind: 'regression',
  description: 'Independent non-Gaussian sources mixed by a random matrix, the sources and the mixing as truth.',
  knobs: dict({
    n: int(2, 10_000_000, { label: 'samples', description: 'The number of observations.', default: 1000 }),
    sources: int(2, 50, {
      label: 'sources',
      description: 'The number of independent sources (and of mixtures).',
      default: 3,
    }),
    kind: choice(['laplace', 'uniform', 'sawtooth', 'sine'], {
      label: 'source kind',
      description: 'The distribution or waveform of the sources.',
      default: 'laplace',
    }),
    noise: real(0, 5, {
      label: 'noise standard deviation',
      description: 'Gaussian noise added to the mixtures.',
      default: 0,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const m = knobs['sources'] as number
    const kind = knobs['kind'] as SourceKind
    const s = new Float64Array(n * m)
    for (let j = 0; j < m; j++) {
      const kj = foldIn(foldIn(k, 0), j)
      const column =
        kind === 'laplace'
          ? Array.from(laplace(kj, [n], 0, 1 / Math.SQRT2).data)
          : kind === 'uniform'
            ? Array.from(uniform(kj, [n], { low: -Math.sqrt(3), high: Math.sqrt(3) }).data)
            : kind === 'sawtooth'
              ? Array.from({ length: n }, (_, i) => Math.sqrt(3) * (2 * (((i * (j + 2)) / 29) % 1) - 1))
              : Array.from({ length: n }, (_, i) => Math.SQRT2 * Math.sin((2 * Math.PI * i * (j + 1.37)) / 41))
      for (let i = 0; i < n; i++) s[i * m + j] = column[i] ?? 0
    }
    // A mixing matrix with well separated singular values: random draws until the condition number is moderate.
    let a = normal(foldIn(k, 1), [m, m])
    for (let attempt = 0; attempt < 50; attempt++) {
      const sv = toFlat(svdvals(a))
      if ((sv[0] ?? 1) / Math.max(sv[sv.length - 1] ?? 1e-12, 1e-12) < 10) break
      a = normal(foldIn(foldIn(k, 2), attempt), [m, m])
    }
    const mix = matmul(matrix(s, n, m), transpose(a))
    const sd = knobs['noise'] as number
    const noise = normal(foldIn(k, 3), [n, m]).data
    const x = Float64Array.from(toFlat(mix), (v, i) => v + sd * (noise[i] ?? 0))
    return {
      data: xy(matrix(x, n, m), matrix(s, n, m), {
        ...stamp('mixedSources', mixedSources.description, knobs),
        featureNames: Array.from({ length: m }, (_, i) => `mixture${i}`),
        targetNames: Array.from({ length: m }, (_, i) => `source${i}`),
      }),
      truth: {
        noiseScale: sd,
        latents: { sources: matrix(s, n, m) },
        extra: { mixing: a, unmixing: inv(a), kind },
      },
    }
  },
}

/** The truth of {@link twoViews}. */
export type TwoViewsTruth = Truth<
  {
    readonly shared: Tensor<'float64'>
    readonly privateA?: Value
    readonly privateB?: Value
  },
  {
    readonly loadingsA: Tensor<'float64'>
    readonly loadingsB: Tensor<'float64'>
    readonly privateLoadingsA?: Tensor<'float64'>
    readonly privateLoadingsB?: Tensor<'float64'>
    readonly canonicalCorrelations?: number[]
    readonly noise: number
    readonly privateScale: number
  }
>

/**
 * Two views of shared latent signals: `z ~ N(0, I)` with `latent` dimensions, a view of `viewA` features and a view of
 * `viewB` features, each the shared signal mixed in plus its own private signal, the private parts independent between the
 * views. A view's private signal is isotropic noise of standard deviation `noise` and, when `privateA` or `privateB` is
 * positive, that many private factors `N(0, I)` of scale `privateScale` with loading directions of their own: the nuisance
 * directions that a method looking for what the views share must ignore. `mixing: 'linear'` is `A z + C p + noise`;
 * `'mlp'` passes `(z, p)` through a fixed random one-hidden-layer tanh network, so the views are nonlinear in the factors
 * (the canonical correlations of the truth are then those of the linear part alone and are not given). Features are the first view
 * and targets the second. The truth has the factors (`shared`, `privateA`, `privateB`), the loadings of the shared and private
 * factors, and for linear mixing the population canonical correlations (the singular values of the whitened
 * cross-covariance), against which CCA's estimates and PLS's covariance directions can be compared.
 *
 * @index dataset Two views of shared latent signals.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { twoViews } from 'omai-engine/datasets'
 * generate(twoViews, { knobs: { n: 10, latent: 1, viewA: 3, viewB: 2 } }).data.y.shape // => [10, 2]
 * generate(twoViews, { knobs: { n: 10, privateA: 2, privateB: 1 } }).truth.latents?.['privateA']?.shape // => [10, 2]
 * ```
 */
export const twoViews: DatasetGenerator<RegressionData, TwoViewsTruth> = {
  name: 'twoViews',
  kind: 'regression',
  description:
    'Two views driven by shared latent signals plus private factors and noise, with the canonical correlations known.',
  knobs: dict({
    n: int(2, 10_000_000, { label: 'samples', description: 'The number of observations.', default: 1000 }),
    latent: int(1, 20, { label: 'shared factors', description: 'The number of shared latent signals.', default: 2 }),
    viewA: int(1, 200, {
      label: 'features in the first view',
      description: 'The dimension of the first view.',
      default: 5,
    }),
    viewB: int(1, 200, {
      label: 'features in the second view',
      description: 'The dimension of the second view.',
      default: 4,
    }),
    noise: real(0.01, 10, {
      label: 'private noise',
      description: 'The standard deviation of each view’s private noise.',
      default: 1,
    }),
    privateA: int(0, 20, {
      label: 'private factors of the first view',
      description: 'Latent factors that only the first view sees, each with a loading direction of its own.',
      default: 0,
    }),
    privateB: int(0, 20, {
      label: 'private factors of the second view',
      description: 'Latent factors that only the second view sees, each with a loading direction of its own.',
      default: 0,
    }),
    privateScale: real(0, 20, {
      label: 'private factor scale',
      description: 'The standard deviation of the private factors, relative to the shared ones.',
      default: 1,
    }),
    mixing: choice(['linear', 'mlp'], {
      label: 'mixing',
      description: 'A linear map of the factors, or a fixed random one-hidden-layer tanh network.',
      default: 'linear',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const r = knobs['latent'] as number
    const da = knobs['viewA'] as number
    const db = knobs['viewB'] as number
    const sd = knobs['noise'] as number
    const qa = knobs['privateA'] as number
    const qb = knobs['privateB'] as number
    const scale = knobs['privateScale'] as number
    const nonlinear = knobs['mixing'] === 'mlp'
    const z = normal(foldIn(k, 0), [n, r])
    const a = normal(foldIn(k, 1), [da, r])
    const b = normal(foldIn(k, 2), [db, r])
    const na = normal(foldIn(k, 3), [n, da])
    const nb = normal(foldIn(k, 4), [n, db])
    const pa = qa > 0 ? mul(normal(foldIn(k, 5), [n, qa]), scale) : undefined
    const pb = qb > 0 ? mul(normal(foldIn(k, 6), [n, qb]), scale) : undefined
    // The loading directions of the private factors; the factors above already carry their scale.
    const ca = qa > 0 ? normal(foldIn(k, 7), [da, qa]) : undefined
    const cb = qb > 0 ? normal(foldIn(k, 8), [db, qb]) : undefined
    const view = (
      shared: Value,
      loadings: Value,
      own: Value | undefined,
      directions: Value | undefined,
      dim: number,
      stream: number,
    ): Value => {
      if (nonlinear) {
        const inputs = own === undefined ? shared : concat([shared, own], 1)
        const width = inputs.shape[1] ?? 1
        const hidden = 2 * dim
        const w1 = mul(normal(foldIn(k, stream), [hidden, width]), 1 / Math.sqrt(width))
        const w2 = mul(normal(foldIn(k, stream + 1), [dim, hidden]), 1 / Math.sqrt(hidden))
        return matmul(tanh(matmul(inputs, transpose(w1))), transpose(w2))
      }
      const signal = matmul(shared, transpose(loadings))
      return own === undefined || directions === undefined ? signal : add(signal, matmul(own, transpose(directions)))
    }
    const xa = add(view(z, a, pa, ca, da, 9), mul(na, sd))
    const xb = add(view(z, b, pb, cb, db, 11), mul(nb, sd))
    // Population covariances: Saa = A A^T + C C^T scale^2 + sd^2 I (likewise Sbb), Sab = A B^T; the private factors are
    // independent between the views, so only the shared loadings enter the cross-covariance.
    const covariance = (loadings: Value, directions: Value | undefined, dim: number): Value => {
      const shared = matmul(loadings, transpose(loadings))
      const own =
        directions === undefined ? shared : add(shared, mul(matmul(directions, transpose(directions)), scale * scale))
      return add(own, mul(eye(dim), sd * sd))
    }
    const white = matmul(
      matmul(inv(sqrtm(covariance(a, ca, da))), matmul(a, transpose(b))),
      inv(sqrtm(covariance(b, cb, db))),
    )
    const correlations = toFlat(svdvals(white)).slice(0, Math.min(r, da, db))
    return {
      data: xy(xa, xb, {
        ...stamp('twoViews', twoViews.description, knobs),
        featureNames: Array.from({ length: da }, (_, i) => `a${i}`),
        targetNames: Array.from({ length: db }, (_, i) => `b${i}`),
      }),
      truth: {
        latents: {
          shared: z,
          ...(pa === undefined ? {} : { privateA: pa }),
          ...(pb === undefined ? {} : { privateB: pb }),
        },
        extra: {
          loadingsA: a,
          loadingsB: b,
          ...(ca === undefined ? {} : { privateLoadingsA: ca }),
          ...(cb === undefined ? {} : { privateLoadingsB: cb }),
          ...(nonlinear ? {} : { canonicalCorrelations: correlations }),
          noise: sd,
          privateScale: scale,
        },
      },
    }
  },
}

/** The truth of {@link toySuperposition}. */
export type ToySuperpositionTruth = Truth<
  NoTruthFields,
  {
    readonly importance: number[]
    readonly sparsity: number
    readonly activeProbability: number
    readonly weightedLoss: (reconstruction: ArrayLike<number>) => number
    readonly meanSquare: number
  }
>

/**
 * The toy model of superposition: `features` independent sparse features, each zero with probability `sparsity` and
 * otherwise uniform on [0, 1], with importances that decay geometrically (feature `i` has weight `decay^i`). The
 * dataset is an autoencoding problem: features are the vectors and targets the same vectors. The truth has the
 * importances, the feature probabilities, and the importance-weighted loss of a given reconstruction.
 *
 * @index dataset Toy model of superposition data.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { toySuperposition } from 'omai-engine/datasets'
 * (generate(toySuperposition, { knobs: { features: 4, decay: 0.5 } }).truth.extra?.['importance'] as number[]).slice(0, 3) // => [1, 0.5, 0.25]
 * ```
 */
export const toySuperposition: DatasetGenerator<RegressionData, ToySuperpositionTruth> = {
  name: 'toySuperposition',
  kind: 'regression',
  description: 'Sparse features with importances for autoencoders squeezing more features than dimensions.',
  knobs: dict({
    n: int(1, 10_000_000, { label: 'samples', description: 'The number of vectors.', default: 2000 }),
    features: int(2, 1000, { label: 'features', description: 'The number of features.', default: 20 }),
    sparsity: real(0, 1, {
      label: 'sparsity',
      description: 'The chance that a feature is zero in a vector.',
      default: 0.9,
    }),
    decay: real(0.01, 1, { label: 'importance decay', description: 'Feature i has importance decay^i.', default: 0.9 }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const m = knobs['features'] as number
    const sparsity = knobs['sparsity'] as number
    const importance = Array.from({ length: m }, (_, i) => (knobs['decay'] as number) ** i)
    const u = uniform(foldIn(k, 0), [n, m]).data
    const v = uniform(foldIn(k, 1), [n, m]).data
    const x = Float64Array.from(u, (a, i) => (a < sparsity ? 0 : (v[i] ?? 0)))
    const weighted = (reconstruction: ArrayLike<number>): number => {
      let total = 0
      for (let i = 0; i < n * m; i++) total += (importance[i % m] ?? 0) * ((x[i] ?? 0) - (reconstruction[i] ?? 0)) ** 2
      return total / n
    }
    return {
      data: xy(matrix(x, n, m), matrix(x, n, m), { ...stamp('toySuperposition', toySuperposition.description, knobs) }),
      truth: {
        extra: {
          importance,
          sparsity,
          activeProbability: 1 - sparsity,
          weightedLoss: weighted,
          meanSquare: weighted(new Float64Array(n * m)),
        },
      },
    }
  },
}

/** The truth of {@link sparseDictionary}. */
export type SparseDictionaryTruth = Truth<
  {
    readonly codes: Tensor
  },
  {
    readonly dictionary: number[][]
    readonly sparsity: number
    readonly coherence: number
  }
>

/**
 * Sparse codes through a dictionary: `features` unit-norm directions in `dim` dimensions (rows of the dictionary), and
 * vectors `x = sum_j c_j d_j (+ noise)` whose codes are zero with probability `sparsity` and otherwise uniform on
 * [0.5, 1.5]. This is the setting sparse autoencoders and dictionary learning are asked to invert. Features are the
 * vectors and targets the codes; the truth has the codes (latent `codes`), the dictionary (rows, as `dictionary`), the
 * sparsity and the largest cosine between two dictionary directions (how close to orthogonal the plant is).
 *
 * @index dataset Sparse codes through a dictionary.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { sparseDictionary } from 'omai-engine/datasets'
 * generate(sparseDictionary, { knobs: { n: 5, features: 3, dim: 4 } }).data.x.shape // => [5, 4]
 * ```
 */
export const sparseDictionary: DatasetGenerator<RegressionData, SparseDictionaryTruth> = {
  name: 'sparseDictionary',
  kind: 'regression',
  description: 'Sparse non-negative codes written through a dictionary of unit directions, with the dictionary known.',
  knobs: dict({
    n: int(1, 10_000_000, { label: 'samples', description: 'The number of vectors.', default: 2000 }),
    features: int(1, 1000, { label: 'features', description: 'The number of dictionary directions.', default: 6 }),
    dim: int(1, 1000, { label: 'dimension', description: 'The dimension the directions live in.', default: 8 }),
    sparsity: real(0, 1, {
      label: 'sparsity',
      description: 'The chance that a code is zero in a vector.',
      default: 0.85,
    }),
    noise: real(0, 10, { label: 'noise', description: 'The standard deviation of the added noise.', default: 0 }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const m = knobs['features'] as number
    const d = knobs['dim'] as number
    const sparsity = knobs['sparsity'] as number
    const sd = knobs['noise'] as number
    const raw = normal(foldIn(k, 0), [m, d]).data
    const dictionary = Array.from({ length: m }, (_, j) => {
      const row = Array.from({ length: d }, (_, q) => raw[j * d + q] ?? 0)
      const norm = Math.hypot(...row) || 1
      return row.map((v) => v / norm)
    })
    const u = uniform(foldIn(k, 1), [n, m]).data
    const v = uniform(foldIn(k, 2), [n, m]).data
    const eps = normal(foldIn(k, 3), [n, d]).data
    const codes = Float64Array.from(u, (a, i) => (a < sparsity ? 0 : 0.5 + (v[i] ?? 0)))
    const x = new Float64Array(n * d)
    for (let i = 0; i < n; i++)
      for (let q = 0; q < d; q++) {
        let acc = sd * (eps[i * d + q] ?? 0)
        for (let j = 0; j < m; j++) acc += (codes[i * m + j] ?? 0) * (dictionary[j]?.[q] ?? 0)
        x[i * d + q] = acc
      }
    let coherence = 0
    for (let a = 0; a < m; a++)
      for (let b = a + 1; b < m; b++) {
        let dot = 0
        for (let q = 0; q < d; q++) dot += (dictionary[a]?.[q] ?? 0) * (dictionary[b]?.[q] ?? 0)
        coherence = Math.max(coherence, Math.abs(dot))
      }
    return {
      data: xy(matrix(x, n, d), matrix(codes, n, m), {
        ...stamp('sparseDictionary', sparseDictionary.description, knobs),
      }),
      truth: { latents: { codes: matrix(codes, n, m) }, extra: { dictionary, sparsity, coherence } },
    }
  },
}

/** The truth of {@link sparseCodedSignal}. */
export type SparseCodedSignalTruth = Truth<
  {
    readonly codes: Tensor
  },
  {
    readonly dictionary: number[][]
    readonly supports: number[][]
    readonly nonzeros: number
    readonly coherence: number
  }
>

/**
 * Sparse coded signals (the plant of dictionary learning, as scikit-learn's `make_sparse_coded_signal`): a dictionary
 * of `components` unit-norm atoms in `dim` dimensions (rows), and signals `x = sum_j c_j d_j (+ noise)` each built from
 * exactly `nonzeros` distinct atoms whose coefficients have magnitude uniform on [0.5, 1.5], with random signs or all
 * positive. Features are the signals and targets the codes; the truth has the codes (latent `codes`), the dictionary
 * (rows, as `dictionary`), the supports (one list of atom indices per signal), the number of nonzeros and the mutual
 * coherence of the dictionary, which decides how many atoms per signal can be recovered.
 *
 * @index dataset Signals of a few atoms each over a unit-norm dictionary, codes and dictionary as truth.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { sparseCodedSignal } from 'omai-engine/datasets'
 * const g = generate(sparseCodedSignal, { knobs: { n: 5, components: 6, dim: 8, nonzeros: 2 } })
 * [g.data.x.shape, (g.truth.extra?.['supports'] as number[][])[0]?.length] // => [[5, 8], 2]
 * ```
 */
export const sparseCodedSignal: DatasetGenerator<RegressionData, SparseCodedSignalTruth> = {
  name: 'sparseCodedSignal',
  kind: 'regression',
  description: 'Signals of exactly k signed atoms each over a unit-norm dictionary, codes and dictionary as truth.',
  knobs: dict({
    n: int(1, 10_000_000, { label: 'samples', description: 'The number of signals.', default: 300 }),
    components: int(1, 1000, { label: 'atoms', description: 'The number of dictionary atoms.', default: 10 }),
    dim: int(1, 1000, { label: 'dimension', description: 'The dimension the atoms live in.', default: 20 }),
    nonzeros: int(1, 1000, { label: 'nonzeros', description: 'The atoms in each signal.', default: 2 }),
    noise: real(0, 10, { label: 'noise', description: 'The standard deviation of the added noise.', default: 0 }),
    signs: choice(['signed', 'positive'] as const, {
      label: 'signs',
      description: 'Whether coefficients take random signs or are all positive.',
      default: 'signed',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const m = knobs['components'] as number
    const d = knobs['dim'] as number
    const nonzeros = Math.min(knobs['nonzeros'] as number, m)
    const sd = knobs['noise'] as number
    const signed = knobs['signs'] === 'signed'
    const raw = normal(foldIn(k, 0), [m, d]).data
    const dictionary = Array.from({ length: m }, (_, j) => {
      const row = Array.from({ length: d }, (_, q) => raw[j * d + q] ?? 0)
      const norm = Math.hypot(...row) || 1
      return row.map((v) => v / norm)
    })
    const u = uniform(foldIn(k, 1), [n, m]).data
    const magnitude = uniform(foldIn(k, 2), [n, m]).data
    const sign = uniform(foldIn(k, 3), [n, m]).data
    const eps = normal(foldIn(k, 4), [n, d]).data
    const codes = new Float64Array(n * m)
    const supports: number[][] = []
    for (let i = 0; i < n; i++) {
      // The atoms with the smallest uniform draws: a uniformly random support of exactly `nonzeros` atoms.
      const chosen = Array.from({ length: m }, (_, j) => j)
        .sort((a, b) => (u[i * m + a] ?? 0) - (u[i * m + b] ?? 0) || a - b)
        .slice(0, nonzeros)
        .sort((a, b) => a - b)
      supports.push(chosen)
      for (const j of chosen)
        codes[i * m + j] = (0.5 + (magnitude[i * m + j] ?? 0)) * (signed && (sign[i * m + j] ?? 0) < 0.5 ? -1 : 1)
    }
    const x = new Float64Array(n * d)
    for (let i = 0; i < n; i++)
      for (let q = 0; q < d; q++) {
        let acc = sd * (eps[i * d + q] ?? 0)
        for (const j of supports[i] ?? []) acc += (codes[i * m + j] ?? 0) * (dictionary[j]?.[q] ?? 0)
        x[i * d + q] = acc
      }
    let coherence = 0
    for (let a = 0; a < m; a++)
      for (let b = a + 1; b < m; b++) {
        let dot = 0
        for (let q = 0; q < d; q++) dot += (dictionary[a]?.[q] ?? 0) * (dictionary[b]?.[q] ?? 0)
        coherence = Math.max(coherence, Math.abs(dot))
      }
    return {
      data: xy(matrix(x, n, d), matrix(codes, n, m), {
        ...stamp('sparseCodedSignal', sparseCodedSignal.description, knobs),
      }),
      truth: { latents: { codes: matrix(codes, n, m) }, extra: { dictionary, supports, nonzeros, coherence } },
    }
  },
}
