/**
 * One-dimensional and additive regression curves with known regression functions: sine, staircase, sinc, Donoho and
 * Johnstone's Doppler, heteroscedastic and known-quantile curves for quantile regression and conformal prediction,
 * piecewise-linear functions and additive (GAM) data with known components.
 */

import { EULER_GAMMA } from '../base/index.ts'
import type {
  DatasetGenerator,
  Generated,
  GeneratorKnobs,
  NoTruthFields,
  RegressionData,
  Truth,
  TruthRecord,
} from '../data/index.ts'
import { xy } from '../data/index.ts'
import { type Distribution, gumbel, laplace, normal as normalDist, studentT } from '../dists/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  cos,
  div,
  exp,
  floor,
  full,
  item,
  less,
  log,
  maximum,
  minimum,
  mul,
  sin,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Value,
  where,
} from '../tensor/index.ts'
import { column, matrix, stamp } from './_util.ts'

/**
 * The features of a 1-D curve: uniform on `[low, high]` (sorted when `sorted`), an even grid, or (`gapped`) uniform on
 * the outer thirds of the range with none in the middle third.
 */
function inputs(k: Key, n: number, low: number, high: number, design: string): Float64Array {
  if (design === 'grid')
    return Float64Array.from({ length: n }, (_, i) => (n === 1 ? low : low + ((high - low) * i) / (n - 1)))
  if (design === 'gapped') {
    const w = high - low
    return Float64Array.from(
      uniform(k, [n], { low: 0, high: 2 / 3 }).data,
      (u) => low + (u < 1 / 3 ? u : u + 1 / 3) * w,
    )
  }
  const u = Float64Array.from(uniform(k, [n], { low, high }).data)
  return design === 'sorted' ? u.sort() : u
}

/**
 * The standardised noise of the quantile curves, with zero mean and unit variance: `gaussian` (the default for any other
 * name), `laplace`, `student-t` (3 degrees of freedom) or `gumbel`. Its quantile function and distribution function give
 * the exact quantiles and coverages of data `f(x) + s(x) e`.
 *
 * @param name - The noise.
 * @returns The distribution of `e`.
 * @index function The standardised noise distributions of the quantile curves.
 * @example
 * ```ts
 * import { noiseDistribution } from 'omai-engine/datasets'
 * import { item } from 'omai-engine/tensor'
 * item(noiseDistribution('laplace').cdf(0)) // => 0.5
 * ```
 */
export function noiseDistribution(name: string): Distribution {
  switch (name) {
    case 'laplace':
      return laplace(0, 1 / Math.SQRT2)
    case 'student-t':
      return studentT(3, 0, 1 / Math.sqrt(3))
    case 'gumbel':
      // Centred and scaled to unit variance: mean euler * beta, variance (pi beta)^2 / 6.
      return gumbel(-EULER_GAMMA * (Math.sqrt(6) / Math.PI), Math.sqrt(6) / Math.PI)
    default:
      return normalDist(0, 1)
  }
}

/**
 * Build a 1-D regression dataset `y = f(x) + s(x) e` with `e` from a standardised noise distribution, and the exact
 * truth: regression function, conditional quantiles `f(x) + s(x) F^-1(q)`, joint log density (uniform x) and the
 * Bayes error `E[s(x)^2]` (estimated on a fine grid).
 */
function curveData<E extends TruthRecord = NoTruthFields>(
  name: string,
  description: string,
  knobs: GeneratorKnobs,
  k: Key,
  f: (x: Value) => Value,
  scale: (x: Value) => Value,
  range: readonly [number, number],
  noiseName = 'gaussian',
  extra: E = {} as E,
) {
  const n = knobs['n'] as number
  const xs = inputs(foldIn(k, 0), n, range[0], range[1], (knobs['design'] as string | undefined) ?? 'uniform')
  const x = matrix(xs, n, 1)
  const noise = noiseDistribution(noiseName)
  const e = noise.sample(foldIn(k, 1), [n])
  const y = add(f(x), mul(scale(x), e))
  const grid = matrix(
    Float64Array.from({ length: 2001 }, (_, i) => range[0] + ((range[1] - range[0]) * i) / 2000),
    2001,
    1,
  )
  const s2 = Array.from((square(scale(grid)) as { data: Float64Array }).data)
  const bayes = s2.reduce((a, b) => a + b, 0) / s2.length
  const width = range[1] - range[0]
  const truth = {
    regressionFunction: f,
    quantile: (v, q) => add(f(v), mul(scale(v), item(noise.ppf(q)))),
    logProb: (v, t) => {
      const px = full([v.shape[0] ?? 0], -Math.log(width))
      if (t === undefined) return px
      const s = scale(v)
      return add(px, sub(noise.logProb(div(sub(t, f(v)), s)), log(s)))
    },
    bayesError: Math.round(bayes * 1e10) / 1e10,
    relevantFeatures: [0],
    ...(noiseName === 'gaussian' && (extra as TruthRecord)['constantScale'] !== undefined
      ? { noiseScale: (extra as TruthRecord)['constantScale'] as number }
      : {}),
    extra: { noise: noiseName, ...extra },
  } satisfies Truth
  return { data: xy(x, y, { ...stamp(name, description, knobs), featureNames: ['x'] }), truth }
}

const n1 = int(2, 100_000, { description: 'The number of rows.', default: 100, label: 'samples' })
const design = choice(['uniform', 'sorted', 'grid', 'gapped'], {
  description:
    'Where x lies: uniform draws, the same sorted, an even grid, or uniform draws with a gap in the middle third.',
  default: 'uniform',
  label: 'design of x',
})
const noiseKnob = real(0, 10, {
  description: 'The standard deviation of the Gaussian noise.',
  default: 0.1,
  label: 'noise standard deviation',
})
const constant =
  (s: number) =>
  (x: Value): Value =>
    full([x.shape[0] ?? 0], s)

/** Options of {@link curve}. */
export interface CurveOptions {
  /** The regression function, from the inputs `[n]` to the means `[n]` (tensor operations, so it can be traced). */
  readonly fn: (x: Value) => Value
  /** The range of x (default [0, 1]). */
  readonly range?: readonly [number, number]
  /**
   * Where x lies: `uniform` draws (default), the same `sorted`, an even `grid`, or `gapped` (uniform on the outer
   * thirds of the range, none in the middle third).
   */
  readonly design?: 'uniform' | 'sorted' | 'grid' | 'gapped'
  /** The number of rows (default 100). */
  readonly n?: number
  /** The standard deviation of the Gaussian noise on y (default 0.1). */
  readonly noise?: number
  /** The dataset's name (default `curve`). */
  readonly name?: string
}

/**
 * A one-dimensional regression dataset from any function: `y = fn(x) + noise e` with `e` standard normal and x placed
 * by the design, with the truth the named curves have (the regression function, the conditional quantiles, the joint
 * log density for uniform x and the Bayes error `noise²`). The named curves (`sineCurve`, `lineData`, ...) are
 * presets of the same construction.
 *
 * @param key - The random key.
 * @param options - The function, range, design, size and noise.
 * @returns The data and its truth.
 * @index dataset A noisy regression curve from any function, range and design.
 * @example
 * ```ts
 * import { curve } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * import { exp, mul, square, tensor, toFlat } from 'omai-engine/tensor'
 * const bump = curve(key(0), { fn: (x) => exp(mul(square(x), -8)), range: [-1, 1], n: 50, noise: 0.05 })
 * bump.data.x.shape // => [50, 1]
 * toFlat(bump.truth.regressionFunction?.(tensor([[0]])) ?? tensor([])) // => [1]
 * ```
 */
export function curve(key: Key, options: CurveOptions): Generated<RegressionData> {
  const range = options.range ?? [0, 1]
  const s = options.noise ?? 0.1
  const name = options.name ?? 'curve'
  const knobs: GeneratorKnobs = {
    n: options.n ?? 100,
    design: options.design ?? 'uniform',
    noise: s,
    range: [range[0], range[1]],
  }
  const f = (x: Value): Value => options.fn(column(x, 0))
  const description = `A curve on [${range[0]}, ${range[1]}] with Gaussian noise.`
  return curveData(name, description, knobs, key, f, constant(s), range, 'gaussian', { constantScale: s })
}

/** The truth of {@link sineCurve}. */
export type SineCurveTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
  }
>

/**
 * `f(x) = amplitude sin(2 pi frequency x)` on [0, 1], with Gaussian noise.
 *
 * @index dataset Noisy sine regression with known function.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { sineCurve } from 'omai-engine/datasets'
 * generate(sineCurve, { knobs: { noise: 0.5 } }).truth.bayesError // => 0.25
 * ```
 */
export const sineCurve: DatasetGenerator<RegressionData, SineCurveTruth> = {
  name: 'sineCurve',
  kind: 'regression',
  description: 'A sine wave on [0, 1] with Gaussian noise.',
  knobs: dict({
    n: n1,
    noise: noiseKnob,
    frequency: real(0.1, 50, { label: 'frequency', description: 'Cycles over [0, 1].', default: 1 }),
    amplitude: real(0, 100, { label: 'amplitude', description: 'The amplitude of the sine wave.', default: 1 }),
    design,
  }),
  generate: (k, knobs) => {
    const fr = knobs['frequency'] as number
    const amp = knobs['amplitude'] as number
    const s = knobs['noise'] as number
    const f = (x: Value): Value => mul(sin(mul(column(x, 0), 2 * Math.PI * fr)), amp)
    return curveData('sineCurve', sineCurve.description, knobs, k, f, constant(s), [0, 1], 'gaussian', {
      constantScale: s,
    })
  },
}

/** The truth of {@link lineData}. */
export type LineDataTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
    readonly coefficients: number[]
  }
>

/**
 * A straight line on [-1, 1] with Gaussian noise: `f(x) = intercept + slope x`. The ground truth of a linear regression,
 * with its coefficients in `truth.extra.coefficients` (`[intercept, slope]`), for fitting a line and watching the belief
 * about its two weights.
 *
 * @index dataset Noisy straight line.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { lineData } from 'omai-engine/datasets'
 * generate(lineData, { knobs: { intercept: 1, slope: 2 } }).truth.extra?.['coefficients'] // => [1, 2]
 * ```
 */
export const lineData: DatasetGenerator<RegressionData, LineDataTruth> = {
  name: 'lineData',
  kind: 'regression',
  description: 'A straight line on [-1, 1] with Gaussian noise: the ground truth of a linear regression.',
  knobs: dict({
    n: n1,
    noise: noiseKnob,
    intercept: real(-5, 5, { label: 'intercept', description: 'The value of the line at x = 0.', default: 0.5 }),
    slope: real(-5, 5, { label: 'slope', description: 'The slope of the line.', default: 1.5 }),
    design,
  }),
  generate: (k, knobs) => {
    const a = knobs['intercept'] as number
    const b = knobs['slope'] as number
    const s = knobs['noise'] as number
    const f = (x: Value): Value => add(mul(column(x, 0), b), a)
    return curveData('lineData', lineData.description, knobs, k, f, constant(s), [-1, 1], 'gaussian', {
      constantScale: s,
      coefficients: [a, b],
    })
  },
}

/** The truth of {@link stepCurve}. */
export type StepCurveTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
    readonly jumps: number[]
  }
>

/**
 * A staircase on [0, 1]: `f(x) = floor((steps + 1) x) / steps` (clipped), a function with jumps for testing
 * smoothers and trees.
 *
 * @index dataset Noisy staircase function.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { stepCurve } from 'omai-engine/datasets'
 * generate(stepCurve, { knobs: { steps: 2 } }).truth.extra?.['jumps'] // => [0.3333333333333333, 0.6666666666666666]
 * ```
 */
export const stepCurve: DatasetGenerator<RegressionData, StepCurveTruth> = {
  name: 'stepCurve',
  kind: 'regression',
  description: 'A staircase with equally spaced jumps on [0, 1], with Gaussian noise.',
  knobs: dict({
    n: n1,
    noise: noiseKnob,
    steps: int(1, 50, { description: 'The number of equally spaced jumps.', default: 1, label: 'jumps' }),
    design,
  }),
  generate: (k, knobs) => {
    const steps = knobs['steps'] as number
    const s = knobs['noise'] as number
    const f = (x: Value): Value => div(minimum(floor(mul(column(x, 0), steps + 1)), steps), steps)
    const jumps = Array.from({ length: steps }, (_, i) => (i + 1) / (steps + 1))
    return curveData('stepCurve', stepCurve.description, knobs, k, f, constant(s), [0, 1], 'gaussian', {
      constantScale: s,
      jumps,
    })
  },
}

/** The truth of {@link sincCurve}. */
export type SincCurveTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
  }
>

/**
 * The sinc function `sin(pi x) / (pi x)` on [-5, 5], with Gaussian noise.
 *
 * @index dataset Noisy sinc function.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { sincCurve } from 'omai-engine/datasets'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(generate(sincCurve).truth.regressionFunction?.(tensor([[0.5]])) ?? tensor([])) // => [0.6366197723675814]
 * ```
 */
export const sincCurve: DatasetGenerator<RegressionData, SincCurveTruth> = {
  name: 'sincCurve',
  kind: 'regression',
  description: 'The sinc function on [-5, 5] with Gaussian noise.',
  knobs: dict({ n: n1, noise: noiseKnob, design }),
  generate: (k, knobs) => {
    const s = knobs['noise'] as number
    const f = (x: Value): Value => {
      const t = column(x, 0)
      const safe = where(less(abs(t), 1e-12), 1e-12, t)
      return div(sin(mul(safe, Math.PI)), mul(safe, Math.PI))
    }
    return curveData('sincCurve', sincCurve.description, knobs, k, f, constant(s), [-5, 5], 'gaussian', {
      constantScale: s,
    })
  },
}

/** The truth of {@link dopplerCurve}. */
export type DopplerCurveTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
  }
>

/**
 * Donoho and Johnstone's Doppler function `sqrt(x (1 - x)) sin(2 pi (1 + e) / (x + e))`, `e = 0.05`, on [0, 1]: a
 * test of spatially adaptive smoothing.
 *
 * @index dataset Donoho-Johnstone Doppler function.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { dopplerCurve } from 'omai-engine/datasets'
 * generate(dopplerCurve, { knobs: { n: 64, design: 'grid' } }).data.x.shape // => [64, 1]
 * ```
 */
export const dopplerCurve: DatasetGenerator<RegressionData, DopplerCurveTruth> = {
  name: 'dopplerCurve',
  kind: 'regression',
  description: 'The Doppler function of Donoho and Johnstone on [0, 1] with Gaussian noise.',
  knobs: dict({
    n: n1,
    noise: real(0, 10, {
      label: 'noise standard deviation',
      description: 'The standard deviation of the Gaussian noise.',
      default: 0.05,
    }),
    design,
  }),
  generate: (k, knobs) => {
    const s = knobs['noise'] as number
    const eps = 0.05
    const f = (x: Value): Value => {
      const t = column(x, 0)
      return mul(sqrt(maximum(mul(t, sub(1, t)), 0)), sin(div(2 * Math.PI * (1 + eps), add(t, eps))))
    }
    return curveData('dopplerCurve', dopplerCurve.description, knobs, k, f, constant(s), [0, 1], 'gaussian', {
      constantScale: s,
    })
  },
}

/** The truth of {@link heteroscedastic}. */
export type HeteroscedasticTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly scale: (x: Value) => Value
  }
>

/**
 * Heteroscedastic regression: `f(x) = sin(2 pi x)` with noise standard deviation `base + slope x` on [0, 1], so the
 * conditional quantiles fan out; the truth gives every quantile and `truth.extra.scale` the noise function.
 *
 * @index dataset Regression with input-dependent noise.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { heteroscedastic } from 'omai-engine/datasets'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(generate(heteroscedastic).truth.quantile?.(tensor([[0]]), 0.5) ?? tensor([])) // => [0]
 * ```
 */
export const heteroscedastic: DatasetGenerator<RegressionData, HeteroscedasticTruth> = {
  name: 'heteroscedastic',
  kind: 'regression',
  description: 'A sine wave whose noise standard deviation grows linearly with x.',
  knobs: dict({
    n: n1,
    base: real(0.001, 10, {
      description: 'The noise standard deviation at x = 0.',
      default: 0.1,
      label: 'noise at x = 0',
    }),
    slope: real(0, 10, {
      description: 'How much the noise standard deviation grows per unit of x.',
      default: 0.5,
      label: 'noise growth per unit x',
    }),
    design,
  }),
  generate: (k, knobs) => {
    const b = knobs['base'] as number
    const sl = knobs['slope'] as number
    const f = (x: Value): Value => sin(mul(column(x, 0), 2 * Math.PI))
    const scale = (x: Value): Value => add(mul(column(x, 0), sl), b)
    return curveData('heteroscedastic', heteroscedastic.description, knobs, k, f, scale, [0, 1], 'gaussian', {
      scale,
    })
  },
}

/** The truth of {@link quantileCurves}. */
export type QuantileCurvesTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly scale: (x: Value) => Value
  }
>

/**
 * Curves with known conditional quantiles for quantile regression and conformal prediction: `y = f(x) + s(x) e` with
 * `f(x) = x sin(x)`, `s(x) = 0.2 + 0.1 x` on [0, 10] (scikit-learn's quantile regression example), and `e` Gaussian,
 * Laplace, Student t (3 degrees of freedom) or Gumbel, each standardised to unit variance. `truth.quantile(x, q)` is
 * exact.
 *
 * @index dataset Curves with known conditional quantiles.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { quantileCurves } from 'omai-engine/datasets'
 * generate(quantileCurves, { knobs: { noise: 'laplace' } }).truth.extra?.['noise'] // => 'laplace'
 * ```
 */
export const quantileCurves: DatasetGenerator<RegressionData, QuantileCurvesTruth> = {
  name: 'quantileCurves',
  kind: 'regression',
  description: 'y = x sin(x) + (0.2 + 0.1 x) e on [0, 10] with Gaussian, Laplace, Student t or Gumbel noise.',
  knobs: dict({
    n: n1,
    noise: choice(['gaussian', 'laplace', 'student-t', 'gumbel'], {
      label: 'noise distribution',
      description: 'The distribution of the noise e: Gaussian, Laplace, Student t (3) or Gumbel, all standardised.',
      default: 'gaussian',
    }),
    design,
  }),
  generate: (k, knobs) => {
    const f = (x: Value): Value => mul(column(x, 0), sin(column(x, 0)))
    const scale = (x: Value): Value => add(mul(column(x, 0), 0.1), 0.2)
    return curveData(
      'quantileCurves',
      quantileCurves.description,
      knobs,
      k,
      f,
      scale,
      [0, 10],
      knobs['noise'] as string,
      { scale },
    )
  },
}

/** The truth of {@link piecewiseLinear}. */
export type PiecewiseLinearTruth = Truth<
  NoTruthFields,
  {
    readonly noise: string
    readonly constantScale: number
    readonly knots: number[]
    readonly slopes: number[]
  }
>

/**
 * Piecewise-linear regression: a continuous function with `knots` breakpoints uniform on [0, 1] and slopes standard
 * normal, plus Gaussian noise; `truth.extra.knots` and `slopes` describe it.
 *
 * @index dataset Piecewise-linear regression data.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { piecewiseLinear } from 'omai-engine/datasets'
 * (generate(piecewiseLinear, { knobs: { knots: 3 } }).truth.extra?.['knots'] as number[]).length // => 3
 * ```
 */
export const piecewiseLinear: DatasetGenerator<RegressionData, PiecewiseLinearTruth> = {
  name: 'piecewiseLinear',
  kind: 'regression',
  description: 'A continuous piecewise-linear function with random knots and slopes, plus Gaussian noise.',
  knobs: dict({
    n: n1,
    noise: noiseKnob,
    knots: int(0, 50, {
      label: 'knots',
      description: 'The number of interior knots where the slope changes.',
      default: 3,
    }),
    design,
  }),
  generate: (k, knobs) => {
    const s = knobs['noise'] as number
    const m = knobs['knots'] as number
    const knots = Array.from(uniform(foldIn(k, 10), [m]).data).sort((a, b) => a - b)
    const slopes = Array.from(normal(foldIn(k, 11), [m + 1]).data, (v) => 3 * v)
    // f(x) = slope_0 x + sum_j (slope_{j+1} - slope_j) max(x - knot_j, 0): continuous, slope_j between knots.
    const f = (x: Value): Value => {
      const t = column(x, 0)
      let out = mul(t, slopes[0] ?? 0)
      for (const [j, kn] of knots.entries())
        out = add(out, mul(maximum(sub(t, kn), 0), (slopes[j + 1] ?? 0) - (slopes[j] ?? 0)))
      return out
    }
    return curveData('piecewiseLinear', piecewiseLinear.description, knobs, k, f, constant(s), [0, 1], 'gaussian', {
      constantScale: s,
      knots,
      slopes,
    })
  },
}

/** The component functions of {@link additiveModel}, each centred on [0, 1]. */
const COMPONENTS: readonly { readonly name: string; readonly f: (t: Value) => Value }[] = [
  { name: '2 sin(2 pi x)', f: (t) => mul(sin(mul(t, 2 * Math.PI)), 2) },
  { name: 'exp(2x) - (e^2 - 1)/2', f: (t) => sub(exp(mul(t, 2)), (Math.exp(2) - 1) / 2) },
  { name: '4 (x - 1/2)^2 - 1/3', f: (t) => sub(mul(square(sub(t, 0.5)), 4), 1 / 3) },
  { name: '2 cos(4 pi x)', f: (t) => mul(cos(mul(t, 4 * Math.PI)), 2) },
  { name: '3 (x - 1/2)', f: (t) => mul(sub(t, 0.5), 3) },
]

/** The truth of {@link additiveModel}. */
export type AdditiveModelTruth = Truth<
  NoTruthFields,
  {
    readonly components: {
      readonly feature: number
      readonly name: string
      readonly f: (v: Value) => Value
    }[]
  }
>

/**
 * Additive (GAM) data: `y = sum_j f_j(x_j) + noise` with known smooth components (sine, exponential, quadratic,
 * cosine and linear shapes, centred on [0, 1], cycling for more features) and optionally pure-noise features. The
 * truth has the regression function and each component (`truth.extra.components`), the targets of a GAM fit.
 *
 * @index dataset Additive (GAM) data with known shape functions.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { additiveModel } from 'omai-engine/datasets'
 * generate(additiveModel, { knobs: { nFeatures: 4, nInformative: 3 } }).truth.relevantFeatures // => [0, 1, 2]
 * ```
 */
export const additiveModel: DatasetGenerator<RegressionData, AdditiveModelTruth> = {
  name: 'additiveModel',
  kind: 'regression',
  description: 'y = sum of smooth univariate components of uniform features, plus Gaussian noise (a GAM).',
  knobs: dict({
    n: n1,
    nFeatures: int(1, 100, { label: 'features', description: 'The number of uniform features.', default: 4 }),
    nInformative: int(1, 100, {
      label: 'informative features',
      description: 'How many features have a non-zero component.',
      default: 4,
    }),
    noise: real(0, 10, {
      label: 'noise standard deviation',
      description: 'The standard deviation of the Gaussian noise.',
      default: 0.5,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const d = knobs['nFeatures'] as number
    const inf = Math.min(d, knobs['nInformative'] as number)
    const s = knobs['noise'] as number
    const x = uniform(foldIn(k, 0), [n, d])
    const parts = Array.from(
      { length: inf },
      (_, j) => COMPONENTS[j % COMPONENTS.length] as (typeof COMPONENTS)[number],
    )
    const component =
      (j: number) =>
      (v: Value): Value =>
        (parts[j] as (typeof COMPONENTS)[number]).f(column(v, j))
    const f = (v: Value): Value =>
      sum(
        stack(
          parts.map((_, j) => component(j)(v)),
          1,
        ),
        1,
      )
    const y = add(f(x), mul(normal(foldIn(k, 1), [n]), s))
    const truth = {
      regressionFunction: f,
      noiseScale: s,
      bayesError: s * s,
      relevantFeatures: Array.from({ length: inf }, (_, j) => j),
      logProb: (v, t) => {
        if (t === undefined) return full([v.shape[0] ?? 0], 0)
        const r = div(sub(t, f(v)), s)
        return mul(add(square(r), Math.log(2 * Math.PI) + 2 * Math.log(s)), -0.5)
      },
      extra: { components: parts.map((p, j) => ({ feature: j, name: p.name, f: component(j) })) },
    } satisfies Truth
    return { data: xy(x, y, stamp('additiveModel', additiveModel.description, knobs)), truth }
  },
}

/** The truth of {@link additiveInteraction}. */
export type AdditiveInteractionTruth = Truth<
  NoTruthFields,
  {
    readonly components: {
      readonly feature: number
      readonly name: string
      readonly f: (v: Value) => Value
    }[]
    readonly interactions: {
      readonly features: number[]
      readonly name: string
      readonly f: (v: Value) => Value
    }[]
  }
>

/**
 * Additive data with one pairwise interaction: `y = f_0(x_0) + f_1(x_1) + f_2(x_2) + strength * 4 (x_0 - 1/2)
 * (x_1 - 1/2) + noise` on uniform features, with the main effects of {@link additiveModel} and a centred product
 * for the interaction (zero mean and uncorrelated with every main effect). The truth has the regression function, the
 * components (`truth.extra.components`) and the interaction (`truth.extra.interactions`: its features and function),
 * the targets of a GA2M or GAMI-Net fit.
 *
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { additiveInteraction } from 'omai-engine/datasets'
 * generate(additiveInteraction, { knobs: { n: 20 } }).data.x.shape // => [20, 3]
 * ```
 */
export const additiveInteraction: DatasetGenerator<RegressionData, AdditiveInteractionTruth> = {
  name: 'additiveInteraction',
  kind: 'regression',
  description:
    'Three smooth main effects plus the interaction of the first two features, with Gaussian noise (a GA2M).',
  knobs: dict({
    n: n1,
    strength: real(0, 20, {
      label: 'interaction strength',
      description: 'The multiplier of the centred product of the first two features.',
      default: 2,
    }),
    noise: real(0, 10, {
      label: 'noise standard deviation',
      description: 'The standard deviation of the Gaussian noise.',
      default: 0.2,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const strength = knobs['strength'] as number
    const s = knobs['noise'] as number
    const x = uniform(foldIn(k, 0), [n, 3])
    const component =
      (j: number) =>
      (v: Value): Value =>
        (COMPONENTS[j] as (typeof COMPONENTS)[number]).f(column(v, j))
    const interaction = (v: Value): Value => mul(mul(sub(column(v, 0), 0.5), sub(column(v, 1), 0.5)), 4 * strength)
    const f = (v: Value): Value =>
      add(
        sum(
          stack(
            [0, 1, 2].map((j) => component(j)(v)),
            1,
          ),
          1,
        ),
        interaction(v),
      )
    const y = add(f(x), mul(normal(foldIn(k, 1), [n]), s))
    const truth = {
      regressionFunction: f,
      noiseScale: s,
      bayesError: s * s,
      relevantFeatures: [0, 1, 2],
      logProb: (v, t) => {
        if (t === undefined) return full([v.shape[0] ?? 0], 0)
        const r = div(sub(t, f(v)), s)
        return mul(add(square(r), Math.log(2 * Math.PI) + 2 * Math.log(s)), -0.5)
      },
      extra: {
        components: [0, 1, 2].map((j) => ({
          feature: j,
          name: (COMPONENTS[j] as (typeof COMPONENTS)[number]).name,
          f: component(j),
        })),
        interactions: [{ features: [0, 1], name: `${4 * strength} (x0 - 1/2)(x1 - 1/2)`, f: interaction }],
      },
    } satisfies Truth
    return { data: xy(x, y, stamp('additiveInteraction', additiveInteraction.description, knobs)), truth }
  },
}

/** The functions of {@link kanFunctions}: each with its input dimension, formula, smallest network and symbolic structure. */
const KAN_FUNCTIONS: Readonly<
  Record<
    string,
    {
      readonly d: number
      readonly formula: string
      readonly minimalWidths: readonly number[]
      readonly edges: readonly {
        readonly layer: number
        readonly from: number
        readonly to: number
        readonly name: string
      }[]
      readonly f: (x: Value) => Value
    }
  >
> = {
  'exp-sin-square': {
    d: 2,
    formula: 'exp(sin(pi x0) + x1^2)',
    minimalWidths: [2, 1, 1],
    edges: [
      { layer: 0, from: 0, to: 0, name: 'sin' },
      { layer: 0, from: 1, to: 0, name: 'x^2' },
      { layer: 1, from: 0, to: 0, name: 'exp' },
    ],
    f: (x) => exp(add(sin(mul(column(x, 0), Math.PI)), square(column(x, 1)))),
  },
  multiplication: {
    d: 2,
    formula: 'x0 x1 = ((x0 + x1)^2 - (x0 - x1)^2) / 4',
    minimalWidths: [2, 2, 1],
    edges: [
      { layer: 1, from: 0, to: 0, name: 'x^2' },
      { layer: 1, from: 1, to: 0, name: 'x^2' },
    ],
    f: (x) => mul(column(x, 0), column(x, 1)),
  },
  'ring-sums': {
    d: 4,
    formula: 'exp((sin(pi (x0^2 + x1^2)) + sin(pi (x2^2 + x3^2))) / 2)',
    minimalWidths: [4, 4, 2, 1],
    edges: [],
    f: (x) =>
      exp(
        mul(
          add(
            sin(mul(add(square(column(x, 0)), square(column(x, 1))), Math.PI)),
            sin(mul(add(square(column(x, 2)), square(column(x, 3))), Math.PI)),
          ),
          0.5,
        ),
      ),
  },
}

/** The truth of {@link kanFunctions}. */
export type KanFunctionsTruth = Truth<
  NoTruthFields,
  {
    readonly formula: string
    readonly minimalWidths: number[]
    readonly edges: {
      readonly layer: number
      readonly from: number
      readonly to: number
      readonly name: string
    }[]
  }
>

/**
 * The regression problems of the Kolmogorov-Arnold paper, with their structure as truth: `exp-sin-square`,
 * `exp(sin(pi x0) + x1^2)` (a [2, 1, 1] network suffices: a sine and a square into one node, then an exponential),
 * `multiplication`, `x0 x1` (needs [2, 2, 1]), and `ring-sums`, `exp((sin(pi (x0^2 + x1^2)) + sin(pi (x2^2 + x3^2))) / 2)`
 * on four inputs ([4, 4, 2, 1]). Inputs are uniform on `[-1, 1]`; `truth.extra` has the formula, the smallest network that
 * represents it (`minimalWidths`) and the edges' symbolic names where they are determined (`edges`: layer, source, target
 * and function, up to the affine freedom `a f(b x + c) + d`).
 *
 * @index dataset Regression problems from the KAN paper.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { kanFunctions } from 'omai-engine/datasets'
 * generate(kanFunctions, { knobs: { function: 'multiplication', n: 8 } }).truth.extra?.['minimalWidths'] // => [2, 2, 1]
 * ```
 */
export const kanFunctions: DatasetGenerator<RegressionData, KanFunctionsTruth> = {
  name: 'kanFunctions',
  kind: 'regression',
  description:
    'The regression functions of the Kolmogorov-Arnold paper on uniform inputs, with their structure as truth.',
  knobs: dict({
    n: n1,
    function: choice(Object.keys(KAN_FUNCTIONS), {
      label: 'function',
      description: 'Which function of the paper: exp-sin-square, multiplication or ring-sums.',
      default: 'exp-sin-square',
    }),
    noise: real(0, 10, {
      label: 'noise standard deviation',
      description: 'The standard deviation of the Gaussian noise.',
      default: 0,
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const s = knobs['noise'] as number
    const spec = KAN_FUNCTIONS[knobs['function'] as string] as (typeof KAN_FUNCTIONS)[string]
    const x = uniform(foldIn(k, 0), [n, spec.d], { low: -1, high: 1 })
    const y = add(spec.f(x), mul(normal(foldIn(k, 1), [n]), s))
    const truth = {
      regressionFunction: spec.f,
      noiseScale: s,
      bayesError: s * s,
      relevantFeatures: Array.from({ length: spec.d }, (_, j) => j),
      logProb: (v, t) => {
        if (t === undefined || s === 0) return full([v.shape[0] ?? 0], 0)
        const r = div(sub(t, spec.f(v)), s)
        return mul(add(square(r), Math.log(2 * Math.PI) + 2 * Math.log(s)), -0.5)
      },
      extra: {
        formula: spec.formula,
        minimalWidths: [...spec.minimalWidths],
        edges: spec.edges.map((e) => ({ ...e })),
      },
    } satisfies Truth
    return { data: xy(x, y, stamp('kanFunctions', kanFunctions.description, knobs)), truth }
  },
}
