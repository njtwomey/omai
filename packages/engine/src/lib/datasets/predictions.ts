/**
 * Synthetic model outputs and outcomes with known structure: predicted probabilities with a chosen miscalibration
 * (over- or under-confidence, bias) for calibration metrics and recalibration, and survival data with known hazards
 * (Weibull or exponential proportional hazards, log-normal accelerated failure time) under censoring and late entry.
 */

import { OmaiError, softmaxOf } from '../base/index.ts'
import {
  type ClassificationData,
  type DatasetGenerator,
  type RegressionData,
  type Truth,
  xy,
  xyClasses,
} from '../data/index.ts'
import { ddot } from '../numerics/linalg/index.ts'
import { ndtr } from '../numerics/special/index.ts'
import { dirichlet, exponential, foldIn, type Key, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  div,
  exp,
  full,
  greater,
  item,
  lessEqual,
  log,
  matmul,
  maximum,
  mean,
  minimum,
  mod,
  mul,
  neg,
  nonzero,
  pow,
  reshape,
  sqrt,
  stack,
  sub,
  type Tensor,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { labels, matrix, numbered, stamp } from './_util.ts'

/** The calibration distortions of {@link miscalibratedPredictions}. */
export type Distortion = 'calibrated' | 'overconfident' | 'underconfident' | 'shifted'

/** The truth of {@link miscalibratedPredictions}. */
export type MiscalibratedPredictionsTruth = Truth<
  {
    readonly trueProbabilities: Tensor
  },
  {
    readonly distortion: Distortion
    readonly strength: number
    readonly expectedCalibrationError: () => number
    readonly distort: (p: readonly number[]) => number[]
    readonly output: string
    readonly temperature: number | undefined
  }
>

/**
 * Model outputs with known miscalibration, for calibration metrics and recalibration methods: true class
 * probabilities drawn from a Dirichlet, labels drawn from them, and reported probabilities the true ones distorted in
 * log space (`overconfident`: log probabilities multiplied by `strength`, sharpening them; `underconfident`: divided by
 * it, flattening them; `shifted`: class 0's log probability raised by `log(strength)`). Features are the reported probabilities, or with `output: 'logits'` the logits behind them
 * (centred to sum to zero); the truth has the true probabilities, the distortion, the temperature that dividing the logits by recovers
 * the true probabilities (`extra.temperature`; none for a shift) and the population expected calibration error estimated on
 * 100000 fresh draws with 15 bins.
 *
 * @index dataset Predictions with known miscalibration.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { miscalibratedPredictions } from 'omai-engine/datasets'
 * generate(miscalibratedPredictions, { knobs: { classes: 3, n: 10 } }).data.x.shape // => [10, 3]
 * ```
 */
export const miscalibratedPredictions: DatasetGenerator<ClassificationData, MiscalibratedPredictionsTruth> = {
  name: 'miscalibratedPredictions',
  kind: 'classification',
  description: 'Reported class probabilities that distort the true ones, with the labels drawn from the truth.',
  knobs: dict({
    n: int(1, 10_000_000, { label: 'samples', description: 'The number of predictions.', default: 5000 }),
    classes: int(2, 100, { label: 'classes', description: 'The number of classes.', default: 2 }),
    distortion: choice(['calibrated', 'overconfident', 'underconfident', 'shifted'], {
      label: 'distortion',
      description: 'How the reported probabilities distort the true ones.',
      default: 'overconfident',
    }),
    strength: real(1, 10, {
      description: 'The temperature factor (over- or underconfidence) or the size of the shift.',
      default: 2,
      label: 'temperature factor or shift size',
    }),
    output: choice(['probabilities', 'logits'], {
      label: 'output',
      description:
        'Whether the features are the reported probabilities or the logits behind them (centred to sum to zero).',
      default: 'probabilities',
    }),
    concentration: real(0.01, 100, {
      description: 'The Dirichlet concentration of the true probabilities: low values give confident truths.',
      default: 1,
      label: 'Dirichlet concentration of the true probabilities',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const kc = knobs['classes'] as number
    const strength = knobs['strength'] as number
    const distortion = knobs['distortion'] as Distortion
    const distort = (p: readonly number[]): number[] => {
      const logits = p.map((v) => Math.log(Math.max(v, 1e-300)))
      if (distortion === 'overconfident') return softmaxOf(logits.map((v) => v * strength))
      if (distortion === 'underconfident') return softmaxOf(logits.map((v) => v / strength))
      if (distortion === 'shifted') return softmaxOf(logits.map((v, c) => (c === 0 ? v + Math.log(strength) : v)))
      return [...p]
    }
    const draw = (key: Key, m: number) => {
      const truth = dirichlet(foldIn(key, 0), new Array<number>(kc).fill(knobs['concentration'] as number), m).data
      const u = uniform(foldIn(key, 1), [m]).data
      const y: number[] = []
      const reported: number[] = []
      for (let i = 0; i < m; i++) {
        const p = Array.from(truth.subarray(i * kc, (i + 1) * kc))
        let acc = 0
        let c = kc - 1
        for (const [j, pj] of p.entries()) {
          acc += pj
          if ((u[i] ?? 1) < acc) {
            c = j
            break
          }
        }
        y.push(c)
        reported.push(...distort(p))
      }
      return { truth, y, reported }
    }
    const sample = draw(foldIn(k, 0), n)
    const asLogits = knobs['output'] === 'logits'
    // The logits behind reported probabilities, each row centred to sum to zero (the softmax does not see the shift).
    const features = (reported: readonly number[]): Tensor => {
      const probabilities = matrix(reported, n, kc)
      if (!asLogits) return probabilities
      const logs = log(maximum(probabilities, 1e-300))
      return sub(logs, mean(logs, 1, true)) as Tensor
    }
    // The temperature that dividing the logits by recovers the true probabilities (none for a shift).
    const temperature =
      distortion === 'overconfident'
        ? strength
        : distortion === 'underconfident'
          ? 1 / strength
          : distortion === 'calibrated'
            ? 1
            : undefined
    // Population ECE (top-label, 15 equal-width bins), by Monte Carlo with the exact correctness probabilities,
    // computed on first call.
    let cached: number | undefined
    const expectedCalibrationError = (): number => {
      if (cached !== undefined) return cached
      const big = draw(foldIn(k, 1), 100_000)
      const bins = Array.from({ length: 15 }, () => ({ conf: 0, acc: 0, count: 0 }))
      for (let i = 0; i < 100_000; i++) {
        const r = big.reported.slice(i * kc, (i + 1) * kc)
        let top = 0
        for (let c = 1; c < kc; c++) if ((r[c] ?? 0) > (r[top] ?? 0)) top = c
        const conf = r[top] ?? 0
        const bin = bins[Math.min(14, Math.floor(conf * 15))] as { conf: number; acc: number; count: number }
        bin.conf += conf
        bin.acc += big.truth[i * kc + top] ?? 0
        bin.count++
      }
      cached = Math.round(bins.reduce((t, bin) => t + Math.abs(bin.acc - bin.conf) / 100_000, 0) * 1e4) / 1e4
      return cached
    }
    return {
      data: xyClasses(features(sample.reported), labels(sample.y), {
        ...stamp('miscalibratedPredictions', miscalibratedPredictions.description, knobs),
        featureNames: numbered(asLogits ? 'z' : 'p', kc),
      }),
      truth: {
        latents: { trueProbabilities: matrix(sample.truth, n, kc) },
        extra: {
          distortion,
          strength,
          expectedCalibrationError,
          distort,
          output: knobs['output'] as string,
          temperature,
        },
      },
    }
  },
}

/** The event-time models of {@link survivalData}. */
export type SurvivalModel = 'weibull' | 'exponential' | 'lognormal'

/**
 * The truth of {@link survivalData}: every subject's event, censoring and entry times, the coefficients, and the
 * survival and hazard functions of a covariate row.
 */
export type SurvivalTruth = Truth<
  {
    /** The event time of each subject `[n]`, seen or censored. */
    readonly eventTimes: Tensor
    /** The censoring time of each subject `[n]` (infinite without censoring). */
    readonly censoringTimes: Tensor
    /** The entry time of each subject `[n]` (zero without late entry). */
    readonly entryTimes: Tensor
  },
  {
    /** The log hazard ratios (proportional hazards) or the log time ratios with their sign turned (AFT). */
    readonly coefficients: readonly number[]
    readonly model: SurvivalModel
    /** The survival function `S(t | x)` of a covariate row. */
    readonly survival: (t: number, row: ArrayLike<number>) => number
    /** The cumulative hazard `-log S(t | x)` of a covariate row. */
    readonly cumulativeHazard: (t: number, row: ArrayLike<number>) => number
    /** The hazard `h(t | x)` of a covariate row (proportional-hazards models). */
    readonly hazard?: (t: number, row: ArrayLike<number>) => number
    /** The baseline cumulative hazard `λ t^k`, at covariates zero (proportional-hazards models): what Breslow's estimator recovers. */
    readonly baselineCumulativeHazard?: (t: number) => number
    /** The rate of the exponential censoring times, counted from entry (0: none). */
    readonly censoringRate: number
    /** The latest entry time (0: everyone is watched from time 0). */
    readonly entry: number
    /** The subjects drawn to see `n` of them: more than `n` under late entry, whose events before entry are never seen. */
    readonly drawn: number
  }
>

/**
 * Survival data with known hazards: covariates `x ~ N(0, I)`, event times from a Weibull proportional-hazards model
 * (`h(t | x) = λ k t^(k-1) exp(β·x)`), its exponential special case, or a log-normal accelerated failure time model,
 * and independent exponential censoring at rate `censoring`, counted from entry. Targets are `[time, event]` (event 1
 * when observed). With `entry` above 0 the data are left-truncated: each subject enters at a time uniform on
 * `[0, entry]`, is seen only if its event comes after it, and the targets gain a third column, `entry` (subjects are
 * drawn until `n` are seen, so the riskier ones are under-represented, as in a study that recruits the living). The
 * truth has the coefficients, the survival, hazard and baseline cumulative hazard functions and every subject's event,
 * censoring and entry times (typed, as {@link SurvivalTruth}).
 *
 * @index dataset Survival times with known hazards, censoring and late entry.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { survivalData } from 'omai-engine/datasets'
 * generate(survivalData, { knobs: { n: 10 } }).data.targetNames // => ['time', 'event']
 * generate(survivalData, { knobs: { n: 10, entry: 5 } }).data.targetNames // => ['time', 'event', 'entry']
 * generate(survivalData, { knobs: { scale: 0.1, shape: 2 } }).truth.extra?.baselineCumulativeHazard?.(10) // => 10
 * ```
 */
export const survivalData: DatasetGenerator<RegressionData, SurvivalTruth> = {
  name: 'survivalData',
  kind: 'regression',
  description: 'Right-censored, optionally left-truncated event times from a known proportional-hazards or AFT model.',
  knobs: dict({
    n: int(1, 10_000_000, { label: 'samples', description: 'The number of subjects.', default: 500 }),
    features: int(0, 100, {
      label: 'covariates',
      description: 'The number of covariates (0: one population with no covariates).',
      default: 3,
    }),
    model: choice(['weibull', 'exponential', 'lognormal'], {
      label: 'model',
      description: 'The baseline event-time distribution: Weibull, exponential or log-normal (AFT).',
      default: 'weibull',
    }),
    shape: real(0.1, 10, {
      description: 'The Weibull shape k (hazard rising above 1), or the log-normal σ.',
      default: 1.5,
      label: 'Weibull shape k (or log-normal sigma)',
    }),
    scale: real(0.0001, 1000, {
      description: 'The baseline hazard rate λ.',
      default: 0.1,
      label: 'baseline rate lambda',
    }),
    censoring: real(0, 100, {
      description: 'The rate of the exponential censoring times, counted from entry (0: no censoring).',
      default: 0.05,
      label: 'censoring rate',
    }),
    entry: real(0, 1000, {
      description:
        'The latest entry time: entries are uniform on [0, entry] and a subject is seen only if its event comes after (0: no late entry).',
      default: 0,
      label: 'latest entry time',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const d = knobs['features'] as number
    const model = knobs['model'] as SurvivalModel
    const kShape = model === 'exponential' ? 1 : (knobs['shape'] as number)
    const lam = knobs['scale'] as number
    const cens = knobs['censoring'] as number
    const latest = knobs['entry'] as number
    // beta_j = +-0.5 / sqrt(1 + j), the sign alternating.
    const j = arange(d)
    const beta = div(sub(0.5, mod(j, 2)), sqrt(add(j, 1)))
    const coefficients = toFlat(beta)
    const mu = -Math.log(lam)
    // One batch of n subjects: covariates, event times, entry and censoring times.
    const batch = (kb: Key): { x: Value; time: Value; entry: Value; censor: Value } => {
      const x = normal(foldIn(kb, 0), [n, d])
      const eta = d === 0 ? zeros([n]) : reshape(matmul(x, reshape(beta, [d, 1])), [n])
      // Weibull PH: S(t) = exp(-lam t^k e^eta), so T = (-log U / (lam e^eta))^(1/k). Log-normal AFT: log T = mu - eta + sigma Z.
      const time =
        model === 'lognormal'
          ? exp(add(sub(mu, eta), mul(normal(foldIn(kb, 2), [n]), kShape)))
          : pow(div(neg(log(maximum(uniform(foldIn(kb, 1), [n]), 1e-300))), mul(exp(eta), lam)), 1 / kShape)
      const entry = latest > 0 ? uniform(foldIn(kb, 4), [n], { low: 0, high: latest }) : zeros([n])
      const censor = cens > 0 ? add(entry, exponential(foldIn(kb, 3), [n], cens)) : full([n], Number.POSITIVE_INFINITY)
      return { x, time, entry, censor }
    }
    // Under late entry only the subjects whose event comes after their entry are seen: draw batches until n are.
    const seen: { x: Value; time: Value; entry: Value; censor: Value }[] = []
    let count = 0
    let drawn = 0
    while (count < n) {
      if (drawn >= 100 * n)
        throw new OmaiError(
          'value',
          `survivalData: under 1% of subjects enter before their event; lower entry (${latest})`,
        )
      const b = batch(drawn === 0 ? k : foldIn(foldIn(k, 5), drawn / n))
      drawn += n
      const [kept] = nonzero(greater(b.time, b.entry))
      const rows = kept ?? zeros([0], { dtype: 'int32' })
      seen.push({
        x: take(b.x, rows, 0),
        time: take(b.time, rows),
        entry: take(b.entry, rows),
        censor: take(b.censor, rows),
      })
      count += rows.shape[0] ?? 0
    }
    const first = arange(n)
    const joined = (part: 'x' | 'time' | 'entry' | 'censor'): Value =>
      take(
        concat(
          seen.map((s) => s[part]),
          0,
        ),
        first,
        0,
      )
    const x = joined('x')
    const time = joined('time')
    const entry = joined('entry')
    const censor = joined('censor')
    const observed = minimum(time, censor)
    const event = cast(lessEqual(time, censor), 'float64')
    const eta = (row: ArrayLike<number>): number => ddot(coefficients, row)
    const cumulativeHazard = (t: number, row: ArrayLike<number>): number => {
      const e = eta(row)
      if (model === 'lognormal') return -Math.log(item(ndtr(-(Math.log(t) - (mu - e)) / kShape)))
      return lam * t ** kShape * Math.exp(e)
    }
    const survival = (t: number, row: ArrayLike<number>): number => Math.exp(-cumulativeHazard(t, row))
    const hazard = (t: number, row: ArrayLike<number>): number => lam * kShape * t ** (kShape - 1) * Math.exp(eta(row))
    const baselineCumulativeHazard = (t: number): number => lam * t ** kShape
    const targets = latest > 0 ? [observed, event, entry] : [observed, event]
    return {
      data: xy(x, stack(targets, 1), {
        ...stamp('survivalData', survivalData.description, knobs),
        targetNames: latest > 0 ? ['time', 'event', 'entry'] : ['time', 'event'],
      }),
      truth: {
        relevantFeatures: toFlat(arange(d)),
        latents: { eventTimes: time as Tensor, censoringTimes: censor as Tensor, entryTimes: entry as Tensor },
        extra: {
          coefficients,
          model,
          survival,
          cumulativeHazard,
          ...(model === 'lognormal' ? {} : { hazard, baselineCumulativeHazard }),
          censoringRate: cens,
          entry: latest,
          drawn,
        },
      },
    }
  },
}
