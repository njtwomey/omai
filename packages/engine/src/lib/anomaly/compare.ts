/**
 * Detectors side by side on data whose anomalies are known, because they were planted: each is fitted without the labels,
 * scores the rows, and is judged by what it flags at its own threshold (precision, recall, F1), by how its scores order
 * the rows (average precision, area under the ROC curve, precision among the first k) and by what another threshold
 * would have given. For a series, where a flag a few steps late is still a find, anomalies are counted as events with a
 * margin. `compareDetectors` runs it; as an algorithm it takes one detector per step.
 */

import { OmaiError } from '../base/index.ts'
import type { FitOptions, LearnData } from '../learn/index.ts'
import { averagePrecisionScore, precisionAtK, rocAucScore } from '../metrics/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { asTensor, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  defineContract,
  message,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  tensor,
  traceTarget,
  valueTypes,
  withContract,
} from '../trace/index.ts'

/** Anything the comparison can judge: every outlier detector of this module. */
export interface ComparedDetector {
  fit(
    data: LearnData,
    options?: FitOptions,
  ): {
    readonly scoreSamples: (x: TensorLike) => Tensor
    readonly decisionFunction: (x: TensorLike) => Tensor
    readonly predict: (x: TensorLike) => Tensor
  }
}

/** Data with its anomalies known. */
export interface PlantedData {
  /** The rows, or the series, to score. */
  readonly x: TensorLike
  /** 1 at the planted anomalies and 0 elsewhere `[n]`. */
  readonly y: TensorLike
}

/** What flags get right, with anomalies counted by the row or by the event. */
export interface DetectionScores {
  /** Rows flagged. */
  readonly flagged: number
  /** Flags that fall on an anomaly. */
  readonly rightFlags: number
  /** Anomalies planted: rows, or events. */
  readonly anomalies: number
  /** Anomalies with a flag on them. */
  readonly found: number
  /** `rightFlags / flagged` (0 when nothing is flagged). */
  readonly precision: number
  /** `found / anomalies`. */
  readonly recall: number
  /** Their harmonic mean. */
  readonly f1: number
}

/** The anomalies of a labelled set: each anomalous row, or each run of them with `margin` rows either side. */
interface Truth {
  /** The first and last row on which a flag finds each anomaly. */
  readonly spans: readonly (readonly [number, number])[]
  /** The anomalies a flag on each row finds. */
  readonly covering: readonly (readonly number[])[]
}

function truthOf(y: TensorLike, margin: number | undefined, who: string): Truth {
  const labels = toFlat(asTensor(y))
  if (!labels.every((v) => v === 0 || v === 1)) throw new OmaiError('value', `${who}: labels must be 0 or 1`)
  if (margin !== undefined && !(Number.isInteger(margin) && margin >= 0))
    throw new OmaiError('value', `${who}: margin must be a non-negative whole number, got ${margin}`)
  const spans: [number, number][] = []
  labels.forEach((v, t) => {
    if (v !== 1) return
    const last = spans.at(-1)
    if (margin !== undefined && t > 0 && labels[t - 1] === 1 && last !== undefined) last[1] = t + margin
    else spans.push([t - (margin ?? 0), t + (margin ?? 0)])
  })
  if (spans.length === 0) throw new OmaiError('value', `${who}: no anomaly is labelled`)
  const covering: number[][] = labels.map(() => [])
  spans.forEach(([from, to], e) => {
    for (let t = Math.max(0, from); t <= Math.min(labels.length - 1, to); t++) (covering[t] as number[]).push(e)
  })
  return { spans, covering }
}

/** A running count of flags as rows are flagged one by one. */
function tally(truth: Truth) {
  const found = new Set<number>()
  let flagged = 0
  let right = 0
  return {
    flag(row: number): void {
      flagged++
      const on = truth.covering[row] as readonly number[]
      if (on.length > 0) right++
      for (const e of on) found.add(e)
    },
    scores(): DetectionScores {
      const precision = flagged === 0 ? 0 : right / flagged
      const recall = found.size / truth.spans.length
      const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall)
      const anomalies = truth.spans.length
      return { flagged, rightFlags: right, anomalies, found: found.size, precision, recall, f1 }
    },
  }
}

/**
 * Judge a set of flags against planted anomalies. Without a margin every anomalous row is its own anomaly, and these are
 * the usual precision and recall. With one, a run of anomalous rows is one event: it is found by a flag from `margin`
 * rows before it to `margin` rows after, and a flag in that reach of any event is right.
 *
 * @param labels - 1 at the anomalies, 0 elsewhere `[n]`.
 * @param flags - 1 at the flagged rows, 0 elsewhere `[n]`.
 * @param margin - Count events, with this many rows of slack (default: count rows).
 * @returns The counts and rates.
 * @throws OmaiError `value` for labels other than 0 and 1, none of them 1, or a margin that is not a whole number.
 * @index function Precision and recall of flags, by row or by event.
 * @example
 * ```ts
 * import { detectionScores } from 'omai-engine/anomaly'
 * const labels = [0, 0, 1, 1, 1, 0, 0, 0]
 * const flags = [0, 0, 0, 0, 0, 1, 0, 0]
 * detectionScores(labels, flags).recall // => 0
 * detectionScores(labels, flags, 1).recall // => 1
 * ```
 */
export function detectionScores(labels: TensorLike, flags: TensorLike, margin?: number): DetectionScores {
  const truth = truthOf(labels, margin, 'detectionScores')
  const set = toFlat(asTensor(flags))
  if (set.length !== truth.covering.length)
    throw new OmaiError('shape', `detectionScores: ${set.length} flags for ${truth.covering.length} labels`)
  const t = tally(truth)
  set.forEach((v, row) => {
    if (v === 1) t.flag(row)
  })
  return t.scores()
}

/** Precision, recall and F1 at every threshold, from the strictest down. */
export interface DetectionCurve {
  /** Rows scoring above this are flagged. */
  readonly threshold: number[]
  readonly precision: number[]
  readonly recall: number[]
  readonly f1: number[]
}

/**
 * What every threshold would give: one point per distinct score, each with the threshold that flags the rows scoring at
 * least that much.
 *
 * @param labels - 1 at the anomalies, 0 elsewhere `[n]`.
 * @param scores - Anomaly scores, higher is more anomalous `[n]`.
 * @param margin - As in {@link detectionScores}.
 * @returns The curve, from the fewest flags to the most.
 * @throws OmaiError `value` for a score that is not a number, or labels as in {@link detectionScores}.
 * @index function Precision and recall at every threshold of a detector.
 * @example
 * ```ts
 * import { detectionCurve } from 'omai-engine/anomaly'
 * const curve = detectionCurve([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.3])
 * curve.recall // => [0.5, 0.5, 1, 1]
 * curve.precision // => [1, 0.5, 0.6666666666666666, 0.5]
 * ```
 */
export function detectionCurve(labels: TensorLike, scores: TensorLike, margin?: number): DetectionCurve {
  const truth = truthOf(labels, margin, 'detectionCurve')
  const s = toFlat(asTensor(scores))
  if (s.length !== truth.covering.length)
    throw new OmaiError('shape', `detectionCurve: ${s.length} scores for ${truth.covering.length} labels`)
  if (s.some((v) => Number.isNaN(v))) throw new OmaiError('value', 'detectionCurve: a score is not a number')
  const order = Array.from(s, (_, i) => i).sort((a, b) => (s[b] as number) - (s[a] as number) || a - b)
  const t = tally(truth)
  const out: DetectionCurve = { threshold: [], precision: [], recall: [], f1: [] }
  order.forEach((row, i) => {
    t.flag(row)
    const here = s[row] as number
    const below = i + 1 < order.length ? (s[order[i + 1] as number] as number) : undefined
    if (below === here) return
    const at = t.scores()
    // Midway to the next score, or a little under the lowest.
    out.threshold.push(below === undefined ? here - Math.max(1, Math.abs(here)) * 1e-9 : below + (here - below) / 2)
    out.precision.push(at.precision)
    out.recall.push(at.recall)
    out.f1.push(at.f1)
  })
  return out
}

/** How one detector did. */
export interface DetectorScore extends DetectionScores {
  /** The name the detector was given. */
  readonly name: string
  /** The threshold it set: rows scoring above it are flagged. */
  readonly threshold: number
  /** The highest F1 any threshold would have given on these rows, and that threshold. */
  readonly bestF1: number
  readonly bestThreshold: number
  /** Average precision of the scores, by row. */
  readonly averagePrecision: number
  /** Area under the ROC curve of the scores, by row. */
  readonly rocAuc: number
  /** The share of anomalous rows among the k highest scores, k being the number of anomalous rows. */
  readonly precisionAtK: number
}

/** One detector's result in full. */
export interface DetectorResult extends DetectorScore {
  readonly scores: number[]
  /** 1 at the rows it flagged. */
  readonly flags: number[]
  readonly curve: DetectionCurve
}

/** The state of {@link compareDetectorsAlgorithm}: the detectors judged so far. It serialises. */
export interface DetectorComparisonState {
  /** The detectors in the order they were given. */
  readonly names: readonly string[]
  /** One result per step taken. */
  readonly results: readonly DetectorResult[]
}

/** Options of {@link compareDetectors}. */
export interface CompareDetectorsOptions extends TraceTarget {
  /** What the detectors are fitted to (default `data.x` itself, anomalies and all, without the labels). */
  readonly train?: LearnData
  /** Count events in place of rows for the flags and the curve, with this many rows of slack. */
  readonly margin?: number
  /** Randomness for detectors that draw; each has its own key. */
  readonly key?: Key
}

/** The paths a comparison logs. */
export type DetectorComparisonPath =
  | 'compare/detector'
  | 'compare/threshold'
  | 'compare/flagged'
  | 'compare/precision'
  | 'compare/recall'
  | 'compare/f1'
  | 'compare/bestF1'
  | 'compare/bestThreshold'
  | 'compare/averagePrecision'
  | 'compare/rocAuc'
  | 'compare/scores'
  | 'compare/flags'
  | 'compare/curve/threshold'
  | 'compare/curve/precision'
  | 'compare/curve/recall'

/** What a stepped comparison logs, by path. */
export const detectorComparisonContract: Contract<unknown, DetectorComparisonPath> = defineContract({
  'compare/detector': message({ description: 'the name of the detector just judged' }),
  'compare/threshold': scalar({ description: 'the threshold it set: rows scoring above it are flagged' }),
  'compare/flagged': scalar({ description: 'how many rows it flagged' }),
  'compare/precision': scalar({ description: 'the share of its flags that are right', direction: 'higher' }),
  'compare/recall': scalar({ description: 'the share of the planted anomalies it flagged', direction: 'higher' }),
  'compare/f1': scalar({ description: 'the harmonic mean of its precision and recall', direction: 'higher' }),
  'compare/bestF1': scalar({ description: 'the highest F1 any threshold would give', direction: 'higher' }),
  'compare/bestThreshold': scalar({ description: 'the threshold that gives it' }),
  'compare/averagePrecision': scalar({ description: 'the average precision of its scores', direction: 'higher' }),
  'compare/rocAuc': scalar({ description: 'the area under the ROC curve of its scores', direction: 'higher' }),
  'compare/scores': tensor({ role: 'output', shape: ['rows'], description: 'its score of every row' }),
  'compare/flags': tensor({ role: 'output', shape: ['rows'], description: '1 at the rows it flagged' }),
  'compare/curve/threshold': tensor({ role: 'output', shape: ['thresholds'], description: 'every distinct threshold' }),
  'compare/curve/precision': tensor({ role: 'output', shape: ['thresholds'], description: 'precision at each' }),
  'compare/curve/recall': tensor({ role: 'output', shape: ['thresholds'], description: 'recall at each' }),
})

/** What {@link compareDetectorsAlgorithm} writes. */
export interface DetectorComparisonChannels {
  readonly 'compare/detector': Stepped<readonly string[]>
  readonly 'compare/threshold': RealSteps
  readonly 'compare/flagged': CountSteps
  readonly 'compare/precision': RealSteps
  readonly 'compare/recall': RealSteps
  readonly 'compare/f1': RealSteps
  readonly 'compare/bestF1': RealSteps
  readonly 'compare/bestThreshold': RealSteps
  readonly 'compare/averagePrecision': RealSteps
  readonly 'compare/rocAuc': RealSteps
  readonly 'compare/scores': TensorSteps<'float64'>
  readonly 'compare/flags': TensorSteps<'float64'>
  readonly 'compare/curve/threshold': TensorSteps<'float64'>
  readonly 'compare/curve/precision': TensorSteps<'float64'>
  readonly 'compare/curve/recall': TensorSteps<'float64'>
}

const described = (path: DetectorComparisonPath): string => detectorComparisonContract[path].description

/**
 * The channels of {@link compareDetectorsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { detectorComparisonChannels } from 'omai-engine/anomaly'
 * Object.keys(detectorComparisonChannels).slice(0, 3) // => ['compare/detector', 'compare/threshold', 'compare/flagged']
 * ```
 */
export const detectorComparisonChannels: ChannelTable<DetectorComparisonChannels> = {
  'compare/detector': stepChannel(described('compare/detector'), valueTypes.text()),
  'compare/threshold': stepChannels.real(described('compare/threshold')),
  'compare/flagged': stepChannels.integer(described('compare/flagged')),
  'compare/precision': stepChannels.real(described('compare/precision'), 'higher'),
  'compare/recall': stepChannels.real(described('compare/recall'), 'higher'),
  'compare/f1': stepChannels.real(described('compare/f1'), 'higher'),
  'compare/bestF1': stepChannels.real(described('compare/bestF1'), 'higher'),
  'compare/bestThreshold': stepChannels.real(described('compare/bestThreshold')),
  'compare/averagePrecision': stepChannels.real(described('compare/averagePrecision'), 'higher'),
  'compare/rocAuc': stepChannels.real(described('compare/rocAuc'), 'higher'),
  'compare/scores': stepChannels.float64(described('compare/scores'), 'rows'),
  'compare/flags': stepChannels.float64(described('compare/flags'), 'rows'),
  'compare/curve/threshold': stepChannels.float64(described('compare/curve/threshold'), 'thresholds'),
  'compare/curve/precision': stepChannels.float64(described('compare/curve/precision'), 'thresholds'),
  'compare/curve/recall': stepChannels.float64(described('compare/curve/recall'), 'thresholds'),
}

/** An infinite score or threshold as the largest number, so that it keeps its order and can be written down. */
const finite = (v: number): number => Math.min(Number.MAX_VALUE, Math.max(-Number.MAX_VALUE, v))

/**
 * A comparison of detectors as an algorithm: each step fits one detector, scores the rows and judges it against the
 * planted anomalies.
 *
 * @param detectors - The detectors by name, unfitted.
 * @param data - The rows to score and their labels.
 * @param options - What to fit to, event counting and a key.
 * @returns The algorithm; it is done when every detector is judged.
 * @throws OmaiError `value` with no detector, labels that are not 0 or 1 with at least one of each, or a detector whose
 *   score is not a number.
 * @index algorithm Judge detectors on planted anomalies, one per step.
 * @example
 * ```ts
 * import { compareDetectorsAlgorithm, ecod } from 'omai-engine/anomaly'
 * const data = { x: [[0], [1], [2], [1], [9]], y: [0, 0, 0, 0, 1] }
 * compareDetectorsAlgorithm({ ecod: ecod() }, data).name // => 'anomaly/compare'
 * ```
 */
export function compareDetectorsAlgorithm(
  detectors: Readonly<Record<string, ComparedDetector>>,
  data: PlantedData,
  options: Pick<CompareDetectorsOptions, 'train' | 'margin' | 'key'> = {},
): Algorithm<DetectorComparisonState, DetectorComparisonPath> {
  const names = Object.keys(detectors)
  if (names.length === 0) throw new OmaiError('value', 'compareDetectors: no detector to compare')
  const labels = toFlat(asTensor(data.y))
  truthOf(data.y, options.margin, 'compareDetectors')
  if (!labels.includes(0)) throw new OmaiError('value', 'compareDetectors: no normal row is labelled')
  const planted = labels.reduce((a, v) => a + v, 0)

  const judge = (at: number, parent: FitOptions['parent']): DetectorResult => {
    const name = names[at] as string
    const fitted = (detectors[name] as ComparedDetector).fit(options.train ?? { x: data.x }, {
      explain: false,
      ...(parent === undefined ? {} : { parent }),
      ...(options.key === undefined ? {} : { key: foldIn(options.key, at) }),
    })
    const raw = toFlat(fitted.scoreSamples(data.x))
    if (raw.length !== labels.length)
      throw new OmaiError('shape', `compareDetectors: ${name} gave ${raw.length} scores for ${labels.length} labels`)
    if (raw.some((v) => Number.isNaN(v)))
      throw new OmaiError('value', `compareDetectors: ${name} gave a score that is not a number`)
    const flags = Array.from(toFlat(fitted.predict(data.x)), (v) => (v === -1 ? 1 : 0))
    // The decision function is the threshold less the score.
    const decision = toFlat(fitted.decisionFunction(data.x))
    const i = raw.findIndex((v) => Number.isFinite(v))
    const threshold = i < 0 ? Number.MAX_VALUE : finite((decision[i] as number) + (raw[i] as number))
    const scores = Array.from(raw, finite)
    const curve = detectionCurve(data.y, scores, options.margin)
    const best = curve.f1.indexOf(Math.max(...curve.f1))
    return {
      name,
      ...detectionScores(data.y, flags, options.margin),
      threshold,
      bestF1: curve.f1[best] as number,
      bestThreshold: curve.threshold[best] as number,
      averagePrecision: averagePrecisionScore(labels, scores).estimate.value,
      rocAuc: rocAucScore(labels, scores).estimate.value,
      precisionAtK: precisionAtK([labels], [scores], { k: planted }).estimate.value,
      scores,
      flags,
      curve,
    }
  }

  return {
    name: 'anomaly/compare',
    config: { detectors: names, rows: labels.length, planted, margin: options.margin ?? null },
    schema: withContract(channels({}), detectorComparisonContract),
    init: () => ({ names, results: [] }),
    step: (s, ctx) => {
      const r = judge(s.results.length, ctx.run)
      const logged = ctx.log as (path: string, value: unknown) => void
      logged('compare/detector', r.name)
      for (const k of ['threshold', 'flagged', 'precision', 'recall', 'f1', 'bestF1', 'bestThreshold'] as const)
        logged(`compare/${k}`, r[k])
      logged('compare/averagePrecision', r.averagePrecision)
      logged('compare/rocAuc', r.rocAuc)
      const column = (v: readonly number[]): Tensor => asTensor([...v], 'float64') as Tensor
      if (ctx.wants('compare/scores')) logged('compare/scores', column(r.scores))
      if (ctx.wants('compare/flags')) logged('compare/flags', column(r.flags))
      if (ctx.wants('compare/curve/threshold')) logged('compare/curve/threshold', column(r.curve.threshold))
      if (ctx.wants('compare/curve/precision')) logged('compare/curve/precision', column(r.curve.precision))
      if (ctx.wants('compare/curve/recall')) logged('compare/curve/recall', column(r.curve.recall))
      return { names: s.names, results: [...s.results, r] }
    },
    done: (s) => (s.results.length >= names.length ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${names.length} detectors are judged` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as DetectorComparisonState,
  }
}

/** What {@link compareDetectors} found: one line per detector, in the order they were given. */
export interface DetectorComparison {
  readonly scores: readonly DetectorScore[]
  readonly results: readonly DetectorResult[]
}

/**
 * Compare anomaly detectors on data with planted anomalies. Each is fitted without the labels, to `train` or else to
 * the data itself, and judged on the data: precision, recall and F1 of what it flags at its own threshold, the best F1 and
 * its threshold, and how well its scores rank the rows. It is {@link compareDetectorsAlgorithm} run to the end.
 *
 * The threshold a detector sets comes from its contamination fraction or limit, so the flags compare detectors with
 * their settings, and the ranking columns compare them without.
 *
 * @param detectors - The detectors by name, unfitted.
 * @param data - The rows to score and their labels, 1 at the anomalies.
 * @param options - What to fit to, event counting with a margin, a key, and where to record.
 * @returns The scores, and each detector's scores, flags and curve over thresholds.
 * @throws OmaiError as {@link compareDetectorsAlgorithm}.
 * @index function Compare detectors on planted anomalies.
 * @example
 * ```ts
 * import { compareDetectors, ecod, pcaDetector } from 'omai-engine/anomaly'
 * const x = [[0, 0], [1, 1.1], [2, 1.9], [3, 3.1], [4, 3.9], [5, 5], [2, 4]]
 * const data = { x, y: [0, 0, 0, 0, 0, 0, 1] }
 * const { scores } = compareDetectors({ ecod: ecod(), pca: pcaDetector({ nComponents: 1 }) }, data)
 * scores.map((s) => [s.name, s.recall]) // => [['ecod', 0], ['pca', 1]]
 * ```
 */
export function compareDetectors(
  detectors: Readonly<Record<string, ComparedDetector>>,
  data: PlantedData,
  options: CompareDetectorsOptions = {},
): DetectorComparison {
  const run = runAlgorithm(compareDetectorsAlgorithm(detectors, data, options), {
    maxSteps: Number.MAX_SAFE_INTEGER,
    ...traceTarget(options),
    ...(options.key === undefined ? {} : { key: options.key }),
  })
  const results = run.state.results
  return {
    scores: results.map(({ scores: _scores, flags: _flags, curve: _curve, ...score }) => score),
    results,
  }
}
