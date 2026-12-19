/**
 * Resampling for imbalanced classes, imbalanced-learn style: resamplers change the training rows (and are applied only
 * during fit in a pipeline). Random under- and over-sampling, SMOTE and its borderline variant and ADASYN, which
 * synthesise minority samples by interpolating between neighbours, Tomek link removal and NearMiss under-sampling.
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { NOTHING_TO_OBSERVE } from '../../estimator/bases/defined.ts'
import type { NoChannels } from '../../estimator/bases/observable.ts'
import {
  type ConfigurableResampler,
  configurableResampler,
  defineResampler,
  type ObservableResampler,
  observableResampler,
} from '../../estimator/bases/resampler.ts'
import type { LearnData } from '../../estimator/estimator.ts'
import { type MatrixView, takeRows } from '../../estimator/validation.ts'
import { beta, choice as drawChoice, foldIn, type Key, randint } from '../../random/index.ts'
import { tensor, toFlat } from '../../tensor/index.ts'
import {
  assemble,
  classesOf,
  distancesFrom,
  fromRows,
  interpolate,
  nearest,
  syntheticRows,
  tomekKeep,
} from './_sampling.ts'
import {
  ADASYN_FIT,
  type AdasynChannels,
  BORDERLINE_SMOTE_FIT,
  type BorderlineSmoteChannels,
  NEAR_MISS_FIT,
  type NearMissChannels,
} from './channels.ts'

/**
 * Which classes to resample and to how many samples: imbalanced-learn's `sampling_strategy` as `'auto'` (all but the
 * minority when under-sampling, all but the majority when over-sampling), a named set of classes, a ratio (binary:
 * minority / majority after resampling) or explicit counts by label.
 */
export type SamplingStrategy =
  | 'auto'
  | 'minority'
  | 'majority'
  | 'not minority'
  | 'not majority'
  | 'all'
  | number
  | Readonly<Record<number, number>>

/**
 * The target count of each class under a sampling strategy.
 *
 * @param counts - The class sizes (by class index).
 * @param classes - The class labels.
 * @param strategy - The strategy.
 * @param direction - Under- or over-sampling.
 * @returns Target counts by class index (undefined: leave the class alone).
 * @throws OmaiError with code `value` for a ratio with more than two classes or impossible counts.
 * @example
 * ```ts
 * import { samplingTargets } from 'omai-engine/learn/preprocessing'
 * samplingTargets([10, 4, 6], [0, 1, 2], 'auto', 'under') // => [4, undefined, 4]
 * samplingTargets([10, 4], [0, 1], 0.5, 'over') // => [undefined, 5]
 * ```
 */
export function samplingTargets(
  counts: readonly number[],
  classes: readonly number[],
  strategy: SamplingStrategy,
  direction: 'under' | 'over',
): (number | undefined)[] {
  const min = counts.reduce((a, b) => Math.min(a, b))
  const max = counts.reduce((a, b) => Math.max(a, b))
  const minority = counts.indexOf(min)
  const majority = counts.indexOf(max)
  if (typeof strategy === 'number') {
    if (counts.length !== 2) throw new OmaiError('value', 'resampling: a ratio needs exactly two classes')
    return counts.map((_, i) => {
      if (direction === 'over') return i === minority ? Math.floor(strategy * max) : undefined
      return i === majority ? Math.floor(min / strategy) : undefined
    })
  }
  if (typeof strategy === 'object') {
    return classes.map((label, i) => {
      const target = strategy[label]
      if (target === undefined) return undefined
      if (direction === 'under' ? target > (counts[i] ?? 0) : target < (counts[i] ?? 0)) {
        throw new OmaiError('value', `resampling: target ${target} for class ${label} goes the wrong way`)
      }
      return target
    })
  }
  const auto = strategy === 'auto' ? (direction === 'under' ? 'not minority' : 'not majority') : strategy
  const goal = direction === 'under' ? min : max
  return counts.map((_, i) => {
    const chosen =
      auto === 'all' ||
      (auto === 'minority' && i === minority) ||
      (auto === 'majority' && i === majority) ||
      (auto === 'not minority' && i !== minority) ||
      (auto === 'not majority' && i !== majority)
    return chosen ? goal : undefined
  })
}

/** Options of the random samplers. */
export interface RandomSamplerOptions {
  readonly samplingStrategy?: SamplingStrategy
}

/** Options of {@link randomUnderSampler}. */
export interface RandomUnderSamplerOptions extends RandomSamplerOptions {
  /** Draw with replacement (default false: each kept row once). */
  readonly replacement?: boolean
}

/**
 * Random under-sampling (imblearn RandomUnderSampler): each resampled class keeps a random subset of its rows, drawn
 * without replacement (or with, so that a row may repeat).
 *
 * @param options - The sampling strategy (default `'auto'`) and `replacement`.
 * @returns The resampler.
 * @example
 * ```ts
 * import { randomUnderSampler } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const r = randomUnderSampler().fitResample({ x: [[0], [1], [2], [3], [4]], y: [0, 0, 0, 1, 1] })
 * toFlat(r.y) // => [0, 0, 1, 1]
 * ```
 */
export function randomUnderSampler(
  options: RandomUnderSamplerOptions = {},
): ConfigurableResampler<ObservableResampler<NoChannels>, RandomUnderSamplerOptions> {
  return configurableResampler(randomUnderSamplerWith, options)
}

// The resampler for one set of options.
function randomUnderSamplerWith(options: RandomUnderSamplerOptions): ObservableResampler<NoChannels> {
  return defineResampler({
    name: 'random-under-sampler',
    channels: NOTHING_TO_OBSERVE,
    fitResample: (data, fit = {}) => {
      const c = classesOf(data, 'randomUnderSampler')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'under',
      )
      const key = resolveKey(fit, 'randomUnderSampler')
      const rows = c.members.flatMap((members, k) => {
        const t = targets[k]
        if (t === undefined) return members
        return toFlat(drawChoice(foldIn(key, k), members.length, t, { replace: options.replacement ?? false }))
          .map((r) => members[r] ?? 0)
          .sort((a, b) => a - b)
      })
      return assemble(c, rows, [], [])
    },
  })
}

/** Options of {@link balancedBag}. */
export interface BalancedBagOptions {
  /** Which classes to cut down and to how many rows (default `'auto'`: every class but the smallest). */
  readonly samplingStrategy?: SamplingStrategy
  /** Draw with replacement (default false). */
  readonly replacement?: boolean
}

/**
 * Balance a bag of rows: given how many times each row is in a sample (a bootstrap, or all ones), draw from each class's
 * share of the bag, as imblearn's random under-sampler does for each member of a balanced ensemble, and return the new
 * multiplicity of every row. A row of a class left alone keeps its count; a class missing from the bag is ignored.
 *
 * @param labels - The class label of each row.
 * @param counts - How often each row is in the bag.
 * @param options - The sampling strategy and replacement.
 * @param key - The key of the draw.
 * @returns The balanced multiplicities, one per row.
 * @example
 * ```ts
 * import { balancedBag } from 'omai-engine/learn/preprocessing'
 * import { key } from 'omai-engine/random'
 * const counts = balancedBag([0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1], {}, key(0))
 * counts.reduce((a, b) => a + b, 0) // => 4
 * ```
 */
export function balancedBag(
  labels: ArrayLike<number>,
  counts: ArrayLike<number>,
  options: BalancedBagOptions,
  key: Key,
): Float64Array {
  const classes = Array.from(new Set(Array.from(labels))).sort((a, b) => a - b)
  const bags = classes.map(() => [] as number[])
  for (let i = 0; i < labels.length; i++) {
    for (let r = 0; r < (counts[i] ?? 0); r++) bags[classes.indexOf(labels[i] ?? 0)]?.push(i)
  }
  const present = classes.map((_, k) => k).filter((k) => (bags[k]?.length ?? 0) > 0)
  const targets = samplingTargets(
    present.map((k) => bags[k]?.length ?? 0),
    present.map((k) => classes[k] ?? 0),
    options.samplingStrategy ?? 'auto',
    'under',
  )
  const out = Float64Array.from(counts)
  present.forEach((k, p) => {
    const t = targets[p]
    const bag = bags[k] ?? []
    if (t === undefined) return
    for (const i of bag) out[i] = 0
    for (const r of toFlat(drawChoice(foldIn(key, k), bag.length, t, { replace: options.replacement ?? false })))
      out[bag[r] ?? 0] = (out[bag[r] ?? 0] ?? 0) + 1
  })
  return out
}

/**
 * Random over-sampling (imblearn RandomOverSampler): each resampled class gains rows drawn with replacement from its
 * own rows.
 *
 * @param options - The sampling strategy (default `'auto'`).
 * @returns The resampler.
 * @example
 * ```ts
 * import { randomOverSampler } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const r = randomOverSampler().fitResample({ x: [[0], [1], [2], [3]], y: [0, 0, 0, 1] })
 * toFlat(r.y) // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function randomOverSampler(
  options: RandomSamplerOptions = {},
): ConfigurableResampler<ObservableResampler<NoChannels>, RandomSamplerOptions> {
  return configurableResampler(randomOverSamplerWith, options)
}

// The resampler for one set of options.
function randomOverSamplerWith(options: RandomSamplerOptions): ObservableResampler<NoChannels> {
  return defineResampler({
    name: 'random-over-sampler',
    channels: NOTHING_TO_OBSERVE,
    fitResample: (data, fit = {}) => {
      const c = classesOf(data, 'randomOverSampler')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'over',
      )
      const key = resolveKey(fit, 'randomOverSampler')
      const extra = c.members.flatMap((members, k) => {
        const t = targets[k]
        if (t === undefined || t <= members.length) return []
        return toFlat(randint(foldIn(key, k), [t - members.length], 0, members.length)).map((r) => members[r] ?? 0)
      })
      return assemble(c, [...Array.from({ length: c.m.n }, (_, i) => i), ...extra], [], [])
    },
  })
}

/** Options of {@link smote} and its variants. */
export interface SmoteOptions {
  readonly samplingStrategy?: SamplingStrategy
  /** Neighbours within the class to interpolate towards (default 5). */
  readonly kNeighbors?: number
}

/**
 * SMOTE (Chawla et al. 2002; imblearn SMOTE): each synthetic sample lies on the segment from a random sample of the
 * class to one of its k nearest neighbours within the class, at a uniform random position.
 *
 * @param options - The sampling strategy and kNeighbors.
 * @returns The resampler.
 * @concept class-imbalance
 * @example
 * ```ts
 * import { smote } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [0.1, 0], [0.2, 0.1], [5, 5], [5.1, 5], [5, 5.2], [5.3, 5.1]]
 * const r = smote({ kNeighbors: 2 }).fitResample({ x, y: [1, 1, 1, 0, 0, 0, 0] })
 * toFlat(r.y).filter((v) => v === 1).length // => 4
 * ```
 */
export function smote(
  options: SmoteOptions = {},
): ConfigurableResampler<ObservableResampler<NoChannels>, SmoteOptions> {
  return configurableResampler(smoteWith, options)
}

// The resampler for one set of options.
function smoteWith(options: SmoteOptions): ObservableResampler<NoChannels> {
  const k = options.kNeighbors ?? 5
  return defineResampler({
    name: 'smote',
    channels: NOTHING_TO_OBSERVE,
    fitResample: (data, fit = {}) => {
      const c = classesOf(data, 'smote')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'over',
      )
      const key = resolveKey(fit, 'smote')
      const synthetic: number[][] = []
      const labels: number[] = []
      const provenance = syntheticRows()
      c.members.forEach((members, cls) => {
        const t = targets[cls]
        if (t === undefined || t <= members.length) return
        if (members.length <= k)
          throw new OmaiError('value', `smote: class ${c.classes[cls]} needs more than ${k} samples`)
        const xc = takeRows(c.m, members)
        const nbs = members.map((_, r) => nearest(xc, r, xc, k, r))
        const made = interpolate(foldIn(key, cls), xc, Array.from(members.keys()), nbs, xc, t - members.length, 1, {
          into: provenance,
          baseRows: members,
          donorRows: members,
        })
        for (const v of made) synthetic.push(v)
        for (const v of made.map(() => c.classes[cls] ?? 0)) labels.push(v)
      })
      return assemble(
        c,
        Array.from({ length: c.m.n }, (_, i) => i),
        synthetic,
        labels,
        provenance,
      )
    },
  })
}

/**
 * The borderline ("danger") samples of a class (Han et al. 2005): those with at least half, but not all, of their m
 * nearest neighbours (over all data, excluding themselves) in other classes.
 *
 * @param x - Features `[n, d]`.
 * @param y - Labels `[n]`.
 * @param label - The class.
 * @param m - Neighbours examined (default 10).
 * @returns Indices (into the data) of the class's danger samples.
 * @example
 * ```ts
 * import { borderlineSamples } from 'omai-engine/learn/preprocessing'
 * const x = [[0], [1], [2], [3], [10], [11]]
 * borderlineSamples(x, [1, 0, 1, 1, 1, 1], 1, 2) // => [0, 2, 3]
 * ```
 */
export function borderlineSamples(x: LearnData['x'], y: LearnData['y'] & {}, label: number, m = 10): number[] {
  const c = classesOf({ x, y }, 'borderlineSamples')
  const cls = c.classes.indexOf(label)
  return (c.members[cls] ?? []).filter((i) => {
    const nb = nearest(c.m, i, c.m, m, i)
    const other = nb.filter((t) => c.labels[t] !== label).length
    return other >= m / 2 && other < m
  })
}

/** Options of {@link borderlineSmote}. */
export interface BorderlineSmoteOptions extends SmoteOptions {
  /** Neighbours examined to find the borderline (default 10). */
  readonly mNeighbors?: number
  /** Borderline-1 interpolates within the class; borderline-2 also towards other classes (half-way). */
  readonly kind?: 'borderline-1' | 'borderline-2'
}

/**
 * Borderline SMOTE (Han et al. 2005; imblearn BorderlineSMOTE): SMOTE from the class's danger samples only. Kind 1
 * interpolates towards neighbours in the class; kind 2 draws a Beta(10, 10) share from them and the rest towards
 * neighbours of other classes, at most half-way.
 *
 * @param options - Sampling strategy, kNeighbors, mNeighbors and kind.
 * @returns The resampler.
 * @example
 * ```ts
 * import { borderlineSmote } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.5], [1], [1.5], [2], [2.5], [3], [1.2], [1.4], [5]]
 * const r = borderlineSmote({ kNeighbors: 2, mNeighbors: 4 }).fitResample({ x, y: [0, 0, 0, 0, 0, 0, 0, 1, 1, 1] })
 * toFlat(r.y).filter((v) => v === 1).length // => 7
 * ```
 */
export function borderlineSmote(
  options: BorderlineSmoteOptions = {},
): ConfigurableResampler<ObservableResampler<BorderlineSmoteChannels>, BorderlineSmoteOptions> {
  return configurableResampler(borderlineSmoteWith, options)
}

// The resampler for one set of options.
function borderlineSmoteWith(options: BorderlineSmoteOptions): ObservableResampler<BorderlineSmoteChannels> {
  const k = options.kNeighbors ?? 5
  const mn = options.mNeighbors ?? 10
  const kind = options.kind ?? 'borderline-1'
  return observableResampler<BorderlineSmoteChannels>({
    name: 'borderline-smote',
    channels: BORDERLINE_SMOTE_FIT,
    fitResample: (data, fit, report) => {
      const c = classesOf(data, 'borderlineSmote')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'over',
      )
      const key = resolveKey(fit, 'borderlineSmote')
      const synthetic: number[][] = []
      const labels: number[] = []
      const provenance = syntheticRows()
      c.members.forEach((members, cls) => {
        const t = targets[cls]
        const label = c.classes[cls] ?? 0
        if (t === undefined || t <= members.length) return
        const danger = borderlineSamples(fromRows(c.m), c.labels, label, mn)
        report.at(cls)('neighbourhood/class', () => label)
        report.at(cls)('neighbourhood/danger', () => tensor(danger, { dtype: 'int32' }))
        if (danger.length === 0) return
        const xc = takeRows(c.m, members)
        const dangerView = takeRows(c.m, danger)
        const count = t - members.length
        const sameNbs = danger.map((_, r) => nearest(dangerView, r, xc, k + 1).slice(1))
        const same = { into: provenance, baseRows: danger, donorRows: members }
        if (kind === 'borderline-1') {
          synthetic.push(
            ...interpolate(foldIn(key, cls), dangerView, Array.from(danger.keys()), sameNbs, xc, count, 1, same),
          )
        } else {
          const share = toFlat(beta(foldIn(key, 1000 + cls), [1], 10, 10))[0] ?? 0.5
          const nSame = Math.floor(share * count)
          const others = Array.from({ length: c.m.n }, (_, i) => i).filter((i) => c.labels[i] !== label)
          const xo = takeRows(c.m, others)
          const otherNbs = danger.map((_, r) => nearest(dangerView, r, xo, k))
          synthetic.push(
            ...interpolate(foldIn(key, cls), dangerView, Array.from(danger.keys()), sameNbs, xc, nSame, 1, same),
          )
          synthetic.push(
            ...interpolate(
              foldIn(key, 2000 + cls),
              dangerView,
              Array.from(danger.keys()),
              otherNbs,
              xo,
              count - nSame,
              0.5,
              { into: provenance, baseRows: danger, donorRows: others },
            ),
          )
        }
        while (labels.length < synthetic.length) labels.push(label)
      })
      return assemble(
        c,
        Array.from({ length: c.m.n }, (_, i) => i),
        synthetic,
        labels,
        provenance,
      )
    },
  })
}

/**
 * The number of synthetic samples ADASYN generates from each sample of a class (He et al. 2008): proportional to the
 * share of other classes among its k nearest neighbours (over all data), normalised and rounded (numpy's `rint`).
 *
 * @param x - Features.
 * @param y - Labels.
 * @param label - The class.
 * @param total - The number of samples to generate.
 * @param k - Neighbours (default 5).
 * @returns Counts per member of the class, in index order.
 * @throws OmaiError with code `value` when no sample of the class has a neighbour of another class.
 * @example
 * ```ts
 * import { adasynCounts } from 'omai-engine/learn/preprocessing'
 * adasynCounts([[0], [1], [2], [10], [11]], [0, 0, 1, 1, 1], 0, 3, 2) // => [2, 2]
 * ```
 */
export function adasynCounts(x: LearnData['x'], y: LearnData['y'] & {}, label: number, total: number, k = 5): number[] {
  const c = classesOf({ x, y }, 'adasynCounts')
  const members = c.members[c.classes.indexOf(label)] ?? []
  const ratio = members.map((i) => nearest(c.m, i, c.m, k, i).filter((t) => c.labels[t] !== label).length / k)
  const sum = ratio.reduce((a, b) => a + b, 0)
  if (sum === 0) throw new OmaiError('value', 'adasyn: no sample has a neighbour of another class; use SMOTE')
  // numpy's rint rounds half to even.
  return ratio.map((r) => {
    const v = (r / sum) * total
    const f = Math.floor(v)
    return v - f === 0.5 ? (f % 2 === 0 ? f : f + 1) : Math.round(v)
  })
}

/**
 * ADASYN (He et al. 2008; imblearn ADASYN): like SMOTE, but each sample generates in proportion to how many of its
 * neighbours belong to other classes, focusing on the hard regions.
 *
 * @param options - The sampling strategy and kNeighbors.
 * @returns The resampler.
 * @example
 * ```ts
 * import { adasyn } from 'omai-engine/learn/preprocessing'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [4], [5], [2.5], [2.6], [9]]
 * const r = adasyn({ kNeighbors: 2 }).fitResample({ x, y: [0, 0, 0, 0, 0, 0, 1, 1, 1] })
 * toFlat(r.y).length > 9 // => true
 * ```
 */
export function adasyn(
  options: SmoteOptions = {},
): ConfigurableResampler<ObservableResampler<AdasynChannels>, SmoteOptions> {
  return configurableResampler(adasynWith, options)
}

// The resampler for one set of options.
function adasynWith(options: SmoteOptions): ObservableResampler<AdasynChannels> {
  const k = options.kNeighbors ?? 5
  return observableResampler<AdasynChannels>({
    name: 'adasyn',
    channels: ADASYN_FIT,
    fitResample: (data, fit, report) => {
      const c = classesOf(data, 'adasyn')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'over',
      )
      const key = resolveKey(fit, 'adasyn')
      const synthetic: number[][] = []
      const labels: number[] = []
      const provenance = syntheticRows()
      c.members.forEach((members, cls) => {
        const t = targets[cls]
        const label = c.classes[cls] ?? 0
        if (t === undefined || t <= members.length) return
        const counts = adasynCounts(fromRows(c.m), c.labels, label, t - members.length, k)
        report.at(cls)('neighbourhood/class', () => label)
        report.at(cls)('neighbourhood/rows', () => tensor([...members], { dtype: 'int32' }))
        report.at(cls)('neighbourhood/synthetic', () => tensor(counts, { dtype: 'int32' }))
        const xc = takeRows(c.m, members)
        const kk = Math.min(k, members.length - 1)
        members.forEach((_, r) => {
          const made = interpolate(
            foldIn(foldIn(key, cls), r),
            xc,
            [r],
            [nearest(xc, r, xc, kk, r)],
            xc,
            counts[r] ?? 0,
            1,
            { into: provenance, baseRows: members, donorRows: members },
          )
          for (const v of made) synthetic.push(v)
          for (const v of made.map(() => label)) labels.push(v)
        })
      })
      return assemble(
        c,
        Array.from({ length: c.m.n }, (_, i) => i),
        synthetic,
        labels,
        provenance,
      )
    },
  })
}

/**
 * Remove Tomek links (Tomek 1976; imblearn TomekLinks): pairs of mutual nearest neighbours of different classes; the
 * member of a resampled class (by default every class but the minority) is dropped.
 *
 * @param options - The sampling strategy (default `'auto'`, every class but the minority).
 * @returns The resampler.
 * @example
 * ```ts
 * import { tomekLinks } from 'omai-engine/learn/preprocessing'
 * const r = tomekLinks().fitResample({ x: [[0], [0.4], [0.6], [3], [3.2]], y: [0, 0, 1, 0, 0] })
 * Array.from(r.indices) // => [0, 2, 3, 4]
 * ```
 */
export function tomekLinks(
  options: RandomSamplerOptions = {},
): ConfigurableResampler<ObservableResampler<NoChannels>, RandomSamplerOptions> {
  return configurableResampler(tomekLinksWith, options)
}

// The resampler for one set of options.
function tomekLinksWith(options: RandomSamplerOptions): ObservableResampler<NoChannels> {
  return defineResampler({
    name: 'tomek-links',
    channels: NOTHING_TO_OBSERVE,
    fitResample: (data) => {
      const c = classesOf(data, 'tomekLinks')
      const targets = samplingTargets(
        c.members.map((m) => m.length),
        c.classes,
        options.samplingStrategy ?? 'auto',
        'under',
      )
      const keep = tomekKeep(
        c.m,
        Array.from({ length: c.m.n }, (_, i) => i),
        c.labels,
        (label) => targets[c.classes.indexOf(label)] !== undefined,
      )
      return assemble(c, keep, [], [])
    },
  })
}

/** Options of {@link nearMiss}. */
export interface NearMissOptions extends RandomSamplerOptions {
  /** The heuristic (default 1). */
  readonly version?: 1 | 2 | 3
  /** Minority neighbours averaged over (default 3). */
  readonly nNeighbors?: number
  /** Majority neighbours kept per minority sample in version 3 (default 3). */
  readonly nNeighborsVer3?: number
}

/**
 * NearMiss under-sampling (Mani and Zhang 2003; imblearn NearMiss): keep the majority samples closest to the minority
 * class, by the summed distance to their nearest minority samples (version 1), to their farthest (version 2), or, in
 * version 3, among the nearest majority neighbours of each minority sample, those farthest from the minority.
 *
 * @param options - version, nNeighbors, nNeighborsVer3 and the sampling strategy.
 * @returns The resampler.
 * @example
 * ```ts
 * import { nearMiss } from 'omai-engine/learn/preprocessing'
 * const r = nearMiss({ nNeighbors: 1 }).fitResample({ x: [[0], [1], [5], [9], [10]], y: [1, 0, 0, 0, 1] })
 * Array.from(r.indices) // => [0, 1, 3, 4]
 * ```
 */
export function nearMiss(
  options: NearMissOptions = {},
): ConfigurableResampler<ObservableResampler<NearMissChannels>, NearMissOptions> {
  return configurableResampler(nearMissWith, options)
}

// The resampler for one set of options.
function nearMissWith(options: NearMissOptions): ObservableResampler<NearMissChannels> {
  const version = options.version ?? 1
  const k = options.nNeighbors ?? 3
  const k3 = options.nNeighborsVer3 ?? 3
  return observableResampler<NearMissChannels>({
    name: 'near-miss',
    channels: NEAR_MISS_FIT,
    fitResample: (data, _fit, report) => {
      const c = classesOf(data, 'nearMiss')
      const counts = c.members.map((m) => m.length)
      const targets = samplingTargets(counts, c.classes, options.samplingStrategy ?? 'auto', 'under')
      const minority = counts.indexOf(counts.reduce((a, b) => Math.min(a, b)))
      const minorityRows = c.members[minority] ?? []
      const xmin = takeRows(c.m, minorityRows)
      const score = (view: MatrixView, r: number, nNb: number, fromEnd: boolean): number => {
        const d = Array.from(distancesFrom(view, r, xmin), Math.sqrt).sort((a, b) => a - b)
        const all = d.slice(0, nNb)
        const used = fromEnd ? all.slice(all.length - k) : all
        return used.reduce((a, b) => a + b, 0)
      }
      const rows = c.members.flatMap((members, cls) => {
        const t = targets[cls]
        if (t === undefined) return members
        const xc = takeRows(c.m, members)
        let candidates = Array.from(members.keys())
        if (version === 3) {
          const chosen = new Set<number>()
          minorityRows.forEach((_, r) => {
            for (const nb of nearest(xmin, r, xc, k3)) chosen.add(nb)
          })
          candidates = Array.from(chosen).sort((a, b) => a - b)
        }
        const scored = candidates.map((r) => ({
          r,
          s: version === 2 ? score(xc, r, minorityRows.length, true) : score(xc, r, k, false),
        }))
        scored.sort((a, b) => (version === 3 ? b.s - a.s : a.s - b.s))
        report.at(cls)('distance/class', () => c.classes[cls] ?? 0)
        report.at(cls)('distance/candidates', () =>
          tensor(
            scored.map((e) => members[e.r] ?? 0),
            { dtype: 'int32' },
          ),
        )
        report.at(cls)('distance/score', () => tensor(scored.map((e) => e.s)))
        return scored
          .slice(0, t)
          .map((e) => members[e.r] ?? 0)
          .sort((a, b) => a - b)
      })
      return assemble(
        c,
        rows.sort((a, b) => a - b),
        [],
        [],
      )
    },
  })
}
