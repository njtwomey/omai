/**
 * Episodes for few-shot classification: from a labelled dataset, an episode picks `ways` classes, and `shots` support
 * and `queries` query examples of each, without overlap. The support and the query rows are ordered by class in blocks
 * and labelled 0 to ways - 1 (the original labels are in `classes`), the layout the prototypical loss and
 * `prototypeClassifier` take, and an episode is also the support-and-query task `metaLearn` takes.
 */

import { OmaiError } from '../base/index.ts'
import { choice, foldIn, type Key } from '../random/index.ts'
import { asTensor, concat, full, type Tensor, type TensorLike, take, toFlat } from '../tensor/index.ts'

/** The rows of a labelled dataset. */
export interface LabelledRows {
  /** Inputs `[n, ...]`. */
  readonly x: TensorLike
  /** The class of each row `[n]`. */
  readonly y: TensorLike
}

/** The shape of an episode. */
export interface EpisodeOptions {
  /** Classes per episode. */
  readonly ways: number
  /** Support examples per class. */
  readonly shots: number
  /** Query examples per class (default as many as the shots). */
  readonly queries?: number
}

/** One few-shot episode. */
export interface Episode {
  /** The original labels of the episode's classes, in the order of the episode's labels 0 to ways - 1. */
  readonly classes: readonly number[]
  /** The support set: `ways * shots` rows ordered by class, labelled by episode label. */
  readonly support: { readonly x: Tensor; readonly y: Tensor }
  /** The query set: `ways * queries` rows ordered by class. */
  readonly query: { readonly x: Tensor; readonly y: Tensor }
  readonly ways: number
  readonly shots: number
  readonly queries: number
}

/**
 * One few-shot episode: `ways` classes drawn without replacement, and for each `shots + queries` of its rows drawn
 * without replacement, the first `shots` the support and the rest the query set.
 *
 * @param data - The rows and their classes.
 * @param options - Ways, shots, queries and the key.
 * @returns The episode.
 * @throws OmaiError with code `value` when there are fewer classes than `ways` or a chosen class has fewer than `shots + queries` rows.
 * @concept few-shot-learning
 * @index function A few-shot episode: ways, shots and queries drawn from a labelled dataset.
 * @example
 * ```ts
 * import { fewShotEpisode } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const e = fewShotEpisode({ x, y: [0, 0, 0, 0, 1, 1, 1, 1] }, { ways: 2, shots: 1, queries: 2, key: key(0) })
 * [e.support.x.shape[0], e.query.x.shape[0]] // => [2, 4]
 * ```
 */
export function fewShotEpisode(data: LabelledRows, options: EpisodeOptions & { readonly key: Key }): Episode {
  const { ways, shots, key } = options
  const queries = options.queries ?? shots
  const x = asTensor(data.x)
  const labels = Array.from(toFlat(asTensor(data.y)))
  const rowsOf = new Map<number, number[]>()
  labels.forEach((label, row) => {
    rowsOf.set(label, [...(rowsOf.get(label) ?? []), row])
  })
  const classes = [...rowsOf.keys()].sort((a, b) => a - b)
  if (classes.length < ways) throw new OmaiError('value', `fewShotEpisode: ${ways} ways from ${classes.length} classes`)
  const chosen = Array.from(
    choice(foldIn(key, 0), classes.length, ways, { replace: false }).data,
    (i) => classes[i] ?? 0,
  )
  const picked = chosen.map((c, i) => {
    const rows = rowsOf.get(c) ?? []
    if (rows.length < shots + queries) {
      throw new OmaiError(
        'value',
        `fewShotEpisode: class ${c} has ${rows.length} rows, fewer than ${shots} shots + ${queries} queries`,
      )
    }
    return Array.from(
      choice(foldIn(key, 1 + i), rows.length, shots + queries, { replace: false }).data,
      (j) => rows[j] ?? 0,
    )
  })
  const part = (lo: number, hi: number): { x: Tensor; y: Tensor } => ({
    x: take(
      x,
      picked.flatMap((rows) => rows.slice(lo, hi)),
      0,
    ) as Tensor,
    y: concat(
      chosen.map((_, i) => full([hi - lo], i, { dtype: 'int32' })),
      0,
    ) as Tensor,
  })
  return { classes: chosen, support: part(0, shots), query: part(shots, shots + queries), ways, shots, queries }
}

/**
 * Several episodes from one dataset, each from its own key derived from `key`.
 *
 * @param data - The rows and their classes.
 * @param options - Ways, shots, queries, the key and the number of episodes (default 1).
 * @returns The episodes.
 * @throws OmaiError as {@link fewShotEpisode}.
 * @concept few-shot-learning
 * @index function Several few-shot episodes drawn from one dataset.
 * @example
 * ```ts
 * import { fewShotEpisodes } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const rows = { x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }
 * fewShotEpisodes(rows, { ways: 2, shots: 1, queries: 1, count: 3, key: key(0) }).length // => 3
 * ```
 */
export function fewShotEpisodes(
  data: LabelledRows,
  options: EpisodeOptions & { readonly key: Key; readonly count?: number },
): Episode[] {
  return Array.from({ length: options.count ?? 1 }, (_, i) =>
    fewShotEpisode(data, { ...options, key: foldIn(options.key, i) }),
  )
}

/**
 * An episode sampler: a function from a key to an episode, the `sampleTask` of `metaLearn` (an episode has the `support`
 * and `query` sets with `x` and `y` it expects).
 *
 * @param data - The rows and their classes.
 * @param options - Ways, shots and queries.
 * @returns The sampler.
 * @concept few-shot-learning
 * @index function Sampler of few-shot episodes for episodic training.
 * @example
 * ```ts
 * import { episodeSampler } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const sample = episodeSampler({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }, { ways: 2, shots: 1, queries: 1 })
 * sample(key(0)).classes.length // => 2
 * ```
 */
export function episodeSampler(data: LabelledRows, options: EpisodeOptions): (key: Key) => Episode {
  return (key) => fewShotEpisode(data, { ...options, key })
}
