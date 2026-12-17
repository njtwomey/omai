/**
 * Word alignment in parallel sentences, the first two IBM translation models (Brown et al. 1993), fitted by
 * expectation-maximisation: which source word each target word translates. Model 1 has only a table of translation
 * probabilities, `t(target word | source word)`; Model 2 adds where in the sentence a link is likely,
 * `d(source position | target position, the two lengths)`, and starts from Model 1's table. A source sentence has an
 * extra NULL word that target words with no counterpart align to. One step of the algorithm is one EM iteration, after
 * which the table, the link posteriors and the best alignment of every sentence can be read. nltk's `IBMModel1` and
 * `IBMModel2` give the same numbers when no target sentence repeats a word (nltk shares a repeated word's posterior
 * among its occurrences; each word is treated here as the model says, on its own).
 *
 * @index function IBM word alignment Models 1 and 2 by EM, alignments at every step.
 */

import { OmaiError } from '../base/index.ts'
import { key } from '../random/index.ts'
import {
  div,
  log,
  maximum,
  mul,
  ones,
  segmentSum,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  toFlat,
} from '../tensor/index.ts'
import { type Algorithm, channels, runAlgorithm } from '../trace/index.ts'

/** Parallel sentences as words: sentence `i` of `target` translates sentence `i` of `source`. */
export interface TokenPairs {
  readonly source: readonly (readonly string[])[]
  readonly target: readonly (readonly string[])[]
}

/** Which translation model: `ibm1` the word table alone, `ibm2` the table and the positions. */
export type AlignmentModelKind = 'ibm1' | 'ibm2'

/** Options of {@link wordAlignmentAlgorithm}. */
export interface WordAlignmentOptions {
  /** The model (default `ibm2`). */
  readonly model?: AlignmentModelKind
  /** EM iterations of the model (default 10). */
  readonly iterations?: number
  /** For `ibm2`, the Model 1 iterations before it (default twice `iterations`, as nltk). */
  readonly warmup?: number
}

/** A fitted alignment model as plain JSON. */
export interface WordAlignmentModel {
  readonly kind: AlignmentModelKind
  /** The source words; the first is the NULL word, written as the empty string. */
  readonly source: string[]
  /** The target words. */
  readonly target: string[]
  /** For each entry of the table, its source word (an index into `source`). */
  readonly pairSource: number[]
  /** For each entry of the table, its target word (an index into `target`). */
  readonly pairTarget: number[]
  /** `t(target | source)` of each entry: pairs of words that never share a sentence have no entry. */
  readonly translation: number[]
  /**
   * Model 2's positions, for each pair of lengths `"l,m"` seen: `[m][l + 1]`, the probability that target position
   * `j` links to source position `i` (0 is NULL). Empty for Model 1.
   */
  readonly positions: Record<string, number[][]>
}

/** The state of an alignment fit after some EM iterations. */
export interface WordAlignmentState {
  /** EM iterations done. */
  readonly iteration: number
  /** `t(target | source)` of each co-occurring pair of words `[pairs]`. */
  readonly translation: Tensor<'float64'>
  /** Model 2's position probabilities `[cells]`, once Model 2 has made a step. */
  readonly positions: Tensor<'float64'> | null
  /** The probability of every link under this table: each target word over the source words of its sentence. */
  readonly posterior: Tensor<'float64'>
  /** The log probability of the target sentences given the source sentences. */
  readonly logLikelihood: number
  /** The largest change of a translation probability in the last iteration. */
  readonly change: number
}

/**
 * Where everything sits: one link for every target word and every source word (NULL first) of its sentence, in the order
 * of the sentences, then the target positions, then the source positions.
 */
export interface AlignmentLayout {
  readonly source: string[]
  readonly target: string[]
  readonly pairSource: number[]
  readonly pairTarget: number[]
  /** The table entry of each link; `pairs` (one past the table) for a pair of words with none. */
  readonly linkPair: Tensor<'int32'>
  /** The target word (counting through the corpus) of each link. */
  readonly linkToken: Tensor<'int32'>
  /** The position cell of each link: `(l, m, j, i)`. */
  readonly linkCell: Tensor<'int32'>
  /** For each cell, its row `(l, m, j)`, over which the positions sum to one. */
  readonly cellRow: Tensor<'int32'>
  /** The number of position rows. */
  readonly rows: number
  /** The first cell of each pair of lengths `"l,m"`. */
  readonly lengths: ReadonlyMap<string, number>
  /** Where the links of each sentence start, and the total `[sentences + 1]`. */
  readonly offsets: number[]
  /** The source length and target length of each sentence. */
  readonly sizes: readonly (readonly [number, number])[]
}

const NULL_WORD = ''

/**
 * Lay out the links of parallel sentences, against the words and table of a fitted model when one is given.
 *
 * @param pairs - The sentences.
 * @param model - A fitted model, whose vocabularies and table entries are kept.
 * @returns The layout.
 * @concept word-alignment
 * @example
 * ```ts
 * import { alignmentLayout } from 'omai-engine/text'
 * const layout = alignmentLayout({ source: [['the', 'house']], target: [['la', 'maison']] })
 * layout.offsets // => [0, 6]
 * layout.source // => ['', 'the', 'house']
 * ```
 */
export function alignmentLayout(pairs: TokenPairs, model?: WordAlignmentModel): AlignmentLayout {
  if (pairs.source.length !== pairs.target.length)
    throw new OmaiError(
      'shape',
      `word alignment: ${pairs.source.length} source sentences and ${pairs.target.length} target sentences`,
    )
  const source = model === undefined ? [...new Set([NULL_WORD, ...pairs.source.flat()])] : model.source
  const target = model === undefined ? [...new Set(pairs.target.flat())] : model.target
  const sourceId = new Map(source.map((w, i) => [w, i]))
  const targetId = new Map(target.map((w, i) => [w, i]))
  const pairSource = model === undefined ? [] : model.pairSource
  const pairTarget = model === undefined ? [] : model.pairTarget
  const entries = new Map(pairSource.map((s, k) => [`${s},${pairTarget[k]}`, k]))
  const entry = (s: number | undefined, t: number | undefined): number => {
    if (model !== undefined) return entries.get(`${s},${t}`) ?? pairSource.length
    const name = `${s},${t}`
    let k = entries.get(name)
    if (k === undefined) {
      k = pairSource.length
      entries.set(name, k)
      pairSource.push(s as number)
      pairTarget.push(t as number)
    }
    return k
  }
  const linkPair: number[] = []
  const linkToken: number[] = []
  const linkCell: number[] = []
  const cellRow: number[] = []
  const lengths = new Map<string, number>()
  const offsets = [0]
  const sizes: [number, number][] = []
  let token = 0
  let rows = 0
  for (const [n, words] of pairs.source.entries()) {
    const sentence = pairs.target[n] as readonly string[]
    const l = words.length
    const m = sentence.length
    sizes.push([l, m])
    let first = lengths.get(`${l},${m}`)
    if (first === undefined) {
      first = cellRow.length
      lengths.set(`${l},${m}`, first)
      for (let j = 0; j < m; j++, rows++) for (let i = 0; i <= l; i++) cellRow.push(rows)
    }
    const ids = [sourceId.get(NULL_WORD), ...words.map((w) => sourceId.get(w))]
    for (const [j, word] of sentence.entries()) {
      for (const [i, s] of ids.entries()) {
        linkPair.push(entry(s, targetId.get(word)))
        linkToken.push(token)
        linkCell.push(first + j * (l + 1) + i)
      }
      token++
    }
    offsets.push(linkPair.length)
  }
  const int32 = (ids: number[]): Tensor<'int32'> => tensor(ids, { dtype: 'int32' })
  return {
    source,
    target,
    pairSource,
    pairTarget,
    linkPair: int32(linkPair),
    linkToken: int32(linkToken),
    linkCell: int32(linkCell),
    cellRow: int32(cellRow),
    rows,
    lengths,
    offsets,
    sizes,
  }
}

/** The smallest probability an estimate is given, as nltk (and near GIZA++). */
const FLOOR = 1e-12

/** The posterior of every link, and the log of what each target word's links sum to, added up. */
function expectation(
  layout: AlignmentLayout,
  translation: Tensor,
  positions: Tensor | null,
): { readonly posterior: Tensor<'float64'>; readonly logSum: number } {
  const lexical = take(translation, layout.linkPair, 0)
  const score = (positions === null ? lexical : mul(lexical, take(positions, layout.linkCell, 0))) as Tensor
  const tokens = layout.sizes.reduce((total, [, m]) => total + m, 0)
  const total = segmentSum(score, layout.linkToken, tokens) as Tensor
  return {
    posterior: div(score, take(total, layout.linkToken, 0)) as Tensor<'float64'>,
    logSum: toFlat(sum(log(total)) as Tensor)[0] as number,
  }
}

/** Counts in proportion within their groups. */
function proportions(counts: Tensor, group: Tensor<'int32'>, groups: number): Tensor<'float64'> {
  const totals = segmentSum(counts, group, groups) as Tensor
  return maximum(div(counts, take(totals, group, 0)), FLOOR) as Tensor<'float64'>
}

/** What a model is worth with no positions: every source word, NULL too, as likely as any other. */
const uniformPositions = (layout: AlignmentLayout): number =>
  layout.sizes.reduce((total, [l, m]) => total + m * Math.log(l + 1), 0)

/**
 * The EM fit of IBM Model 1 or Model 2 as an algorithm: one step is one iteration, and each state has the table, the
 * link posteriors and the log-likelihood under it. Model 2 runs Model 1's iterations first (its table is where Model 2
 * starts); the log-likelihood never decreases, the switch included. Traced tensors: `translation` (the table),
 * `posterior` (every link), `best` (the source position each target word links to, -1 for NULL) and, for Model 2,
 * `positions`.
 *
 * @param pairs - The parallel sentences, as words.
 * @param options - Model and iterations.
 * @returns The algorithm; `alignmentLayout(pairs)` says where each entry of its tensors belongs.
 * @concept word-alignment
 * @concept expectation-maximisation
 * @example
 * ```ts
 * import { wordAlignmentAlgorithm } from 'omai-engine/text'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const pairs = { source: [['the', 'house'], ['the', 'book']], target: [['das', 'haus'], ['das', 'buch']] }
 * const { state } = runAlgorithm(wordAlignmentAlgorithm(pairs, { model: 'ibm1', iterations: 5 }), { key: key(0) })
 * state.iteration // => 5
 * ```
 */
export function wordAlignmentAlgorithm(
  pairs: TokenPairs,
  options: WordAlignmentOptions = {},
): Algorithm<WordAlignmentState, never> {
  const model = options.model ?? 'ibm2'
  const iterations = options.iterations ?? 10
  const warmup = model === 'ibm2' ? (options.warmup ?? 2 * iterations) : 0
  if (model !== 'ibm1' && model !== 'ibm2') throw new OmaiError('value', `word alignment: no model '${model}'`)
  if (!Number.isInteger(iterations) || iterations < 0 || !Number.isInteger(warmup) || warmup < 0)
    throw new OmaiError('value', 'word alignment: iterations and warmup must be non-negative integers')
  const layout = alignmentLayout(pairs)
  const size = layout.pairSource.length
  if (size === 0) throw new OmaiError('value', 'word alignment: no target words to align')
  const words = layout.source.length
  const pairSource = tensor(layout.pairSource, { dtype: 'int32' })
  const tokens = layout.sizes.reduce((total, [, m]) => total + m, 0)
  const links = layout.offsets.at(-1) as number
  const cells = layout.cellRow.shape[0] as number
  const total = warmup + iterations
  const state = (
    iteration: number,
    translation: Tensor<'float64'>,
    positions: Tensor<'float64'> | null,
    change: number,
  ): WordAlignmentState => {
    const { posterior, logSum } = expectation(layout, translation, positions)
    const logLikelihood = positions === null ? logSum - uniformPositions(layout) : logSum
    return { iteration, translation, positions, posterior, logLikelihood, change }
  }
  return {
    name: model,
    config: { model, iterations, warmup },
    schema: channels({
      metrics: {
        logLikelihood: {
          description: 'the log probability of the target sentences given the source sentences',
          direction: 'higher',
          quantity: 'objective',
        },
        perplexity: { description: 'the perplexity of a target word', direction: 'lower' },
        change: {
          description: 'the largest change of a translation probability',
          direction: 'lower',
          quantity: 'change',
        },
      },
      tensors: {
        translation: { role: 'param', description: 't(target word | source word), by table entry', shape: [size] },
        posterior: { role: 'state', description: 'the probability of each link', shape: [links] },
        best: { role: 'state', description: 'the source position each target word links to, -1 NULL', shape: [tokens] },
        ...(model === 'ibm2'
          ? { positions: { role: 'param' as const, description: 'd(source position | j, l, m)', shape: [cells] } }
          : {}),
      },
    }),
    init: () => state(0, div(ones([size]), layout.target.length) as Tensor<'float64'>, null, 0),
    step: (s) => {
      const counts = segmentSum(s.posterior, layout.linkPair, size) as Tensor
      const translation = proportions(counts, pairSource, words)
      const positional = model === 'ibm2' && s.iteration >= warmup
      const positions = positional
        ? proportions(segmentSum(s.posterior, layout.linkCell, cells) as Tensor, layout.cellRow, layout.rows)
        : null
      const change = Math.max(...toFlat(sub(translation, s.translation) as Tensor).map(Math.abs))
      return state(s.iteration + 1, translation, positions, change)
    },
    done: (s) => (Number.isNaN(s.logLikelihood) ? 'diverged' : s.iteration >= total ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the ${total} EM iterations asked for` : undefined),
    observe: (s) => ({
      metrics: {
        logLikelihood: s.logLikelihood,
        perplexity: Math.exp(-s.logLikelihood / tokens),
        change: s.change,
      },
      tensors: {
        translation: { role: 'param', value: toFlat(s.translation), shape: [size] },
        posterior: { role: 'state', value: toFlat(s.posterior), shape: [links] },
        best: { role: 'state', value: bestLinks(layout, s.posterior), shape: [tokens] },
        ...(model === 'ibm2'
          ? {
              positions: {
                role: 'param' as const,
                value: s.positions === null ? toFlat(initialPositions(layout)) : toFlat(s.positions),
                shape: [cells],
              },
            }
          : {}),
      },
    }),
    serialise: (s) => ({
      iteration: s.iteration,
      translation: toFlat(s.translation),
      positions: s.positions === null ? null : toFlat(s.positions),
      change: s.change,
    }),
    deserialise: (json) => {
      const s = json as unknown as {
        iteration: number
        translation: number[]
        positions: number[] | null
        change: number
      }
      return state(s.iteration, tensor(s.translation), s.positions === null ? null : tensor(s.positions), s.change)
    },
  }
}

/** The positions before Model 2 has learnt any: every source position and NULL the same. */
function initialPositions(layout: AlignmentLayout): Tensor<'float64'> {
  const cells = layout.cellRow.shape[0] as number
  return proportions(ones([cells]), layout.cellRow, layout.rows)
}

/**
 * The best link of every target word: the source position (0 the first word) with the highest posterior, or -1 for
 * NULL. A tie goes to the last source position, and NULL wins only when it beats them all, as nltk.
 *
 * @param layout - The layout of the sentences.
 * @param posterior - The posterior of every link.
 * @returns One position per target word, in the order of the corpus.
 * @concept word-alignment
 * @example
 * ```ts
 * import { alignmentLayout, bestLinks } from 'omai-engine/text'
 * import { tensor } from 'omai-engine/tensor'
 * const layout = alignmentLayout({ source: [['a', 'b']], target: [['x', 'y']] })
 * bestLinks(layout, tensor([0.6, 0.2, 0.2, 0.1, 0.45, 0.45])) // => [-1, 1]
 * ```
 */
export function bestLinks(layout: AlignmentLayout, posterior: Tensor): number[] {
  const values = toFlat(posterior)
  const best: number[] = []
  let link = 0
  for (const [l, m] of layout.sizes) {
    for (let j = 0; j < m; j++) {
      let top = values[link] as number
      let position = -1
      for (let i = 1; i <= l; i++) {
        const value = values[link + i] as number
        if (value >= top) {
          top = value
          position = i - 1
        }
      }
      best.push(position)
      link += l + 1
    }
  }
  return best
}

/**
 * The model in a state of a fit, as plain JSON.
 *
 * @param pairs - The sentences the fit ran on.
 * @param state - A state of `wordAlignmentAlgorithm` over them.
 * @param options - The options it was run with.
 * @returns The model.
 * @concept word-alignment
 * @example
 * ```ts
 * import { wordAlignmentAlgorithm, wordAlignmentModel } from 'omai-engine/text'
 * import { key } from 'omai-engine/random'
 * const pairs = { source: [['a']], target: [['x']] }
 * const algorithm = wordAlignmentAlgorithm(pairs, { model: 'ibm1' })
 * // one probability for NULL and one for 'a', each sure of the only target word
 * wordAlignmentModel(pairs, algorithm.init(key(0)), { model: 'ibm1' }).translation // => [1, 1]
 * ```
 */
export function wordAlignmentModel(
  pairs: TokenPairs,
  state: WordAlignmentState,
  options: WordAlignmentOptions = {},
): WordAlignmentModel {
  const layout = alignmentLayout(pairs)
  const kind = options.model ?? 'ibm2'
  const positions: Record<string, number[][]> = {}
  if (kind === 'ibm2') {
    const flat = toFlat(state.positions ?? initialPositions(layout))
    for (const [name, first] of layout.lengths) {
      const [l, m] = name.split(',').map(Number) as [number, number]
      positions[name] = Array.from({ length: m }, (_, j) => flat.slice(first + j * (l + 1), first + (j + 1) * (l + 1)))
    }
  }
  return {
    kind,
    source: layout.source,
    target: layout.target,
    pairSource: layout.pairSource,
    pairTarget: layout.pairTarget,
    translation: toFlat(state.translation),
    positions,
  }
}

/**
 * Fit an alignment model: the algorithm run to its last iteration.
 *
 * @param pairs - The parallel sentences.
 * @param options - Model and iterations.
 * @returns The model.
 * @concept word-alignment
 * @example
 * ```ts
 * import { fitWordAlignment, translationsOf } from 'omai-engine/text'
 * const pairs = {
 *   source: [['the', 'house'], ['the', 'book'], ['a', 'book']],
 *   target: [['das', 'haus'], ['das', 'buch'], ['ein', 'buch']],
 * }
 * translationsOf(fitWordAlignment(pairs, { model: 'ibm1' }), 'book', 1)[0]?.word // => 'buch'
 * ```
 */
export function fitWordAlignment(pairs: TokenPairs, options: WordAlignmentOptions = {}): WordAlignmentModel {
  // EM from a uniform table draws nothing: the key is the runner's.
  const iterations = options.iterations ?? 10
  const steps = iterations + (options.model === 'ibm1' ? 0 : (options.warmup ?? 2 * iterations))
  const { state } = runAlgorithm(wordAlignmentAlgorithm(pairs, options), { key: key(0), maxSteps: steps })
  return wordAlignmentModel(pairs, state, options)
}

/**
 * The likeliest translations of a source word under a model's table (the empty string is the NULL word).
 *
 * @param model - A fitted model.
 * @param word - The source word.
 * @param count - How many to return (default 5).
 * @returns The target words with their probabilities, likeliest first; empty for a word never seen.
 * @concept word-alignment
 * @example
 * ```ts
 * import { fitWordAlignment, translationsOf } from 'omai-engine/text'
 * const model = fitWordAlignment({ source: [['a']], target: [['x']] }, { model: 'ibm1' })
 * translationsOf(model, 'a') // => [{ word: 'x', probability: 1 }]
 * ```
 */
export function translationsOf(
  model: WordAlignmentModel,
  word: string,
  count = 5,
): { word: string; probability: number }[] {
  const s = model.source.indexOf(word)
  return model.pairSource
    .flatMap((source, k) =>
      source === s
        ? [{ word: model.target[model.pairTarget[k] as number] as string, probability: model.translation[k] as number }]
        : [],
    )
    .sort((a, b) => b.probability - a.probability)
    .slice(0, count)
}

/** The links of sentences under a fitted model. */
export interface Aligned {
  /** For each sentence, the source position of each target word, `null` for NULL. */
  readonly alignments: (number | null)[][]
  /** The posterior of every link, laid out as `alignmentLayout` says `[links]`. */
  readonly posterior: Tensor<'float64'>
  /** Where each sentence's links start, and the total. */
  readonly offsets: number[]
  /** The log probability of each target sentence given its source sentence. */
  readonly logProbability: number[]
}

/**
 * Align parallel sentences with a fitted model. A pair of words the model has no entry for takes the floor probability,
 * so a word never seen links by position alone (Model 2) or evenly (Model 1).
 *
 * @param model - A fitted model.
 * @param pairs - The sentences to align.
 * @returns The best links, every link's posterior and each sentence's log probability.
 * @concept word-alignment
 * @example
 * ```ts
 * import { alignWords, fitWordAlignment } from 'omai-engine/text'
 * const pairs = {
 *   source: [['the', 'house'], ['the', 'book'], ['a', 'book']],
 *   target: [['das', 'haus'], ['das', 'buch'], ['ein', 'buch']],
 * }
 * const model = fitWordAlignment(pairs, { model: 'ibm1' })
 * alignWords(model, { source: [['a', 'house']], target: [['ein', 'haus']] }).alignments // => [[0, 1]]
 * ```
 */
export function alignWords(model: WordAlignmentModel, pairs: TokenPairs): Aligned {
  const layout = alignmentLayout(pairs, model)
  const translation = tensor([...model.translation, FLOOR])
  let positions: Tensor | null = null
  if (model.kind === 'ibm2') {
    const flat: number[] = []
    for (const [name] of layout.lengths) {
      const [l, m] = name.split(',').map(Number) as [number, number]
      const known = model.positions[name]
      for (let j = 0; j < m; j++) for (let i = 0; i <= l; i++) flat.push(known?.[j]?.[i] ?? 1 / (l + 1))
    }
    positions = tensor(flat)
  }
  const { posterior } = expectation(layout, translation, positions)
  const best = bestLinks(layout, posterior)
  const scores = toFlat(
    (positions === null
      ? take(translation, layout.linkPair, 0)
      : mul(take(translation, layout.linkPair, 0), take(positions, layout.linkCell, 0))) as Tensor,
  )
  const alignments: (number | null)[][] = []
  const logProbability: number[] = []
  let link = 0
  let token = 0
  for (const [l, m] of layout.sizes) {
    const sentence: (number | null)[] = []
    let total = 0
    for (let j = 0; j < m; j++, token++) {
      const position = best[token] as number
      sentence.push(position < 0 ? null : position)
      let among = 0
      for (let i = 0; i <= l; i++, link++) among += scores[link] as number
      total += Math.log(positions === null ? among / (l + 1) : among)
    }
    alignments.push(sentence)
    logProbability.push(total)
  }
  return { alignments, posterior, offsets: layout.offsets, logProbability }
}
