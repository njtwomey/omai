import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { decodeState, encodeState, recorder, runAlgorithm, tracePolicy } from '../trace/index.ts'
import {
  alignmentLayout,
  alignWords,
  fitWordAlignment,
  type TokenPairs,
  translationsOf,
  wordAlignmentAlgorithm,
  wordAlignmentModel,
} from './word-alignment.ts'

/** Sentences with repeated words and unequal lengths, where only the textbook's counts will do. */
const pairs: TokenPairs = {
  source: [
    ['the', 'dog', 'saw', 'the', 'cat'],
    ['the', 'cat'],
    ['a', 'dog'],
  ],
  target: [
    ['le', 'chien', 'voit', 'le', 'chat'],
    ['le', 'chat'],
    ['un', 'chien'],
  ],
}

/**
 * One EM step of Model 1 by brute force: the expected number of times each source word links to each target word,
 * summing over every alignment of every sentence, each weighed by its probability.
 */
function bruteStep(table: (s: string, t: string) => number): Map<string, number> {
  const counts = new Map<string, number>()
  for (const [n, source] of pairs.source.entries()) {
    const words = ['', ...source]
    const target = pairs.target[n] as readonly string[]
    let alignments: number[][] = [[]]
    for (let j = 0; j < target.length; j++) alignments = alignments.flatMap((a) => words.map((_, i) => [...a, i]))
    const weights = alignments.map((a) => a.reduce((p, i, j) => p * table(words[i] as string, target[j] as string), 1))
    const total = weights.reduce((a, b) => a + b, 0)
    for (const [k, a] of alignments.entries())
      for (const [j, i] of a.entries()) {
        const name = `${words[i]} ${target[j]}`
        counts.set(name, (counts.get(name) ?? 0) + (weights[k] as number) / total)
      }
  }
  return counts
}

describe('IBM word alignment', () => {
  it('counts as summing over every alignment would, repeated words included', () => {
    let table = new Map<string, number>()
    const uniform = new Set(pairs.target.flat()).size
    for (let step = 0; step < 3; step++) {
      const counts = bruteStep((s, t) => table.get(`${s} ${t}`) ?? 1 / uniform)
      const totals = new Map<string, number>()
      for (const [name, c] of counts) {
        const s = name.split(' ')[0] as string
        totals.set(s, (totals.get(s) ?? 0) + c)
      }
      table = new Map([...counts].map(([name, c]) => [name, c / (totals.get(name.split(' ')[0] as string) as number)]))
    }
    const model = fitWordAlignment(pairs, { model: 'ibm1', iterations: 3 })
    for (const [k, probability] of model.translation.entries()) {
      const name = `${model.source[model.pairSource[k] as number]} ${model.target[model.pairTarget[k] as number]}`
      expect(probability).toBeCloseTo(table.get(name) as number, 10)
    }
  })

  it('never loses likelihood, from Model 1 into Model 2, and records the alignments at every step', () => {
    const tape = recorder()
    const algorithm = wordAlignmentAlgorithm(pairs, { iterations: 4, warmup: 3 })
    const policy = tracePolicy({ maxTensorSize: 10_000 }, 'debug')
    const { state } = runAlgorithm(algorithm, { key: key(0), maxSteps: 7, tracer: tape, policy })
    expect(state.iteration).toBe(7)
    const likelihood = tape.events.flatMap((e) => (e.type === 'metric' && e.name === 'logLikelihood' ? [e.value] : []))
    expect(likelihood).toHaveLength(8)
    for (let i = 1; i < likelihood.length; i++)
      expect(likelihood[i]).toBeGreaterThanOrEqual((likelihood[i - 1] as number) - 1e-9)
    const best = tape.events.flatMap((e) => (e.type === 'tensor' && e.name === 'best' ? [e] : []))
    expect(best).toHaveLength(8)
  })

  it('gives each target word a distribution over NULL and its source words', () => {
    const model = fitWordAlignment(pairs, { iterations: 3 })
    const { posterior, offsets, alignments, logProbability } = alignWords(model, pairs)
    const layout = alignmentLayout(pairs)
    expect(offsets).toEqual(layout.offsets)
    expect(offsets).toEqual([0, 30, 36, 42])
    const values = toFlat(posterior)
    for (let link = 0; link < 30; link += 6)
      expect(values.slice(link, link + 6).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    expect(alignments.map((a) => a.length)).toEqual([5, 2, 2])
    expect(logProbability.every((p) => p < 0)).toBe(true)
    for (const rows of Object.values(model.positions))
      for (const row of rows) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10)
  })

  it('aligns words it has never seen by their position, or evenly', () => {
    const model = fitWordAlignment(pairs, { model: 'ibm1', iterations: 2 })
    const out = alignWords(model, { source: [['zebra']], target: [['zèbre']] })
    expect(toFlat(out.posterior)).toEqual([0.5, 0.5])
    expect(out.alignments).toEqual([[0]])
    expect(translationsOf(model, 'zebra')).toEqual([])
  })

  it('goes on from a serialised state as it would have', () => {
    const algorithm = wordAlignmentAlgorithm(pairs, { iterations: 2, warmup: 1 })
    let state = algorithm.init(key(0))
    const step = () => {
      state = algorithm.step(state, { t: 0, key: key(0), log: () => {}, wants: () => false } as never)
    }
    step()
    step()
    const again = decodeState(algorithm, JSON.parse(JSON.stringify(encodeState(algorithm, state))))
    step()
    const resumed = algorithm.step(again as never, { t: 0, key: key(0) } as never)
    expect(toFlat(resumed.translation)).toEqual(toFlat(state.translation))
    expect(wordAlignmentModel(pairs, resumed, { iterations: 2, warmup: 1 }).positions).toEqual(
      wordAlignmentModel(pairs, state, { iterations: 2, warmup: 1 }).positions,
    )
  })

  it('takes empty sentences and refuses what it cannot fit', () => {
    const model = fitWordAlignment({ source: [[], ['a']], target: [['x'], []] }, { iterations: 1 })
    expect(alignWords(model, { source: [[]], target: [['x']] }).alignments).toEqual([[null]])
    expect(() => wordAlignmentAlgorithm({ source: [['a']], target: [] })).toThrow(/source sentences/)
    expect(() => wordAlignmentAlgorithm({ source: [['a']], target: [[]] })).toThrow(/no target words/)
    expect(() => wordAlignmentAlgorithm(pairs, { model: 'ibm3' as never })).toThrow(/no model/)
    expect(() => wordAlignmentAlgorithm(pairs, { iterations: -1 })).toThrow(/non-negative/)
  })
})
