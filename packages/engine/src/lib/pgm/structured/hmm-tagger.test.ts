import { describe, expect, it } from 'vitest'
import { generate, sequenceLabelling } from '../../data/index.ts'
import { taggedCorpus, taggedEnglish } from '../../datasets/index.ts'
import { key } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { viterbi } from '../inference/chain.ts'
import { hmmTagger } from './hmm-tagger.ts'
import { taggingData } from './word-tagging.ts'

/** The share of tags that agree. */
function agreement(predicted: readonly (readonly string[])[], gold: readonly (readonly string[])[]): number {
  const right = predicted.flat().filter((tag, i) => tag === gold.flat()[i]).length
  return right / gold.flat().length
}

describe('the counting tagger on sentences from a known model', () => {
  const { data, truth } = generate(taggedCorpus, {
    key: key(4),
    knobs: { sentences: 4000, tags: 4, vocabulary: 80, ambiguity: 0.6, sparsity: 0.3 },
  })
  const part = (from: number, to: number) =>
    taggingData(sequenceLabelling(data.tokens.slice(from, to), data.tags.slice(from, to), data.tagNames))
  const train = part(0, 3600)
  const test = part(3600, 4000)
  const extra = truth?.extra as {
    initial: number[]
    transition: number[][]
    emission: number[][]
    vocabulary: string[]
  }
  const fitted = hmmTagger({ unknown: 'smooth', alpha: 0.01 }).fit(train)

  it('tags nearly as well as Viterbi under the true tables, and far better than a word at a time', () => {
    const best = test.sequences.map((words) => {
      const path = viterbi({
        logInitial: extra.initial.map(Math.log),
        logTransition: extra.transition.map((row) => row.map(Math.log)),
        logEmission: words.map((w) => extra.emission.map((row) => Math.log(row[extra.vocabulary.indexOf(w)] ?? 0))),
      }).path
      return path.map((k) => data.tagNames[k] as string)
    })
    const ceiling = agreement(best, test.labels as string[][])
    const baseline = hmmTagger({ transitions: false, unknown: 'smooth' }).fit(train)
    expect(fitted.score(test.sequences, test.labels as string[][])).toBeGreaterThan(ceiling - 0.01)
    expect(baseline.score(test.sequences, test.labels as string[][])).toBeLessThan(ceiling - 0.05)
  })

  it('recovers the transition table', () => {
    const order = data.tagNames.map((name) => fitted.classes.indexOf(name))
    const learnt = fitted.model.transition
    const errors = extra.transition.flatMap((row, i) =>
      row.map((p, j) => Math.abs(p - (learnt[order[i] as number]?.[order[j] as number] ?? 0))),
    )
    expect(Math.max(...errors)).toBeLessThan(0.05)
  })
})

describe('the counting tagger on the English sentences', () => {
  const train = taggingData(taggedEnglish({ part: 'train' }))
  const test = taggingData(taggedEnglish({ part: 'test' }))

  it('records what it counted', () => {
    const fitted = hmmTagger().withObservables({ fit: 'all' }).fit(train)
    const K = fitted.classes.length
    // Counting is one step, so each table is a series of one tensor.
    const only = (name: 'tagger/initial' | 'tagger/transition' | 'tagger/tagCounts') => {
      const [value] = fitted.observed[name].values
      if (value === undefined) throw new Error(`${name} was not written`)
      return value
    }
    const total = (name: 'tagger/initial' | 'tagger/tagCounts'): number => toFlat(only(name)).reduce((a, v) => a + v, 0)
    expect(only('tagger/transition').shape).toEqual([K, K])
    expect(total('tagger/initial')).toBeCloseTo(1, 12)
    expect(total('tagger/tagCounts')).toBe(train.sequences.flat().length)
    expect(toFlat(fitted.observed['tagger/words'].values)).toEqual([fitted.params.words])
  })

  it('says which words are new and how sure it is', () => {
    const tagger = hmmTagger().withObservables({ predict: 'all' }).fit(train)
    const sentences = [['the', 'zyzzyva', 'sleeps'], [], ['.']]
    const answer = tagger.query(sentences)
    expect(answer.predicted.map((s) => s.length)).toEqual([3, 0, 1])
    expect(Array.from(toFlat(answer.observed['query/offsets']))).toEqual([0, 3, 3, 4])
    expect(Array.from(toFlat(answer.observed['query/unknown']), Number)).toEqual([0, 1, 0, 0])
    expect(answer.observed['query/emissions'].shape).toEqual([4, tagger.classes.length])
    for (const row of answer.marginals.flat()) expect(Object.values(row).reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10)
    expect(toFlat(answer.observed['query/logLikelihood'])[1]).toBe(0)
  })

  it('comes back from its counts', () => {
    const tagger = hmmTagger({ alpha: 0.05 }).fit(train)
    const again = hmmTagger({ alpha: 0.05 }).revive(JSON.parse(JSON.stringify(tagger.serialise().params)))
    expect(again.predict(test.sequences)).toEqual(tagger.predict(test.sequences))
  })

  it('refuses sentences and tags that do not pair up', () => {
    expect(() => hmmTagger().fit({ ...train, labels: (train.labels ?? []).slice(1) })).toThrow(/words and/)
    expect(() => hmmTagger({ alpha: 0 }).fit(train)).toThrow(/alpha/)
    expect(() => hmmTagger().fit({ x: train.x } as typeof train)).toThrow(/tags/)
    const tagger = hmmTagger().fit(train)
    expect(() => tagger.score([['a']], [])).toThrow(/sentences/)
    expect(() => tagger.score([['a']], [['DET', 'NOUN']])).toThrow(/number of tags/)
  })
})
