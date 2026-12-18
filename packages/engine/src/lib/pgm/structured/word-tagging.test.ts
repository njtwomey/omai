import { describe, expect, it } from 'vitest'
import { taggedEnglish } from '../../datasets/index.ts'
import { entityScores } from '../../metrics/index.ts'
import { key } from '../../random/index.ts'
import { crf } from './crf-estimator.ts'
import { hmmTagger } from './hmm-tagger.ts'
import { taggingData, wordExtractor } from './word-tagging.ts'

const of = (tags: 'pos' | 'entities') => ({
  train: taggingData(taggedEnglish({ tags, part: 'train' })),
  test: taggingData(taggedEnglish({ tags, part: 'test' })),
})

describe('word taggers on held-out English sentences', () => {
  it('tags parts of speech: the CRF above the HMM above the most frequent tag', () => {
    const { train, test } = of('pos')
    const gold = test.labels as string[][]
    const baseline = hmmTagger({ transitions: false }).fit(train).score(test.sequences, gold)
    const hmm = hmmTagger().fit(train).score(test.sequences, gold)
    const fitted = crf({ features: wordExtractor(), c2: 0.1, maxIterations: 40 }).fit(train)
    expect(hmm).toBeGreaterThan(baseline + 0.02)
    expect(fitted.score(test.sequences, gold)).toBeGreaterThan(hmm)
    expect(fitted.score(test.sequences, gold)).toBeGreaterThan(0.96)
  })

  it('finds names: whole entities, the same order', () => {
    const { train, test } = of('entities')
    const gold = test.labels as string[][]
    const f1 = (predicted: string[][]): number => entityScores(gold, predicted).f1
    const baseline = f1(hmmTagger({ transitions: false }).fit(train).predict(test.sequences))
    const hmm = f1(hmmTagger().fit(train).predict(test.sequences))
    const fitted = f1(crf({ features: wordExtractor(), c2: 0.1, maxIterations: 40 }).fit(train).predict(test.sequences))
    expect(hmm).toBeGreaterThan(baseline + 0.1)
    expect(fitted).toBeGreaterThan(hmm)
    expect(fitted).toBeGreaterThan(0.85)
  })

  it('can be watched learning: held-out accuracy rises over the steps of the fit', () => {
    const { train, test } = of('pos')
    const gold = test.labels as string[][]
    const session = crf({ features: wordExtractor(), c2: 0.1 }).session(train, {
      key: key(0),
      mode: 'eager',
      steps: 30,
    })
    const accuracy = [1, 5, 30].map((t) => session.fittedAt(t).score(test.sequences, gold))
    expect(accuracy[1]).toBeGreaterThan(accuracy[0] as number)
    expect(accuracy[2]).toBeGreaterThan((accuracy[1] as number) + 0.02)
    expect(accuracy[2]).toBeGreaterThan(0.95)
  })
})
