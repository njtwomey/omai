import { describe, expect, it } from 'vitest'
import { expectMatches, loadFixture } from '../../../testing/golden.ts'
import { sequenceLabelling } from '../../data/index.ts'
import { tensor } from '../../tensor/index.ts'
import { hmmTagger } from './hmm-tagger.ts'
import { taggingData } from './word-tagging.ts'

/** The fixture's tagged sentences as the taggers' data. */
function training(sentences: [string, string][][]) {
  const names = [...new Set(sentences.flat().map(([, tag]) => tag))]
  return taggingData(
    sequenceLabelling(
      sentences.map((s) => s.map(([word]) => word)),
      sentences.map((s) => s.map(([, tag]) => names.indexOf(tag))),
      names,
    ),
  )
}

describe('the counting tagger against nltk', () => {
  for (const c of loadFixture('pgm/structured/hmm_tagger').cases) {
    it(c.name, () => {
      const train = training(c.inputs[0] as [string, string][][])
      const test = c.inputs[1] as string[][]
      const want = c.output as { tags?: string[]; paths: string[][]; logLikelihood?: unknown; marginals?: unknown }
      if (c.fn === 'unigram') {
        const baseline = hmmTagger({ transitions: false, unknown: 'smooth' }).fit(train)
        expect(baseline.predict(test)).toEqual(want.paths)
        return
      }
      const tagger = hmmTagger({ alpha: c.params['alpha'] as number, unknown: 'smooth' })
        .withObservables({ predict: { 'query/marginals': true, 'query/logLikelihood': true } })
        .fit(train)
      expect(tagger.classes).toEqual(want.tags)
      const answer = tagger.query(test)
      expect(answer.predicted).toEqual(want.paths)
      expectMatches(answer.observed['query/logLikelihood'], want.logLikelihood, c.rtol, c.atol, c.name)
      expectMatches(answer.observed['query/marginals'], want.marginals, c.rtol, c.atol, c.name)
      const listed = answer.marginals.flat().map((row) => tagger.classes.map((tag) => row[tag] ?? 0))
      expectMatches(tensor(listed), want.marginals, c.rtol, c.atol, c.name)
    })
  }
})
