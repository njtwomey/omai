import { describe, expect, it } from 'vitest'
import { generate } from '../../data/index.ts'
import { translationPairs } from '../../datasets/index.ts'
import { alignmentErrorRate, alignmentPairs } from '../../metrics/index.ts'
import { key } from '../../random/index.ts'
import { type Tensor, toFlat } from '../../tensor/index.ts'
import { alignmentData, wordAligner } from './word-aligner.ts'

const made = generate(translationPairs, { knobs: { sentences: 300 } })
const data = alignmentData(made.data)
const gold = alignmentPairs(made.truth?.extra?.['alignments'] as (number | null)[][])
const rate = (alignments: (number | null)[][]): number =>
  alignmentErrorRate(alignmentPairs(alignments), gold).estimate.value

/** The best links of a recorded step, sentence by sentence. */
function sentences(best: Tensor): (number | null)[][] {
  const flat = toFlat(best)
  let at = 0
  return data.target.map((words) =>
    words.map(() => {
      const source = flat[at++] as number
      return source < 0 ? null : source
    }),
  )
}

describe('the word aligner on sentences with known alignments', () => {
  it('finds the links: Model 2 better than Model 1, both far better than linking by position', () => {
    const diagonal = data.target.map((words, n) =>
      words.map((_, j) => {
        const length = (data.source[n] as readonly string[]).length
        return Math.round((j * (length - 1)) / Math.max(1, words.length - 1))
      }),
    )
    const first = wordAligner({ model: 'ibm1' }).fit(data).predict(data)
    const second = wordAligner().fit(data).predict(data)
    expect(rate(diagonal)).toBeGreaterThan(0.25)
    expect(rate(first)).toBeLessThan(0.15)
    expect(rate(second)).toBeLessThan(rate(first))
    expect(rate(second)).toBeLessThan(0.07)
  })

  it('learns what the words mean, and translates the same sentence however the adjective moves', () => {
    const fitted = wordAligner().fit(data)
    expect(['cat', 'house', 'black'].map((w) => fitted.translations(w, 1)[0]?.word)).toEqual([
      'chat',
      'maison',
      expect.stringMatching(/^noire?$/),
    ])
    expect(
      fitted
        .translations('not', 2)
        .map((t) => t.word)
        .sort(),
    ).toEqual(['ne', 'pas'])
    const sentence = {
      source: [['he', 'sees', 'the', 'black', 'dog']],
      target: [['il', 'voit', 'le', 'chien', 'noir']],
    }
    expect(fitted.predict(sentence)).toEqual([[0, 1, 2, 4, 3]])
    expect(fitted.score(data)).toBeGreaterThan(wordAligner({ model: 'ibm1' }).fit(data).score(data))
  })

  it('records the alignments, the likelihood and the table at every EM iteration', () => {
    const fitted = wordAligner({ iterations: 4, warmup: 4 }).withObservables({ fit: 'all' }).fit(data)
    const best = fitted.observed['alignment/best'].values
    expect(best).toHaveLength(9)
    const rates = best.map((b) => rate(sentences(b)))
    expect(rates[0]).toBeGreaterThan(0.6)
    expect(rates[8]).toBeLessThan(0.07)
    expect(toFlat(fitted.observed['em/phase'].values)).toEqual([1, 1, 1, 1, 1, 2, 2, 2, 2])
    const likelihood = toFlat(fitted.observed['em/logLikelihood'].values)
    for (let i = 1; i < likelihood.length; i++)
      expect(likelihood[i]).toBeGreaterThanOrEqual((likelihood[i - 1] as number) - 1e-9)
    const [last] = fitted.observed['alignment/translation'].values.slice(-1)
    expect(toFlat(last as Tensor)).toEqual(fitted.params.translation)
  })

  it('can be stepped: the model at any iteration of a session', () => {
    const session = wordAligner().session(data, { key: key(0), mode: 'eager' })
    const early = session.fittedAt(1)
    const late = session.fittedAt(20)
    expect(rate(late.predict(data))).toBeLessThan(rate(early.predict(data)) - 0.1)
    expect(late.translations('not', 1)[0]?.probability).toBeGreaterThan(
      early.translations('not', 1)[0]?.probability ?? 1,
    )
  })

  it('answers a query with every link’s probability', () => {
    const fitted = wordAligner().withObservables({ predict: 'all' }).fit(data)
    const answer = fitted.query({ source: [['the', 'house']], target: [['la', 'maison']] })
    expect(answer.predicted[0]).toHaveLength(2)
    expect(toFlat(answer.observed['query/offsets'])).toEqual([0, 6])
    expect(answer.observed['query/posterior'].shape).toEqual([6])
    expect(toFlat(answer.observed['query/logProbability'])[0]).toBeLessThan(0)
  })

  it('comes back from its parameters', () => {
    const fitted = wordAligner().fit(data)
    const again = wordAligner().revive(JSON.parse(JSON.stringify(fitted.serialise().params)))
    expect(again.predict(data)).toEqual(fitted.predict(data))
  })

  it('refuses data that is not sentence pairs', () => {
    expect(() => wordAligner().fit({ x: data.x } as typeof data)).toThrow(/sentence pairs/)
  })
})
