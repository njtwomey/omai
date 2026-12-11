import { describe, expect, it } from 'vitest'
import { softmax, toArray, toFlat } from '../tensor/index.ts'
import { ngramModel } from '../text/index.ts'
import { generate } from './decoding/index.ts'
import { sequenceLogProb } from './language-model.ts'
import { ngramLanguageModel } from './ngram-language-model.ts'

const sentences = [
  ['a', 'b', 'a', 'b'],
  ['a', 'b', 'b'],
  ['b', 'a', 'a', 'b', 'a'],
  ['a', 'a', 'b'],
]
const model = ngramModel(sentences, { order: 3 })
const lm = ngramLanguageModel(model)
const words = model.vocabulary
const id = (w: string): number => words.indexOf(w)
const probs = (logits: Parameters<typeof softmax>[0]): number[][] => toArray(softmax(logits, -1)) as number[][]

describe('ngramLanguageModel', () => {
  it('has the model distribution at every position, with no start symbol in a row that has none', () => {
    const row = ['a', 'b', 'a', 'a'].map(id)
    const p = probs(lm.logits([row]))
    expect(p.length).toBe(1)
    const rows = p[0] as unknown as number[][]
    for (let t = 0; t < row.length; t++) {
      const context = row.slice(0, t + 1).map((i) => words[i] as string)
      const expected = model.distribution(context)
      for (let j = 0; j < words.length; j++) expect(rows[t]?.[j]).toBeCloseTo(expected[j] as number, 12)
    }
  })

  it('reads a leading end token as the start of the sequence, padded as in training', () => {
    const row = [model.eos, 'a', 'b'].map(id)
    const rows = (probs(lm.logits([row])) as unknown as number[][][])[0] as number[][]
    const pad = [model.bos, model.bos]
    const contexts = [pad, [...pad, 'a'], [...pad, 'a', 'b']]
    contexts.forEach((context, t) => {
      const expected = model.distribution(context)
      for (let j = 0; j < words.length; j++) expect(rows[t]?.[j]).toBeCloseTo(expected[j] as number, 12)
    })
  })

  it('scores a sentence the way the model does: the sum over the tokens after the start', () => {
    for (const sentence of sentences) {
      const row = [model.eos, ...sentence, model.eos].map(id)
      expect(sequenceLogProb(lm, row)).toBeCloseTo(model.sentenceLogProb(sentence), 11)
    }
  })

  it('renormalises over a restricted vocabulary', () => {
    const sub = ngramLanguageModel(model, { vocabulary: ['a', 'b'] })
    expect(sub.vocabSize).toBe(2)
    const rows = (probs(sub.logits([[0, 1]])) as unknown as number[][][])[0] as number[][]
    const full = model.distribution(['a', 'b'])
    const a = full[id('a')] as number
    const b = full[id('b')] as number
    expect(rows[1]?.[0]).toBeCloseTo(a / (a + b), 12)
    expect(rows[1]?.[1]).toBeCloseTo(b / (a + b), 12)
    expect(sub.tokenizer.encode('abba')).toEqual([0, 1, 1, 0])
    expect(sub.tokenizer.decode([0, 1, 1])).toBe('abb')
  })

  it('gives the same logits one step at a time as in one call, with the cache holding the tokens fed', () => {
    const row = [model.eos, 'a', 'b', 'a', 'a', 'b'].map(id)
    const whole = toFlat(lm.logits([row]))
    const first = lm.step?.([row.slice(0, 2)], lm.initCache?.(1) as never)
    expect(first?.cache).toEqual([row.slice(0, 2)])
    const second = lm.step?.([row.slice(2)], first?.cache as never)
    expect(second?.cache).toEqual([row])
    const pieces = [...toFlat(first?.logits as never), ...toFlat(second?.logits as never)]
    expect(pieces.length).toBe(whole.length)
    for (let i = 0; i < whole.length; i++) expect(pieces[i]).toBeCloseTo(whole[i] as number, 12)
  })

  it('runs greedy generation on a model that has learned a cycle', () => {
    const cycle = ngramLanguageModel(ngramModel([['a', 'b', 'a', 'b', 'a', 'b']], { order: 2, smoothing: 'mle' }))
    const r = generate(cycle, [cycle.tokenizer.bosId ?? 0], { maxNewTokens: 5 })
    expect(r.text).toBe('ababa')
    expect(r.finished).toBe('length')
  })

  it('tokenises words by spaces when the vocabulary has words, and refuses unknown or repeated tokens', () => {
    const wordModel = ngramLanguageModel(ngramModel([['the', 'cat', 'sat']], { order: 2 }))
    const ids = wordModel.tokenizer.encode('the cat sat')
    expect(wordModel.tokenizer.decode(ids)).toBe('the cat sat')
    // An unknown word is read as the unknown token.
    expect(wordModel.tokenizer.decode(wordModel.tokenizer.encode('the dog'))).toBe('the <unk>')
    expect(() => ngramLanguageModel(model, { vocabulary: ['a', 'zzz'] })).toThrow(/no token 'zzz'/)
    expect(() => ngramLanguageModel(model, { vocabulary: ['a', 'a'] })).toThrow(/repeated/)
    expect(() => ngramLanguageModel(model, { vocabulary: [] })).toThrow(/no tokens/)
    const strict = ngramLanguageModel(model, { vocabulary: ['a', 'b'] })
    expect(() => strict.tokenizer.encode('abc')).toThrow(/not a token/)
  })
})
