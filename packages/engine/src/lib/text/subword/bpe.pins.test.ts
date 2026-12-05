// Byte-pair encoding of a word pinned bit for bit: each merge rebuilt the symbol list and sorted the candidate pairs, so a word of n
// characters cost n squared; without dropout the merges now come from a heap of ranks over a linked list. Each pin is a hash of the
// tokens (text, id and span) of many words under one model: plain, with a continuing prefix, an end-of-word suffix, both, byte level,
// fused unknown tokens, byte fallback, whole words kept by ignoreMerges, and dropout. The words are short and long (hundreds of
// characters), periodic, with characters the model does not know, with surrogate pairs, and empty.

import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../../testing/pins.ts'
import { key, uniform } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { runAlgorithm } from '../../trace/index.ts'
import {
  type BpeModel,
  bpeModel,
  bpeTokenize,
  bpeTokenizeAlgorithm,
  bpeTokens,
  toByteLevel,
  trainBpe,
} from './index.ts'

const PINS: Record<string, string> = {
  plain: 'bb353f258705829f',
  prefix: '6c3374d8530b4042',
  suffix: 'b92c881ae44610ce',
  both: 'ff5cc0949e03f608',
  'no-unknown': 'b7ad5f678a2743c7',
  big: '388e76f59cc0a7f3',
  'byte-level': '04243d52f42f9bda',
  fuse: '95b1ffc0744f5ed6',
  'byte-fallback': 'a8c828c5fba57065',
  'ignore-merges': '856b8917bc24ca19',
  'dropout-0.3': '8b660e0dfe161979',
  'dropout-0.9': '9819320caa8d342a',
  'dropout-zero': 'bb353f258705829f',
  'dropout-model': '7e0f6d9f78e70d2f',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

const LETTERS = 'abcdefghij'

/** A word of `length` letters drawn from the first `alphabet` letters. */
function word(seed: number, length: number, alphabet = 6): string {
  const u = toFlat(uniform(key(seed), [length]))
  return Array.from(u, (v) => LETTERS[Math.floor(v * alphabet)] as string).join('')
}

const COUNTS = new Map<string, number>()
for (let i = 0; i < 80; i++) COUNTS.set(word(100 + i, 2 + (i % 9)), 1 + (i % 7))

const WORDS: string[] = [
  '',
  'a',
  'ab',
  'zzz',
  'abzab',
  'ab\u{1F600}ab',
  'x',
  'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  'ab'.repeat(60),
  'abc'.repeat(40),
  ...Array.from({ length: 40 }, (_, i) => word(500 + i, 1 + ((i * 7) % 30))),
  word(900, 400),
  word(901, 700, 3),
  word(902, 300, 10),
]

/** The tokens of every word under a model, as one hash. */
function tokensPin(
  model: BpeModel,
  words: readonly string[],
  options: { dropout?: number; key?: ReturnType<typeof key> } = {},
): string {
  return hashOf(
    words
      .map((w) => {
        try {
          return JSON.stringify(bpeTokenize(model, w, options))
        } catch (error) {
          return `throws ${(error as Error).message}`
        }
      })
      .join('\n'),
  )
}

const PLAIN = trainBpe(COUNTS, { vocabSize: 70, unkToken: '[UNK]', specialTokens: ['[UNK]'] })
const PREFIX = trainBpe(COUNTS, {
  vocabSize: 70,
  unkToken: '[UNK]',
  specialTokens: ['[UNK]'],
  continuingSubwordPrefix: '##',
})
const SUFFIX = trainBpe(COUNTS, { vocabSize: 70, unkToken: '[UNK]', specialTokens: ['[UNK]'], endOfWordSuffix: '</w>' })
const BOTH = trainBpe(COUNTS, {
  vocabSize: 70,
  unkToken: '[UNK]',
  specialTokens: ['[UNK]'],
  continuingSubwordPrefix: '##',
  endOfWordSuffix: '</w>',
})
const NO_UNKNOWN = trainBpe(COUNTS, { vocabSize: 70 })

describe('bpeTokenize, bit for bit', () => {
  it('a plain model, with prefix, with suffix, with both, and with no unknown token (a refusal on the unknown words)', () => {
    pin('plain', tokensPin(PLAIN, WORDS))
    pin('prefix', tokensPin(PREFIX, WORDS))
    pin('suffix', tokensPin(SUFFIX, WORDS))
    pin('both', tokensPin(BOTH, WORDS))
    pin('no-unknown', tokensPin(NO_UNKNOWN, WORDS))
  })

  it('a bigger vocabulary, a byte-level model, fused unknown tokens, byte fallback and ignoreMerges', () => {
    const big = trainBpe(COUNTS, { vocabSize: 400, unkToken: '[UNK]', specialTokens: ['[UNK]'] })
    pin('big', tokensPin(big, WORDS))
    const bytes = trainBpe(new Map([...COUNTS].map(([w, c]) => [toByteLevel(w), c])), {
      vocabSize: 330,
      byteLevel: true,
    })
    pin(
      'byte-level',
      tokensPin(
        bytes,
        WORDS.map((w) => toByteLevel(w)),
      ),
    )
    pin('fuse', tokensPin(bpeModel(PLAIN.vocab, PLAIN.merges, { unkToken: '[UNK]', fuseUnk: true }), WORDS))
    const fallbackVocab = new Map(PLAIN.vocab)
    for (let b = 0; b < 256; b++) fallbackVocab.set(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`, 1000 + b)
    pin(
      'byte-fallback',
      tokensPin(bpeModel(fallbackVocab, PLAIN.merges, { unkToken: '[UNK]', byteFallback: true }), WORDS),
    )
    const whole = new Map(PLAIN.vocab)
    whole.set(WORDS[10] as string, 5000)
    pin('ignore-merges', tokensPin(bpeModel(whole, PLAIN.merges, { unkToken: '[UNK]', ignoreMerges: true }), WORDS))
  })

  it('dropout, with a key, and the refusal without one', () => {
    pin('dropout-0.3', tokensPin(PLAIN, WORDS, { dropout: 0.3, key: key(3) }))
    pin('dropout-0.9', tokensPin(BOTH, WORDS, { dropout: 0.9, key: key(4) }))
    pin('dropout-zero', tokensPin(PLAIN, WORDS, { dropout: 0, key: key(5) }))
    pin(
      'dropout-model',
      tokensPin(bpeModel(PLAIN.vocab, PLAIN.merges, { unkToken: '[UNK]', dropout: 0.2 }), WORDS.slice(0, 20), {
        key: key(6),
      }),
    )
    expect(() => bpeTokenize(PLAIN, 'abab', { dropout: 0.5 })).toThrow(/key/)
  })

  it('is what the stepped algorithm run to the end gives', () => {
    for (const model of [PLAIN, PREFIX, SUFFIX, BOTH]) {
      for (const w of WORDS.slice(0, 40)) {
        const run = runAlgorithm(bpeTokenizeAlgorithm(model, w), { maxSteps: Number.MAX_SAFE_INTEGER })
        expect(bpeTokenize(model, w), w).toEqual(bpeTokens(model, run.state))
      }
    }
  })
})
