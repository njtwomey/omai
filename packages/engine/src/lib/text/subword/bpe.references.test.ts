// Byte-pair encoding of a word against the definition, written out as plain string work: the word is split into characters (a continuing prefix
// inside, an end-of-word suffix on the last, unknown characters as the unknown token, fused or as bytes), and then the adjacent pair of
// lowest merge rank, leftmost on a tie, is merged until none is in the merge list. bpeTokenize merges over a linked list with a heap
// of candidate pairs; it must give the tokens, ids and spans of that loop for every model option, and what the stepped algorithm gives.
// With dropout the merges skipped are a random stream, so what is checked is what any run must keep: the tokens tile the word.
import { describe, expect, it } from 'vitest'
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

interface Piece {
  token: string
  start: number
  end: number
}

/** BPE by the definition, on strings: characters, then the lowest-ranked adjacent pair (leftmost on a tie) merged until none ranks. */
function reference(model: BpeModel, input: string): Piece[] {
  const { vocab, merges, continuingSubwordPrefix: prefix, endOfWordSuffix: suffix, unkToken } = model
  if (input.length === 0) return []
  if (model.ignoreMerges === true && vocab.has(input)) return [{ token: input, start: 0, end: input.length }]
  const pieces: Piece[] = []
  const chars = Array.from(input)
  let at = 0
  for (const [k, ch] of chars.entries()) {
    let symbol = ch
    if (k > 0 && prefix !== undefined) symbol = prefix + symbol
    if (k === chars.length - 1 && suffix !== undefined) symbol += suffix
    const start = at
    at += ch.length
    if (vocab.has(symbol)) {
      pieces.push({ token: symbol, start, end: at })
      continue
    }
    if (model.byteFallback === true) {
      const names = Array.from(
        new TextEncoder().encode(ch),
        (b) => `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`,
      )
      if (names.every((n) => vocab.has(n))) {
        for (const n of names) pieces.push({ token: n, start, end: at })
        continue
      }
    }
    if (unkToken === undefined || !vocab.has(unkToken))
      throw new Error(`${ch} is not in the vocabulary and there is no unknown token`)
    const last = pieces[pieces.length - 1]
    if (model.fuseUnk === true && last !== undefined && last.token === unkToken) last.end = at
    else pieces.push({ token: unkToken, start, end: at })
  }
  const rank = new Map<string, number>()
  for (const [r, [x, y]] of merges.entries()) if (!rank.has(`${x}\x00${y}`)) rank.set(`${x}\x00${y}`, r)
  for (;;) {
    let best = -1
    let bestRank = Number.POSITIVE_INFINITY
    for (let i = 0; i + 1 < pieces.length; i++) {
      const r = rank.get(`${pieces[i]?.token}\x00${pieces[i + 1]?.token}`)
      if (r !== undefined && r < bestRank) {
        best = i
        bestRank = r
      }
    }
    if (best < 0) return pieces
    const left = pieces[best] as Piece
    const right = pieces[best + 1] as Piece
    const tail = prefix !== undefined && right.token.startsWith(prefix) ? right.token.slice(prefix.length) : right.token
    pieces.splice(best, 2, { token: left.token + tail, start: left.start, end: right.end })
  }
}

/** Every word under a model: the tokens, ids and spans of the definition, or a refusal where the definition refuses. */
function expectSame(model: BpeModel, words: readonly string[], label: string): void {
  for (const w of words) {
    let want: Piece[] | undefined
    try {
      want = reference(model, w)
    } catch {
      want = undefined
    }
    if (want === undefined) expect(() => bpeTokenize(model, w), `${label} ${w.slice(0, 20)}`).toThrow()
    else
      expect(bpeTokenize(model, w), `${label} ${w.slice(0, 20)}`).toEqual(
        want.map((p) => ({ ...p, id: model.vocab.get(p.token) })),
      )
  }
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

describe('bpeTokenize is the loop of lowest-ranked merges', () => {
  it('a plain model, with prefix, with suffix, with both, and with no unknown token (a refusal on the unknown words)', () => {
    expectSame(PLAIN, WORDS, 'plain')
    expectSame(PREFIX, WORDS, 'prefix')
    expectSame(SUFFIX, WORDS, 'suffix')
    expectSame(BOTH, WORDS, 'both')
    expectSame(NO_UNKNOWN, WORDS, 'no-unknown')
    expect(() => bpeTokenize(NO_UNKNOWN, 'zzz')).toThrow()
  })

  it('a bigger vocabulary, a byte-level model, fused unknown tokens, byte fallback and ignoreMerges', () => {
    expectSame(trainBpe(COUNTS, { vocabSize: 400, unkToken: '[UNK]', specialTokens: ['[UNK]'] }), WORDS, 'big')
    const bytes = trainBpe(new Map([...COUNTS].map(([w, c]) => [toByteLevel(w), c])), {
      vocabSize: 330,
      byteLevel: true,
    })
    expectSame(
      bytes,
      WORDS.map((w) => toByteLevel(w)),
      'byte-level',
    )
    expectSame(bpeModel(PLAIN.vocab, PLAIN.merges, { unkToken: '[UNK]', fuseUnk: true }), WORDS, 'fuse')
    const fallbackVocab = new Map(PLAIN.vocab)
    for (let b = 0; b < 256; b++) fallbackVocab.set(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`, 1000 + b)
    expectSame(bpeModel(fallbackVocab, PLAIN.merges, { unkToken: '[UNK]', byteFallback: true }), WORDS, 'byte-fallback')
    const whole = new Map(PLAIN.vocab)
    whole.set(WORDS[10] as string, 5000)
    expectSame(bpeModel(whole, PLAIN.merges, { unkToken: '[UNK]', ignoreMerges: true }), WORDS, 'ignore-merges')
  })

  it('the tokens tile the word and are in the vocabulary, with the prefix and suffix taken out they spell it', () => {
    for (const model of [PLAIN, PREFIX, SUFFIX, BOTH])
      for (const w of WORDS) {
        const tokens = bpeTokenize(model, w)
        let at = 0
        for (const t of tokens) {
          expect(t.start).toBe(at)
          expect(t.end).toBeGreaterThan(t.start)
          expect(model.vocab.get(t.token)).toBe(t.id)
          at = t.end
        }
        expect(at).toBe(w.length)
      }
    const spelled = bpeTokenize(BOTH, 'abcabc').map((t) => t.token.replace(/^##/, '').replace(/<\/w>$/, ''))
    expect(spelled.join('')).toBe('abcabc')
  })

  it('the documented examples', () => {
    const m = bpeModel(
      new Map([
        ['[UNK]', 0],
        ['a', 1],
        ['b', 2],
        ['ab', 3],
      ]),
      [['a', 'b']],
      { unkToken: '[UNK]' },
    )
    expect(bpeTokenize(m, 'abz').map((t) => [t.token, t.start, t.end])).toEqual([
      ['ab', 0, 2],
      ['[UNK]', 2, 3],
    ])
    const small = bpeModel(
      new Map([
        ['a', 0],
        ['b', 1],
        ['ab', 2],
      ]),
      [['a', 'b']],
    )
    expect(bpeTokenize(small, 'abab').map((t) => t.id)).toEqual([2, 2])
    const chain = bpeModel(
      new Map([
        ['a', 0],
        ['b', 1],
        ['c', 2],
        ['ab', 3],
        ['abc', 4],
      ]),
      [
        ['a', 'b'],
        ['ab', 'c'],
      ],
    )
    expect(bpeTokenize(chain, 'abc').map((t) => t.token)).toEqual(['abc'])
  })
})

describe('dropout', () => {
  it('a dropout of zero is no dropout, the same key gives the same tokens, and the tokens still tile the word', () => {
    for (const w of WORDS.slice(0, 30))
      expect(bpeTokenize(PLAIN, w, { dropout: 0, key: key(5) })).toEqual(bpeTokenize(PLAIN, w))
    for (const w of WORDS.slice(0, 30))
      expect(bpeTokenize(PLAIN, w, { dropout: 0.3, key: key(3) })).toEqual(
        bpeTokenize(PLAIN, w, { dropout: 0.3, key: key(3) }),
      )
    for (const [model, p, seed] of [
      [PLAIN, 0.3, 3],
      [BOTH, 0.9, 4],
    ] as const)
      for (const w of WORDS) {
        let at = 0
        for (const t of bpeTokenize(model, w, { dropout: p, key: key(seed) })) {
          expect(t.start).toBe(at)
          at = t.end
        }
        expect(at).toBe(w.length)
      }
  })

  it('a heavy dropout leaves more, shorter tokens than none, and a model with a dropout of its own uses it', () => {
    const count = (p: number): number =>
      WORDS.reduce((a, w) => a + bpeTokenize(PLAIN, w, { dropout: p, key: key(7) }).length, 0)
    expect(count(0.9)).toBeGreaterThan(count(0))
    const own = bpeModel(PLAIN.vocab, PLAIN.merges, { unkToken: '[UNK]', dropout: 0.2 })
    for (const w of WORDS.slice(0, 20))
      expect(bpeTokenize(own, w, { key: key(6) })).toEqual(bpeTokenize(PLAIN, w, { dropout: 0.2, key: key(6) }))
    expect(() => bpeTokenize(PLAIN, 'abab', { dropout: 0.5 })).toThrow(/key/)
  })
})

describe('the stepped algorithm', () => {
  it('is what bpeTokenize gives when run to the end', () => {
    for (const model of [PLAIN, PREFIX, SUFFIX, BOTH]) {
      for (const w of WORDS.slice(0, 40)) {
        const run = runAlgorithm(bpeTokenizeAlgorithm(model, w), { maxSteps: Number.MAX_SAFE_INTEGER })
        expect(bpeTokenize(model, w), w).toEqual(bpeTokens(model, run.state))
      }
    }
  })
})
