// SimHash and the string hashes pinned bit for bit: simhash encoded each feature to UTF-8 twice (one hash per lane), built its signature
// from sixty-four BigInt shifts, and MurmurHash3 allocated an encoding for every string; an ASCII string is now hashed from a scratch
// buffer, a feature is encoded once and the signature is joined from two 32-bit halves. Each pin is a hash of the values over many
// strings (ASCII words, longer than the scratch buffer, accents, CJK, emoji, lone surrogates, the empty string), seeds and weights.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { fnv1a, hammingDistance64, murmurhash3, simhash } from './index.ts'

const PINS: Record<string, string> = {
  'ascii': '74902e0b937700c3',
  'long': 'ce16d5105209af6e',
  'wide': '22b64ecf967ce61d',
  'special': '72be8c043c1fac54',
  'lists': 'c8fe29822e479442',
  'maps': 'c1476541d67c0647',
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

const LONE = String.fromCharCode(0xd800)
const ACCENT = String.fromCodePoint(0xe9)
const EMOJI = String.fromCodePoint(0x1f600)
const CJK = String.fromCodePoint(0x4e2d, 0x6587)

/** The characters strings are drawn from: ASCII first, then accents, CJK, an emoji and a lone surrogate. */
const CHARS = [
  ...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789 _-.,',
  ACCENT,
  String.fromCodePoint(0xfc),
  String.fromCodePoint(0xdf),
  ...CJK,
  EMOJI,
  LONE,
]

/** A string of `length` characters drawn from the first `size` of the characters. */
function text(seed: number, length: number, size: number): string {
  const u = toFlat(uniform(key(seed), [Math.max(length, 1)]))
  return Array.from(
    { length },
    (_, i) => CHARS[Math.floor((u[i] as number) * Math.min(size, CHARS.length))] as string,
  ).join('')
}

const ASCII = Array.from({ length: 60 }, (_, i) => text(10 + i, (i * 5) % 40, 50))
const LONG = [
  text(80, 255, 50),
  text(81, 256, 50),
  text(82, 257, 50),
  text(83, 300, 50),
  text(84, 1000, 50),
  text(85, 600, 60),
]
const WIDE = Array.from({ length: 60 }, (_, i) => text(100 + i, 1 + (i % 20), 100))
const SPECIAL = [
  '',
  'a',
  'ab',
  'abc',
  'abcd',
  'abcde',
  ACCENT,
  LONE,
  `x${LONE}y`,
  EMOJI,
  CJK,
  String.fromCharCode(0),
  `a${String.fromCharCode(0)}b`,
  String.fromCharCode(0x7f),
  String.fromCharCode(0x80),
]

describe('MurmurHash3 and FNV-1a, bit for bit', () => {
  it('hash the same numbers for ASCII, long, wide and special strings under several seeds', () => {
    for (const [name, words] of [
      ['ascii', ASCII],
      ['long', LONG],
      ['wide', WIDE],
      ['special', SPECIAL],
    ] as const) {
      const out: number[] = []
      for (const w of words) {
        for (const seed of [0, 1, 0x9747b28c, 0xffffffff, -1]) {
          out.push(murmurhash3(w, seed), murmurhash3(w, seed, true))
        }
        out.push(fnv1a(w), fnv1a(w, { signedBytes: true }))
      }
      pin(name, hashOf(out.join(',')))
    }
  })

  it('hash the bytes the way they hash the string, and keep a scratch buffer from leaking between calls', () => {
    const encoder = new TextEncoder()
    for (const w of [...ASCII, ...SPECIAL, ...LONG]) {
      expect(murmurhash3(w, 7), w.slice(0, 20)).toBe(murmurhash3(encoder.encode(w), 7))
    }
    // A short key after a long one reads only its own bytes.
    const long = murmurhash3('x'.repeat(200))
    expect(murmurhash3('abc')).toBe(murmurhash3(encoder.encode('abc')))
    expect(murmurhash3('x'.repeat(200))).toBe(long)
  })
})

describe('simhash, bit for bit', () => {
  it('lists with repeats and maps with weights (zero, negative, fractional), empty and large', () => {
    const lists: string[][] = [[], ['a'], ['a', 'a', 'b'], ASCII, WIDE, SPECIAL, [...ASCII, ...ASCII], LONG]
    pin('lists', hashOf(lists.map((l) => simhash(l).toString()).join(',')))
    const weighted = [
      new Map<string, number>(),
      new Map([
        ['a', 1],
        ['b', 2],
        ['c', 0.5],
      ]),
      new Map([
        ['a', 0],
        ['b', 0],
      ]),
      new Map([
        ['a', -1],
        ['b', 3],
        [ACCENT, -0.25],
      ]),
      new Map(ASCII.map((w, i) => [w, (i % 7) - 3] as const)),
      new Map(WIDE.map((w, i) => [w, 1 / (1 + i)] as const)),
    ]
    pin('maps', hashOf(weighted.map((m) => simhash(m).toString()).join(',')))
  })

  it('keeps similar documents close and unrelated ones far, and is the Hamming distance of its signatures', () => {
    const a = simhash(['the', 'quick', 'brown', 'fox', 'jumps'])
    const b = simhash(['the', 'quick', 'brown', 'fox', 'leaps'])
    const c = simhash(['lorem', 'ipsum', 'dolor', 'sit', 'amet'])
    expect(hammingDistance64(a, b)).toBeLessThan(hammingDistance64(a, c))
    expect(hammingDistance64(a, a)).toBe(0)
    expect(simhash([])).toBe(0n)
    expect(simhash(['x'])).toBeLessThan(2n ** 64n)
  })
})
