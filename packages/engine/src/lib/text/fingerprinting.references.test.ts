// SimHash and the string hashes against independent definitions: MurmurHash3 (x86, 32 bit) and FNV-1a written with BigInt arithmetic over the
// UTF-8 bytes (no Math.imul, no scratch buffer), and SimHash as the sign of the weighted bit sums of two such lanes, bit by bit. The strings
// are ASCII words, ones longer than the scratch buffer, accents, CJK, emoji, lone surrogates and the empty string, under several seeds.
// Published test vectors of the two hashes pin the definitions themselves; the golden tests hold them to scikit-learn.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { fnv1a, hammingDistance64, murmurhash3, simhash } from './index.ts'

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

const M = 0xffffffffn
const rotl = (x: bigint, r: bigint): bigint => ((x << r) | (x >> (32n - r))) & M

/** MurmurHash3 x86_32 of the UTF-8 bytes, as the unsigned number, by the published steps over BigInts. */
function murmurRef(input: string, seed: number): number {
  const bytes = new TextEncoder().encode(input)
  const c1 = 0xcc9e2d51n
  const c2 = 0x1b873593n
  let h = BigInt(seed >>> 0)
  const blocks = Math.floor(bytes.length / 4)
  for (let i = 0; i < blocks; i++) {
    let k =
      BigInt(bytes[4 * i] as number) |
      (BigInt(bytes[4 * i + 1] as number) << 8n) |
      (BigInt(bytes[4 * i + 2] as number) << 16n) |
      (BigInt(bytes[4 * i + 3] as number) << 24n)
    k = (k * c1) & M
    k = rotl(k, 15n)
    k = (k * c2) & M
    h ^= k
    h = rotl(h, 13n)
    h = (h * 5n + 0xe6546b64n) & M
  }
  let k = 0n
  const rest = bytes.length & 3
  for (let i = rest - 1; i >= 0; i--) k = (k << 8n) | BigInt(bytes[4 * blocks + i] as number)
  if (rest > 0) {
    k = (k * c1) & M
    k = rotl(k, 15n)
    k = (k * c2) & M
    h ^= k
  }
  h ^= BigInt(bytes.length)
  h ^= h >> 16n
  h = (h * 0x85ebca6bn) & M
  h ^= h >> 13n
  h = (h * 0xc2b2ae35n) & M
  h ^= h >> 16n
  return Number(h)
}

/** FNV-1a 32 bit of the UTF-8 bytes, optionally with each byte sign-extended first (fastText's variant). */
function fnvRef(input: string, signedBytes: boolean): number {
  let h = 0x811c9dc5n
  for (const b of new TextEncoder().encode(input)) {
    const v = signedBytes && b > 127 ? BigInt(b - 256) : BigInt(b)
    h = ((h ^ (v & M)) * 0x01000193n) & M
  }
  return Number(h)
}

/** SimHash by definition: bit b of the signature is 1 when the sum over features of (+w if bit b of its hash is 1, else -w) is positive. */
function simhashRef(features: ReadonlyMap<string, number> | readonly string[]): bigint {
  const weights = new Map<string, number>()
  if (features instanceof Map) for (const [f, w] of features) weights.set(f, w)
  else for (const f of features as readonly string[]) weights.set(f, (weights.get(f) ?? 0) + 1)
  let signature = 0n
  for (let bit = 0; bit < 64; bit++) {
    let total = 0
    for (const [f, w] of weights) {
      const h = bit < 32 ? murmurRef(f, 0) : murmurRef(f, 0x9747b28c)
      total += (h >>> (bit % 32)) & 1 ? w : -w
    }
    if (total > 0) signature |= 1n << BigInt(bit)
  }
  return signature
}

describe('MurmurHash3 and FNV-1a are their published definitions', () => {
  it.each([
    ['', 0, 0x0],
    ['', 1, 0x514e28b7],
    ['', 0xffffffff, 0x81f16f39],
    ['test', 0, 0xba6bd213],
    ['abc', 0, 0xb3dd93fa],
    ['aaaa', 0x9747b28c, 0x5a97808a],
    ['Hello, world!', 0x9747b28c, 0x24884cba],
    ['The quick brown fox jumps over the lazy dog', 0x9747b28c, 0x2fa826cd],
  ] as const)('MurmurHash3 of %j with seed %i is the published %i', (word, seed, want) => {
    expect(murmurhash3(word, seed, true)).toBe(want)
    expect(murmurRef(word, seed)).toBe(want)
  })

  it.each([
    ['', 0x811c9dc5],
    ['a', 0xe40c292c],
    ['foobar', 0xbf9cf968],
  ] as const)('FNV-1a of %j is the published %i', (word, want) => {
    expect(fnv1a(word)).toBe(want)
    expect(fnvRef(word, false)).toBe(want)
  })

  it('hash ASCII, long, wide and special strings as the BigInt definitions do, under several seeds', () => {
    for (const words of [ASCII, LONG, WIDE, SPECIAL])
      for (const w of words) {
        for (const seed of [0, 1, 0x9747b28c, 0xffffffff, -1]) {
          const want = murmurRef(w, seed)
          expect(murmurhash3(w, seed, true), `${w.slice(0, 12)} seed ${seed}`).toBe(want)
          expect(murmurhash3(w, seed), `${w.slice(0, 12)} seed ${seed}`).toBe(want | 0)
        }
        expect(fnv1a(w), w.slice(0, 12)).toBe(fnvRef(w, false))
        expect(fnv1a(w, { signedBytes: true }), w.slice(0, 12)).toBe(fnvRef(w, true))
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

describe('simhash is the sign of the weighted bit sums', () => {
  it('lists with repeats and maps with weights (zero, negative, fractional), empty and large', () => {
    const lists: string[][] = [[], ['a'], ['a', 'a', 'b'], ASCII, WIDE, SPECIAL, [...ASCII, ...ASCII], LONG]
    for (const l of lists) expect(simhash(l), `${l.length} features`).toBe(simhashRef(l))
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
    for (const m of weighted) expect(simhash(m), `${m.size} features`).toBe(simhashRef(m))
  })

  it('a feature alone is its own two hashes, and a repeated feature weighs as much as its count', () => {
    for (const f of ['cat', ACCENT, EMOJI]) {
      const want = (BigInt(murmurhash3(f, 0x9747b28c, true)) << 32n) | BigInt(murmurhash3(f, 0, true))
      expect(simhash([f])).toBe(want)
      expect(simhash(new Map([[f, 5]]))).toBe(want)
    }
    expect(simhash(['a', 'a', 'a', 'b'])).toBe(
      simhash(
        new Map([
          ['a', 3],
          ['b', 1],
        ]),
      ),
    )
  })

  it('keeps similar documents close and unrelated ones far, and is the Hamming distance of its signatures', () => {
    const a = simhash(['the', 'quick', 'brown', 'fox', 'jumps'])
    const b = simhash(['the', 'quick', 'brown', 'fox', 'leaps'])
    const c = simhash(['lorem', 'ipsum', 'dolor', 'sit', 'amet'])
    expect(hammingDistance64(a, b)).toBeLessThan(hammingDistance64(a, c))
    expect(hammingDistance64(a, a)).toBe(0)
    expect(hammingDistance64(0b1011n, 0b0001n)).toBe(2)
    expect(simhash([])).toBe(0n)
    expect(simhash(['x'])).toBeLessThan(2n ** 64n)
  })
})
