// Bit-for-bit pins of the sample streams, recorded from the code before `uniformStream` computed its Philox blocks
// lazily: for a given key the draws must never change. Each row is a checksum of the whole array (see `checksum`) and its first value.
import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import {
  beta,
  binomial,
  dirichlet,
  foldIn,
  gamma,
  gammaVariates,
  type Key,
  key,
  keyFromPath,
  philox4x32,
  poisson,
  randomBits,
  split,
  studentT,
  uniformStream,
} from './index.ts'

/**
 * The checksum of a sample: FNV-1a over the 32-bit words of its float64 values. The raw stream and integer-valued draws
 * are hashed bit for bit. The others are built from `log`, `pow` and `sqrt`, whose last digit differs between platforms
 * (macOS against the Linux runner), so their values are rounded to 9 significant digits first: a change of the stream
 * changes them at the first digit, a platform's rounding at the sixteenth.
 */
function checksum(values: ArrayLike<number>, rounded: boolean): string {
  const source = rounded ? Array.from(values, (v) => Number(v.toPrecision(9))) : Array.from(values)
  const words = new Uint32Array(Float64Array.from(source).buffer)
  let h = 0x811c9dc5
  for (const w of words) h = Math.imul(h ^ w, 0x01000193) >>> 0
  return h.toString(16).padStart(8, '0')
}

/** Whether a pinned sample comes through libm (so it is compared to a tolerance): not a raw stream, not integer-valued. */
const roundedPin = (name: string, values: ArrayLike<number>): boolean =>
  !name.startsWith('stream') && !Array.from(values).every((v) => Number.isInteger(v))

const ALPHAS = Float64Array.from({ length: 64 }, (_, i) => [0.3, 1, 2.5, 30, 0.9, 7][i % 6] ?? 1)

/** The sample behind a pin: `name(seed)` or, for streams, `stream(seed,block,from)`. */
function sampleOf(name: string): ArrayLike<number> {
  const [fn = '', args = ''] = name.slice(0, -1).split('(')
  const [seed = 0, block = 256, from = 0] = args.split(',').map(Number)
  const k = key(seed)
  switch (fn) {
    case 'stream': {
      const next = uniformStream(k, block, from)
      return Float64Array.from({ length: 600 }, () => next())
    }
    case 'gammaVariates':
      return gammaVariates(k, ALPHAS)
    case 'gamma':
      return toFlat(gamma(k, [200], 0.7))
    case 'beta':
      return toFlat(beta(k, [100], 0.5, 2))
    case 'studentT':
      return toFlat(studentT(k, [100], 3))
    case 'dirichlet':
      return toFlat(dirichlet(k, [0.5, 1, 3], 40))
    case 'poisson':
      return toFlat(poisson(k, 4, [200]))
    case 'poissonBig':
      return toFlat(poisson(k, 80, [100]))
    case 'binomial':
      return toFlat(binomial(k, 20, 0.3, [200]))
    case 'binomialBig':
      return toFlat(binomial(k, 1000, 0.4, [100]))
    default:
      throw new Error(`no sample named ${name}`)
  }
}

const PINS: readonly (readonly [string, string, number, number])[] = [
  ['stream(0,1,0)', '8ca4830b', 600, 0.5822938693969723],
  ['stream(0,1,1)', '11a08400', 600, 0.3337522556155773],
  ['stream(0,1,7)', 'bf9c1f5d', 600, 0.05518742098457485],
  ['stream(0,1,300)', 'f6af76c6', 600, 0.5745371449427865],
  ['stream(0,2,0)', '0aa86467', 600, 0.5822938693969723],
  ['stream(0,2,1)', '8d09fa61', 600, 0.975544165934352],
  ['stream(0,2,7)', '40b9413e', 600, 0.6436920867150572],
  ['stream(0,2,300)', 'b4c39545', 600, 0.8114111238349467],
  ['stream(0,3,0)', 'd4d71b94', 600, 0.5822938693969723],
  ['stream(0,3,1)', 'b8a12807', 600, 0.975544165934352],
  ['stream(0,3,7)', '078460e7', 600, 0.9213643863556612],
  ['stream(0,3,300)', 'df856d40', 600, 0.279836505876624],
  ['stream(0,5,0)', '44c17e87', 600, 0.5822938693969723],
  ['stream(0,5,1)', '633320fb', 600, 0.975544165934352],
  ['stream(0,5,7)', '541b6d5d', 600, 0.4752600970367403],
  ['stream(0,5,300)', 'f2220e8b', 600, 0.80443610685021],
  ['stream(0,256,0)', '13c83c94', 600, 0.5822938693969723],
  ['stream(0,256,1)', '20fdf37b', 600, 0.975544165934352],
  ['stream(0,256,7)', '8c315466', 600, 0.045937981311307],
  ['stream(0,256,300)', 'ebe0e6b2', 600, 0.12518681498543405],
  ['gammaVariates(0)', '909d3b30', 64, 1.388650128619132],
  ['gamma(0)', '112b6e4c', 200, 1.3118007753706977],
  ['beta(0)', 'e691720d', 100, 0.3817010240152741],
  ['studentT(0)', '612be4af', 100, -0.061217365510408385],
  ['dirichlet(0)', '7fab8940', 120, 0.16948009873221231],
  ['poisson(0)', 'b71a6705', 200, 3],
  ['poissonBig(0)', 'febff865', 100, 67],
  ['binomial(0)', 'ab486705', 200, 4],
  ['binomialBig(0)', 'cf0ed865', 100, 396],
  ['stream(7,1,0)', '9336570c', 600, 0.7238820552710848],
  ['stream(7,1,1)', '7bb4e6db', 600, 0.6805837724811784],
  ['stream(7,1,7)', '94a1861f', 600, 0.06369988874719978],
  ['stream(7,1,300)', 'aedb7fd8', 600, 0.40467441080314015],
  ['stream(7,2,0)', 'e0b0fb72', 600, 0.7238820552710848],
  ['stream(7,2,1)', '7673c9dc', 600, 0.5937725828809671],
  ['stream(7,2,7)', '0a5df2f2', 600, 0.7769041544930443],
  ['stream(7,2,300)', 'dc907a8a', 600, 0.9778850222926357],
  ['stream(7,3,0)', '31ff26ce', 600, 0.7238820552710848],
  ['stream(7,3,1)', 'd493694a', 600, 0.5937725828809671],
  ['stream(7,3,7)', '726865d4', 600, 0.08004732994281338],
  ['stream(7,3,300)', 'adf60d48', 600, 0.14251664675811748],
  ['stream(7,5,0)', '58aad6df', 600, 0.7238820552710848],
  ['stream(7,5,1)', '7e31a85a', 600, 0.5937725828809671],
  ['stream(7,5,7)', '777e4173', 600, 0.8518712905955664],
  ['stream(7,5,300)', '07b608a9', 600, 0.40822612679323245],
  ['stream(7,256,0)', '91d52ab3', 600, 0.7238820552710848],
  ['stream(7,256,1)', '169dfd69', 600, 0.5937725828809671],
  ['stream(7,256,7)', '20737962', 600, 0.1599261954235185],
  ['stream(7,256,300)', 'ab9309cd', 600, 0.38466819926017803],
  ['gammaVariates(7)', 'fdfbeb3f', 64, 0.015861896680236184],
  ['gamma(7)', 'c2f37077', 200, 0.5413184470718303],
  ['beta(7)', 'e2d51541', 100, 0.03831418951080337],
  ['studentT(7)', '0e13c806', 100, -0.5786506916643104],
  ['dirichlet(7)', '2e1184d1', 120, 0.02439513536755501],
  ['poisson(7)', 'd5766705', 200, 7],
  ['poissonBig(7)', 'ac13f865', 100, 86],
  ['binomial(7)', '2a5e6705', 200, 4],
  ['binomialBig(7)', 'f6553865', 100, 421],
  ['stream(12345,1,0)', '0fa65189', 600, 0.7580371219075386],
  ['stream(12345,1,1)', 'fb9834c7', 600, 0.6387318957347078],
  ['stream(12345,1,7)', 'a408a7f9', 600, 0.05241042025425702],
  ['stream(12345,1,300)', '994681ae', 600, 0.6070462786477624],
  ['stream(12345,2,0)', '64e5b15b', 600, 0.7580371219075386],
  ['stream(12345,2,1)', '470455ac', 600, 0.2406184054983228],
  ['stream(12345,2,7)', '3b75d0e9', 600, 0.09276549665478595],
  ['stream(12345,2,300)', '86f3f6ca', 600, 0.8498821271394302],
  ['stream(12345,3,0)', '550d4058', 600, 0.7580371219075386],
  ['stream(12345,3,1)', 'dfbba511', 600, 0.2406184054983228],
  ['stream(12345,3,7)', '641f0931', 600, 0.9835732549678612],
  ['stream(12345,3,300)', 'e79d88cb', 600, 0.07247624756642634],
  ['stream(12345,5,0)', '68c8c74e', 600, 0.7580371219075386],
  ['stream(12345,5,1)', '852c0890', 600, 0.2406184054983228],
  ['stream(12345,5,7)', '257bae1c', 600, 0.8904323934091785],
  ['stream(12345,5,300)', '67d1629f', 600, 0.3389899170809202],
  ['stream(12345,256,0)', '68d307c2', 600, 0.7580371219075386],
  ['stream(12345,256,1)', 'e35f9466', 600, 0.2406184054983228],
  ['stream(12345,256,7)', '96dc8087', 600, 0.9697618977991801],
  ['stream(12345,256,300)', 'f26dd6d7', 600, 0.46338150483771756],
  ['gammaVariates(12345)', '58732008', 64, 0.6131013551820811],
  ['gamma(12345)', 'e883c31f', 200, 0.945287147253217],
  ['beta(12345)', '01ec497b', 100, 0.5225716409470544],
  ['studentT(12345)', '08634dc2', 100, 4.110508244416309],
  ['dirichlet(12345)', 'c3ff6663', 120, 0.2174947839092428],
  ['poisson(12345)', 'c8506705', 200, 4],
  ['poissonBig(12345)', '70513865', 100, 87],
  ['binomial(12345)', 'd2a06705', 200, 7],
  ['binomialBig(12345)', '84651865', 100, 386],
]

describe('sample streams are bit-for-bit stable', () => {
  it.each(PINS)('%s', (name, hash, length, first) => {
    const values = sampleOf(name)
    expect(values.length).toBe(length)
    const rounded = roundedPin(name, values)
    if (rounded) expect(values[0]).toBeCloseTo(first, 10)
    else expect(values[0]).toBe(first)
    expect(checksum(values, rounded)).toBe(hash)
  })
})

// Pins of the raw words, recorded from the code before `randomBits` wrote its Philox blocks in place and `mulhi` took two
// multiplications: the stream of every key, the derived keys and the block function itself must never change.
describe('the raw bit stream, key derivation and the block function are pinned', () => {
  const wordsChecksum = (words: ArrayLike<number>): string => {
    let h = 0x811c9dc5
    for (let i = 0; i < words.length; i++) h = Math.imul(h ^ (words[i] as number), 0x01000193) >>> 0
    return h.toString(16).padStart(8, '0')
  }
  const keys: Readonly<Record<string, Key>> = {
    'key(0)': key(0),
    'key(1)': key(1),
    'key(42)': key(42),
    'key(2^40 + 3)': key(2 ** 40 + 3),
    'key(2^53 - 1)': key(2 ** 53 - 1),
    'foldIn(key(0), 7)': foldIn(key(0), 7),
    'split(key(5), 3)[2]': split(key(5), 3)[2] as Key,
    "keyFromPath(0, 'init')": keyFromPath(0, 'init'),
  }
  // [key, words, checksum, first word, last word]; 4099 words end in a part of a block.
  const BITS: readonly (readonly [string, number, string, number, number])[] = [
    ['key(0)', 3, '8645a391', 1713891541, 3159862348],
    ['key(0)', 4096, '2efc8d28', 1713891541, 1767101464],
    ['key(0)', 4099, 'e0f01629', 1713891541, 160906722],
    ['key(1)', 4099, '477745d7', 3823634032, 2308596036],
    ['key(42)', 4099, '55e2c1bb', 2632642643, 3643490473],
    ['key(2^40 + 3)', 4099, '6e9f1930', 1440152241, 3638205555],
    ['key(2^53 - 1)', 4096, '7fe21062', 1386848353, 2917644291],
    ['foldIn(key(0), 7)', 4099, '14b0024e', 237028162, 426854985],
    ['split(key(5), 3)[2]', 4099, '5a0cd3a1', 1205823592, 3421463647],
    ["keyFromPath(0, 'init')", 1, 'c8a7d47b', 2233388988, 2233388988],
    ["keyFromPath(0, 'init')", 4099, '621edd65', 2233388988, 393516698],
  ]

  it.each(BITS)('randomBits(%s, %i)', (name, n, sum, first, lastWord) => {
    const words = randomBits(keys[name] as Key, n)
    expect([wordsChecksum(words), words[0], words[n - 1]]).toEqual([sum, first, lastWord])
  })

  it('derives the same keys by foldIn and split', () => {
    let k = key(3)
    const folded: number[] = []
    for (let i = 0; i < 500; i++) {
      k = foldIn(k, i * 7919)
      folded.push(...k.words)
    }
    expect(wordsChecksum(folded)).toBe('41f01110')
    let s = key(11)
    const parts: number[] = []
    for (let i = 0; i < 200; i++) {
      const children = split(s, 3)
      s = children[1] as Key
      for (const c of children) parts.push(...c.words)
    }
    expect(wordsChecksum(parts)).toBe('3e4056fc')
  })

  it('agrees with an exact BigInt Philox4x32-10 at the edges of the counter and the key', () => {
    // The block function written with exact 64-bit products (Salmon et al. 2011), the reference for the float64 one.
    const reference = (counter: readonly number[], k: readonly number[]): number[] => {
      let [c0, c1, c2, c3] = counter.map(BigInt) as [bigint, bigint, bigint, bigint]
      let [k0, k1] = k.map(BigInt) as [bigint, bigint]
      const mask = 0xffffffffn
      for (let round = 0; round < 10; round++) {
        const p0 = 0xd2511f53n * c0
        const p1 = 0xcd9e8d57n * c2
        ;[c0, c1, c2, c3] = [((p1 >> 32n) ^ c1 ^ k0) & mask, p1 & mask, ((p0 >> 32n) ^ c3 ^ k1) & mask, p0 & mask]
        k0 = (k0 + 0x9e3779b9n) & mask
        k1 = (k1 + 0xbb67ae85n) & mask
      }
      return [c0, c1, c2, c3].map(Number)
    }
    const edge: number[] = []
    for (const c of [0, 1, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff, 0x12345678, 0xdeadbeef]) {
      for (const kk of [0, 0xffffffff, 0x9e3779b9]) {
        const counter = [c, c ^ 0x5555, ~c >>> 0, c] as const
        const k = [kk, ~kk >>> 0] as const
        const got = philox4x32(counter, k)
        expect(got).toEqual(reference(counter, k))
        edge.push(...got)
      }
    }
    expect(wordsChecksum(edge)).toBe('7b3fea38')
  })
})
