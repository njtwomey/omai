import { describe, expect, it } from 'vitest'
import { bitExact, gradientPin } from '../../../testing/pins.ts'
import { key, normal } from '../../random/index.ts'
import { exp, mul, neg, type Value } from '../../tensor/index.ts'
import { decayedLinearAttention, wkv } from './linear-recurrent.ts'
import {
  causalConvolution,
  channelCausalConvolution,
  deltaRule,
  linearRecurrence,
  lruInit,
  lruScan,
  selectiveScan,
  ssd,
  ssmRecurrence,
} from './state-space.ts'

// The scans take their time steps (and chunks) from one split of each input instead of one slice a step, and the long
// convolutions are computed without the Toeplitz tensor. Neither may move a bit: each case below is the hash of the values a
// function returns and of the gradient of a loss over them, taken from the slicing code and the Toeplitz tensor before the
// change (a -0 hashes as 0: a gradient through a split may keep a -0 that a scatter of slices turned into +0, decided 2026-11-28).

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const positive = (seed: number, shape: number[]): Value => exp(mul(n(seed, shape), 0.3))
const negative = (seed: number, shape: number[]): Value => neg(positive(seed, shape))

const EXPECTED: Record<string, unknown> = {
  ssmRecurrence: {
    diagonal: { values: 'df685548f5796128', gradient: '3b8bb88fb74da2e1' },
    dense: { values: '6137a0a48e31a0a6', gradient: '2506ea3bce033ee7' },
  },
  linearRecurrence: {
    each: { values: 'b80fa118daa29a02', gradient: 'd6c49e43a288e2c1' },
    shared: { values: '71ac7efd1654b243', gradient: 'a5a1186184f86de9' },
    bare: { values: '0ff86c5793b0282d', gradient: 'e02694f118fe2d97' },
  },
  selectiveScan: {
    // The gradient hash was retaken when silu became one fused primitive with the closed-form slope (the decided change of the last
    // bits): 22 of 345 gradient entries moved, by at most 4.4e-16 (6e-17 of the largest); the values did not move.
    full: { values: '458739b1a41723af', gradient: '9c04d033f66de0bf' },
    bare: { values: '9f223d8c1bd43e92', gradient: 'c38d0e57635708cf' },
  },
  ssd: {
    recurrent: { values: 'e0f3cc79b9d5a7ef', gradient: 'e150567964c5445f' },
    quadratic: { values: 'eecf5d1b0db5275d', gradient: '324b0ede085c6b18' },
    chunked: { values: '86fe294dec8af0bf', gradient: 'fa4ca03f67c59369' },
    chunkedOne: { values: '6bd5c50b26a71bf1', gradient: 'da260620f4197356' },
    chunkedLong: { values: 'eecf5d1b0db5275d', gradient: '324b0ede085c6b18' },
  },
  deltaRule: {
    full: { values: 'c5b27f3d556b9f45', gradient: '27be36cd0f179305' },
    bare: { values: 'c3c971041f4d29ca', gradient: '300e555256e3aa18' },
  },
  lruScan: {
    full: { values: 'e5bc5b99134b26b5', gradient: 'e6720e4f9c5754e5' },
    bare: { values: 'e222ac3c7a742132', gradient: 'cedd5a90b349e020' },
  },
  decayedLinearAttention: {
    plainRecurrent: { values: 'cbf0a107b1a61875', gradient: '6f4e64359024eaff' },
    plainChunked: { values: '1c75eb4ccd8bba72', gradient: 'bacb720a9e4ba0c0' },
    scalarRecurrent: { values: '43c94d49b1344981', gradient: '816f7fc98ef1ce57' },
    scalarChunked: { values: '062119ca3a3d6a0e', gradient: 'eaedea03511fd2e1' },
    vectorRecurrent: { values: '58cb1880573367ac', gradient: '467db8ba65e15454' },
    vectorChunked: { values: '701cb077040a80c1', gradient: 'dea276ddbf0f4907' },
  },
  wkv: { values: '5a45fed4ea6ee270', gradient: '51c4ccf3948b1bdd' },
  causalConvolution: {
    one: { values: '8ce6b4b7f210a211', gradient: 'c8f50af857787bc0' },
    rows: { values: 'da79b1090fb00835', gradient: 'c0c3e2b30cbcf43b' },
    cube: { values: '147d84b99bc5276f', gradient: '2491c8783f7ec940' },
  },
  channelCausalConvolution: {
    full: { values: '29933119dc6c2aaf', gradient: 'b682f85f41a506c7' },
    short: { values: '785d2cf3b716ad4b', gradient: '685e7d12b15e384a' },
    single: { values: '08f431da466aa2dc', gradient: '8a65aa31d060030d' },
    oneExample: { values: '3c48236e90b01888', gradient: 'ec15d0caaaf74e2e' },
  },
}

describe.skipIf(!bitExact)('the scans of state-space.ts keep their bits', () => {
  it('ssmRecurrence, a diagonal and a dense state matrix', () => {
    const diagonal = { a: positive(1, [4]), b: n(2, [4]), c: n(3, [4]), u: n(4, [9]), d: n(5, []) }
    const dense = { a: mul(n(6, [4, 4]), 0.4), b: n(7, [4]), c: n(8, [4]), u: n(9, [9]), d: n(10, []) }
    const run = (p: typeof diagonal): Value[] => [ssmRecurrence({ a: p.a, b: p.b }, p.c, p.u, p.d)]
    expect({ diagonal: gradientPin(diagonal, run), dense: gradientPin(dense, run) }).toEqual(EXPECTED['ssmRecurrence'])
  })

  it('linearRecurrence, a decay a step and one decay for every step, with and without a start', () => {
    const each = { a: mul(positive(11, [9, 3, 2]), 0.5), b: n(12, [9, 3, 2]), h0: n(13, [3, 2]) }
    const shared = { a: mul(positive(14, [1, 3, 2]), 0.5), b: n(15, [9, 3, 2]), h0: n(16, [3, 2]) }
    const run = (p: typeof each): Value[] => [linearRecurrence(p.a, p.b, p.h0)]
    const bare = (p: typeof each): Value[] => [linearRecurrence(p.a, p.b)]
    expect({
      each: gradientPin(each, run),
      shared: gradientPin(shared, run),
      bare: gradientPin(each, bare),
    }).toEqual(EXPECTED['linearRecurrence'])
  })

  it('selectiveScan with a skip, a gate and a start', () => {
    const input = {
      x: n(21, [2, 9, 3]),
      dt: positive(22, [2, 9, 3]),
      a: negative(23, [3, 4]),
      b: n(24, [2, 9, 4]),
      c: n(25, [2, 9, 4]),
      d: n(26, [3]),
      z: n(27, [2, 9, 3]),
      h0: n(28, [2, 3, 4]),
    }
    const run = (p: typeof input): Value[] => {
      const r = selectiveScan(p)
      return [r.y, r.state]
    }
    const bare = (p: typeof input): Value[] => {
      const r = selectiveScan({ x: p.x, dt: p.dt, a: p.a, b: p.b, c: p.c })
      return [r.y, r.state]
    }
    expect({ full: gradientPin(input, run), bare: gradientPin(input, bare) }).toEqual(EXPECTED['selectiveScan'])
  })

  it('ssd in its three forms, the chunks not dividing the length', () => {
    const input = {
      x: n(31, [2, 11, 2, 3]),
      dt: positive(32, [2, 11, 2]),
      a: negative(33, [2]),
      b: n(34, [2, 11, 4]),
      c: n(35, [2, 11, 4]),
      h0: n(36, [2, 2, 3, 4]),
    }
    const form =
      (f: 'recurrent' | 'quadratic' | 'chunked', chunk: number) =>
      (p: typeof input): Value[] => {
        const r = ssd(p, f, chunk)
        return [r.y, r.state]
      }
    expect({
      recurrent: gradientPin(input, form('recurrent', 4)),
      quadratic: gradientPin(input, form('quadratic', 4)),
      chunked: gradientPin(input, form('chunked', 4)),
      chunkedOne: gradientPin(input, form('chunked', 1)),
      chunkedLong: gradientPin(input, form('chunked', 20)),
    }).toEqual(EXPECTED['ssd'])
  })

  it('deltaRule over a batch of heads, with and without a start', () => {
    const input = {
      q: n(41, [2, 3, 8, 4]),
      k: n(42, [2, 3, 8, 4]),
      v: n(43, [2, 3, 8, 5]),
      beta: mul(positive(44, [2, 3, 8]), 0.3),
      s0: n(45, [2, 3, 5, 4]),
    }
    const run = (p: typeof input): Value[] => {
      const r = deltaRule(p.q, p.k, p.v, p.beta, p.s0)
      return [r.output, r.state]
    }
    const bare = (p: typeof input): Value[] => {
      const r = deltaRule(p.q, p.k, p.v, p.beta)
      return [r.output, r.state]
    }
    expect({ full: gradientPin(input, run), bare: gradientPin(input, bare) }).toEqual(EXPECTED['deltaRule'])
  })

  it('lruScan from zero and from a state', () => {
    const params = lruInit(key(51), 4, 3)
    const input = { params, u: n(52, [2, 9, 3]), re: n(53, [2, 4]), im: n(54, [2, 4]) }
    const run = (p: typeof input): Value[] => {
      const r = lruScan(p.params, p.u, { re: p.re, im: p.im })
      return [r.y, r.state.re, r.state.im]
    }
    const bare = (p: typeof input): Value[] => {
      const r = lruScan(p.params, p.u)
      return [r.y, r.state.re, r.state.im]
    }
    expect({ full: gradientPin(input, run), bare: gradientPin(input, bare) }).toEqual(EXPECTED['lruScan'])
  })
})

describe.skipIf(!bitExact)('the scans of linear-recurrent.ts keep their bits', () => {
  it('decayedLinearAttention, recurrent and chunked, with no decay, one per head and one per key dimension', () => {
    const base = { q: n(61, [2, 2, 7, 3]), k: n(62, [2, 2, 7, 3]), v: n(63, [2, 2, 7, 4]), state: n(64, [2, 2, 3, 4]) }
    const scalar = { ...base, logDecay: neg(positive(65, [2, 2, 7])) }
    const vector = { ...base, logDecay: neg(positive(66, [2, 2, 7, 3])) }
    const run =
      (form: 'recurrent' | 'chunked', chunk: number) =>
      (p: typeof base & { logDecay?: Value }): Value[] => {
        const r = decayedLinearAttention(p, form, chunk)
        return [r.output, r.state]
      }
    expect({
      plainRecurrent: gradientPin(base, run('recurrent', 3)),
      plainChunked: gradientPin(base, run('chunked', 3)),
      scalarRecurrent: gradientPin(scalar, run('recurrent', 3)),
      scalarChunked: gradientPin(scalar, run('chunked', 3)),
      vectorRecurrent: gradientPin(vector, run('recurrent', 3)),
      vectorChunked: gradientPin(vector, run('chunked', 3)),
    }).toEqual(EXPECTED['decayedLinearAttention'])
  })

  it('wkv, the outputs and the state', () => {
    const input = { k: n(71, [2, 9, 3]), v: n(72, [2, 9, 3]), w: positive(73, [3]), u: n(74, [3]) }
    const run = (p: typeof input): Value[] => {
      const r = wkv(p.k, p.v, p.w, p.u)
      return [r.output, r.state.a, r.state.b, r.state.p]
    }
    expect(gradientPin(input, run)).toEqual(EXPECTED['wkv'])
  })
})

describe.skipIf(!bitExact)('the long convolutions keep their bits', () => {
  it('causalConvolution of one row, of several rows, with a short kernel and a skip', () => {
    const one = { u: n(81, [12]), kernel: n(82, [12]), d: n(83, []) }
    const rows = { u: n(84, [3, 12]), kernel: n(85, [5]), d: n(86, []) }
    const cube = { u: n(87, [2, 3, 10]), kernel: n(88, [10]), d: n(89, []) }
    const run = (p: typeof one): Value[] => [causalConvolution(p.u, p.kernel, p.d)]
    expect({ one: gradientPin(one, run), rows: gradientPin(rows, run), cube: gradientPin(cube, run) }).toEqual(
      EXPECTED['causalConvolution'],
    )
  })

  it('channelCausalConvolution with the kernel as long as the sequence, shorter, and one tap', () => {
    const full = { u: n(91, [2, 12, 3]), kernel: n(92, [3, 12]) }
    const short = { u: n(93, [3, 12, 2]), kernel: n(94, [2, 4]) }
    const single = { u: n(95, [2, 6, 2]), kernel: n(96, [2, 1]) }
    const single1 = { u: n(97, [1, 9, 4]), kernel: n(98, [4, 9]) }
    const run = (p: typeof full): Value[] => [channelCausalConvolution(p.u, p.kernel)]
    expect({
      full: gradientPin(full, run),
      short: gradientPin(short, run),
      single: gradientPin(single, run),
      oneExample: gradientPin(single1, run),
    }).toEqual(EXPECTED['channelCausalConvolution'])
  })
})
