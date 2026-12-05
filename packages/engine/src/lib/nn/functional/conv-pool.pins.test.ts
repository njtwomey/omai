import { describe, expect, it } from 'vitest'
import { bitExact, bitsPin } from '../../../testing/pins.ts'
import { vjp } from '../../autodiff/index.ts'
import { col2im, im2col } from '../../numerics/convolution/index.ts'
import { key, normal } from '../../random/index.ts'
import { cast, mul, round, tensor, treeLeaves, type Value } from '../../tensor/index.ts'
import {
  conv,
  conv1d,
  conv2d,
  conv3d,
  convTranspose1d,
  convTranspose2d,
  depthwiseConv,
  fold,
  separableConv,
  unfold,
} from './conv.ts'
import {
  adaptiveAvgPool,
  adaptiveMaxPool,
  avgPool,
  globalAvgPool,
  globalMaxPool,
  lpPool,
  maxPool,
  maxPoolWithIndices,
  maxUnpool,
} from './pooling.ts'

// Convolution and pooling run on kernels that read the strided windows in place (no index table, no materialised windows). None
// of it may move a bit: each case below is the hash, bit for bit (the sign of a zero and the non-finite numbers count), of the
// values a function returns and of the gradient of a loss over them (the cotangent is a fixed normal sample), taken from the
// gather-based convolution and the pooling built from `im2col` windows before the change.

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
/** Small integers, so that the windows of a pooling are full of ties. */
const ties = (seed: number, shape: number[]): Value => round(mul(n(seed, shape), 0.8))

interface Pin {
  readonly values: string
  readonly gradient: string
}

/** The pin of `run` at `inputs`: its output and the gradient of every leaf for a fixed cotangent (or the given one). */
function pin<P>(inputs: P, run: (p: P) => Value, cotangent?: Value): Pin {
  const { out, pullback } = vjp(run, inputs)
  return {
    values: bitsPin([out]),
    gradient: bitsPin(treeLeaves(pullback(cotangent ?? cast(n(900, [...out.shape]), out.dtype)))),
  }
}

// globalAvg and globalAvgKept (values) were retaken after the pairwise order of the tensor sums (TB-22, docs/perf/pairwise-summation.md): the mean
// over the spatial axes is a tensor mean. With the old kernels restored every pin taken from the code before the change passes.
const EXPECTED: Record<string, unknown> = {
  conv2d: {
    plain: {
      values: '0b0395c1ccc5cea9',
      gradient: '4cdb4563ba071ae9',
    },
    strided: {
      values: 'c08952aea17da87c',
      gradient: '4ba2b3fb5d7abd33',
    },
    same: {
      values: '12126bddc9e47575',
      gradient: '2fe00805bea070a7',
    },
  },
  others: {
    grouped: {
      values: 'b6f03388e3c7b638',
      gradient: 'de28d79fe0fb2ff1',
    },
    cube: {
      values: '527e0893d97ac827',
      gradient: '09beca978bc9a451',
    },
    reflect: {
      values: 'defbc8ccf7893f88',
      gradient: 'cfaa09153eb7fdb5',
    },
    circular: {
      values: '2bfb17133ce959d9',
      gradient: '1b9665e2f7aaa678',
    },
    generic: {
      values: '2ba9c8f029429cda',
      gradient: '01d707048227ca9c',
    },
  },
  depthwise: {
    one: {
      values: '9980c4ef16063b77',
      gradient: 'cb0088abb9c1b833',
    },
    multiplied: {
      values: 'd00127c42b512f5a',
      gradient: 'f032080073f6e49c',
    },
    line: {
      values: 'f65b6b160d3582c0',
      gradient: '9a4af202a86958ce',
    },
    cube: {
      values: '6518fa022c511c86',
      gradient: 'c2e37df0123c33ac',
    },
    single: {
      values: '71c3bac228de98cc',
      gradient: 'd2b562475d83a9f9',
    },
    pointwise: {
      values: '171477f3dfd194b5',
      gradient: '5983e51952175575',
    },
    reflect: {
      values: 'beab4257a54c68ab',
      gradient: 'daba8cf998fc4bcb',
    },
  },
  depthwiseSpecial: {
    padded: {
      values: 'a9da3b3ced773c7c',
      gradient: 'ff74eb89687bf7f7',
    },
    bare: {
      values: '4ee33d2a90564460',
      gradient: '500c130afbf7a2b8',
    },
  },
  others2: {
    separable: {
      values: 'df5fbdfbae9d6cb7',
      gradient: '4610d9007b12758c',
    },
    transposed: {
      values: '887830d9ab46e42b',
      gradient: '01e47362bd0c0e08',
    },
    transposedLine: {
      values: '8a5ca79cf77cb306',
      gradient: 'fd9c568dc0efe609',
    },
    unfold: {
      values: 'c42d73656cf29c4d',
      gradient: '38369942c2edf544',
    },
    fold: {
      values: 'c651d4ae3a414f80',
      gradient: '635ee2ea2390c294',
    },
    im2col: {
      values: '087d3ca1c9daece9',
      gradient: '39638a388bc1d22c',
    },
    col2im: {
      values: '53b4e18888c22064',
      gradient: 'f97ac0326c50336c',
    },
  },
  float32conv: {
    depthwise: {
      values: '91f68b62fd6c681e',
      gradient: '011691c7fd4493b5',
    },
    conv: {
      values: '17a8edda9ed74b12',
      gradient: 'd0eef5e91b1b14f1',
    },
  },
  maxPool: {
    plain: {
      values: '7c3bd0c07659d944',
      gradient: '948398cc7df1722c',
    },
    overlapping: {
      values: '51c42d748d4002ec',
      gradient: 'f316dbce2a49f32c',
    },
    strideOne: {
      values: '9b6397ca0c8c2bc2',
      gradient: 'cf8dbde8d3ea77ae',
    },
    dilated: {
      values: '99fa488e06be647e',
      gradient: '0d0d64b231c5c8da',
    },
    ceil: {
      values: '7a8a73881779a2d6',
      gradient: '51d39b89dcc73dbb',
    },
    line: {
      values: '16b763c7eac897d3',
      gradient: 'f850020015752464',
    },
    cube: {
      values: '9f9f0688a2cc36e4',
      gradient: '11c724e867158d2c',
    },
    unbatched: {
      values: 'd10af9377fecb545',
      gradient: '6f73ce14144cfb5e',
    },
  },
  maxTies: {
    ties: {
      values: '5c30d691dae41357',
      gradient: '3eccc9b65c4b27fc',
    },
    tiesOverlapping: {
      values: 'd62d9586b518bd8c',
      gradient: '1ac073e604da2542',
    },
    tiesDilated: {
      values: '4788942868057f90',
      gradient: '75b5a5cc3d76b64e',
    },
    equal: {
      values: '6b34cff515175393',
      gradient: '627e3255154f93b3',
    },
    equalPadded: {
      values: '050cdaddee8cbfd3',
      gradient: 'bbab7fc8052f268c',
    },
    minusInfinity: {
      values: '019475bc281bcf82',
      gradient: '8f09b6216aa38855',
    },
    signedZeros: {
      values: 'e335e20cbdb195a2',
      gradient: '682fb6fab7debf56',
    },
    nan: {
      values: 'd2a6e129597428c3',
      gradient: '3497c94dedebf0a3',
    },
  },
  maxInfiniteCotangent: {
    infinite: {
      values: '327fd7a492d85eaa',
      gradient: '4f42f427ce4e469d',
    },
    overlapping: {
      values: '5164a335dc11d335',
      gradient: '5b9f73590c760f45',
    },
  },
  avgPool: {
    plain: {
      values: '6a57df3b9cbe03e3',
      gradient: '211853f95f96033f',
    },
    padded: {
      values: '7cb7e19b19260ce7',
      gradient: '120b9681d3990719',
    },
    notCounted: {
      values: 'b42e72e55fc16851',
      gradient: 'd45259c42b73f8de',
    },
    ceil: {
      values: 'b6702c91d575fa4d',
      gradient: '870c29a976e4893f',
    },
    ceilNotCounted: {
      values: '6829a0f1087fb241',
      gradient: '59bb37fe3e7f073e',
    },
    strideOne: {
      values: 'e8aa220f5b6ed88f',
      gradient: '36bebf0189f15d2b',
    },
    divisor: {
      values: '42a8e00919dc739b',
      gradient: '50165fcb56956f43',
    },
    line: {
      values: 'edd564b9cf6b4a6b',
      gradient: 'bb50ee60adce9582',
    },
    cube: {
      values: '1f0e13c557fe6f05',
      gradient: '39a1a8f8a77d9a2c',
    },
    unbatched: {
      values: '2566bfb6fb8267d0',
      gradient: '7926f336c05326b4',
    },
    lp: {
      values: '7449a56ad6dafbfc',
      gradient: '980c9e1a61a5b568',
    },
    lpInfinity: {
      values: '4bab0b11bf76fc19',
      gradient: '8dfdac96af9aecd8',
    },
  },
  adaptive: {
    adaptive: {
      values: '32dc39243b6f2be4',
      gradient: '3c18c163c39081a1',
    },
    adaptiveSame: {
      values: '47cc41d1f5d25475',
      gradient: '316d19c4a33df9d6',
    },
    adaptiveKeep: {
      values: '6249389fbd94da07',
      gradient: '09375ee103584617',
    },
    adaptiveUp: {
      values: '25d51b78bd163c8c',
      gradient: '5f0ec0c6f39c0878',
    },
    adaptiveLine: {
      values: '143aa01448f91c98',
      gradient: 'db58bfe82e880e98',
    },
    adaptiveCube: {
      values: 'b4cbba67c6087547',
      gradient: '62013217ad0b9a4d',
    },
    adaptiveUnbatched: {
      values: '0f65edd3e8c2d249',
      gradient: '2c01d48f2c26f9c7',
    },
    adaptiveMax: {
      values: '228ba5afe68e2a1f',
      gradient: 'dba9e503fc6dab89',
    },
    globalAvg: {
      values: 'fa41beb2e44c745e',
      gradient: '0e420091f374db41',
    },
    globalAvgKept: {
      values: 'd9c0273c21a1fe86',
      gradient: 'b46c7f8868114746',
    },
    globalMax: {
      values: '56734758c7d57a5c',
      gradient: 'fd758146ced71be4',
    },
    indices: '382f97ded2e5cc86',
    unpool: {
      values: '243541b42a0546f8',
      gradient: '3a17c48ec8abbf14',
    },
  },
  adaptiveSpecial: {
    forward: {
      values: 'f39062ec4e00dd50',
      gradient: 'fa2267686b37524a',
    },
    infiniteCotangent: {
      values: 'b323cee9cd337043',
      gradient: 'a532b8acf1c118f2',
    },
  },
  float32pool: {
    max: {
      values: 'fb63534b4190ee81',
      gradient: '394c328f598deb83',
    },
    avg: {
      values: '01894f0112d538e1',
      gradient: '28958ad7b5c81d5d',
    },
    adaptive: {
      values: 'd75e6a12e3ed24f6',
      gradient: '2f49a73414f4450e',
    },
  },
}

describe.skipIf(!bitExact)('convolution keeps its bits', () => {
  it('conv2d with a bias, stride, dilation and padding on odd sizes', () => {
    const a = { x: n(1, [2, 3, 7, 6]), w: n(2, [4, 3, 3, 3]), b: n(3, [4]) }
    const b = { x: n(4, [2, 2, 9, 8]), w: n(5, [3, 2, 3, 2]), b: n(6, [3]) }
    const plain = (p: typeof a): Value => conv2d(p.x, p.w, { bias: p.b, padding: 1 })
    const strided = (p: typeof a): Value =>
      conv2d(p.x, p.w, { bias: p.b, stride: [2, 1], dilation: [2, 1], padding: [2, 1] })
    const same = (p: typeof a): Value => conv2d(p.x, p.w, { padding: 'same' })
    expect({ plain: pin(a, plain), strided: pin(b, strided), same: pin(b, same) }).toEqual(EXPECTED['conv2d'])
  })

  it('conv1d with groups, conv3d, reflect and circular padding', () => {
    const grouped = { x: n(7, [2, 4, 9]), w: n(8, [6, 2, 3]) }
    const cube = { x: n(9, [1, 2, 4, 3, 3]), w: n(10, [3, 2, 2, 2, 2]) }
    const flat = { x: n(11, [1, 2, 6, 5]), w: n(12, [2, 2, 3, 3]) }
    expect({
      grouped: pin(grouped, (p) => conv1d(p.x, p.w, { groups: 2, padding: 1, stride: 2 })),
      cube: pin(cube, (p) => conv3d(p.x, p.w, { padding: 1 })),
      reflect: pin(flat, (p) => conv2d(p.x, p.w, { padding: 1, paddingMode: 'reflect' })),
      circular: pin(flat, (p) => conv2d(p.x, p.w, { padding: 'same', paddingMode: 'circular' })),
      generic: pin(flat, (p) => conv(p.x, p.w, { padding: 2, dilation: 2 })),
    }).toEqual(EXPECTED['others'])
  })

  it('depthwise convolution: a multiplier, strides, dilation, three axes, one channel and a single sample', () => {
    const one = { x: n(13, [3, 5, 8, 7]), w: n(14, [5, 1, 3, 3]) }
    const multiplied = { x: n(15, [2, 3, 9, 8]), w: n(16, [6, 1, 3, 2]) }
    const line = { x: n(17, [2, 4, 11]), w: n(18, [4, 1, 3]) }
    const cube = { x: n(19, [1, 2, 4, 4, 5]), w: n(20, [2, 1, 2, 3, 2]) }
    const single = { x: n(21, [2, 1, 6, 6]), w: n(22, [3, 1, 3, 3]) }
    const bare = { x: n(23, [1, 3, 5]), w: n(24, [3, 1, 1]) }
    expect({
      one: pin(one, (p) => depthwiseConv(p.x, p.w, { padding: 1 })),
      multiplied: pin(multiplied, (p) => depthwiseConv(p.x, p.w, { stride: 2, dilation: 2, padding: [2, 1] })),
      line: pin(line, (p) => depthwiseConv(p.x, p.w, { padding: 'same' })),
      cube: pin(cube, (p) => depthwiseConv(p.x, p.w, { padding: 1 })),
      single: pin(single, (p) => depthwiseConv(p.x, p.w, { padding: 1 })),
      pointwise: pin(bare, (p) => depthwiseConv(p.x, p.w)),
      reflect: pin(one, (p) => depthwiseConv(p.x, p.w, { padding: 1, paddingMode: 'reflect' })),
    }).toEqual(EXPECTED['depthwise'])
  })

  it('depthwise convolution keeps the products of zero padding with Infinity and NaN, and the sign of a zero', () => {
    const w = tensor([
      [
        [
          [1, Number.POSITIVE_INFINITY],
          [0, 2],
        ],
      ],
      [
        [
          [Number.NaN, 1],
          [1, -0],
        ],
      ],
    ])
    const x = tensor([
      [
        [
          [1, -0],
          [0, 3],
        ],
        [
          [2, 2],
          [-1, 0],
        ],
      ],
    ])
    expect({
      padded: pin({ x, w }, (p) => depthwiseConv(p.x, p.w, { padding: 1 })),
      bare: pin({ x, w }, (p) => depthwiseConv(p.x, p.w)),
    }).toEqual(EXPECTED['depthwiseSpecial'])
  })

  it('separable and transposed convolutions, unfold and fold', () => {
    const s = { x: n(25, [2, 3, 6, 6]), d: n(26, [3, 1, 3, 3]), p: n(27, [4, 3, 1, 1]) }
    const t = { x: n(28, [2, 4, 3, 3]), w: n(29, [4, 2, 4, 4]) }
    const l = { x: n(30, [1, 2, 4]), w: n(31, [2, 3, 3]) }
    const u = { x: n(32, [2, 3, 6, 5]) }
    const f = { c: n(33, [1, 3 * 4, 30]) }
    const g = { c: n(60, [1, 3 * 4, 12]) }
    expect({
      separable: pin(s, (q) => separableConv(q.x, q.d, q.p, { padding: 1 })),
      transposed: pin(t, (q) => convTranspose2d(q.x, q.w, { stride: 2, padding: 1, groups: 2 })),
      transposedLine: pin(l, (q) => convTranspose1d(q.x, q.w, { stride: 2, padding: 1, outputPadding: 1 })),
      unfold: pin(u, (q) => unfold(q.x, [3, 2], { stride: [1, 2], padding: 1, dilation: [2, 1] })),
      fold: pin(f, (q) => fold(q.c, [4, 5], [2, 2], { padding: 1 })),
      im2col: pin(u, (q) => im2col(q.x, [2, 3], { stride: 1, padding: [1, 0] })),
      col2im: pin(g, (q) => col2im(q.c, [4, 5], [2, 2], { stride: 1, padding: 0 })),
    }).toEqual(EXPECTED['others2'])
  })

  it('float32 keeps the chain of operations', () => {
    const x = cast(n(34, [2, 3, 6, 6]), 'float32')
    const w = cast(n(35, [3, 1, 3, 3]), 'float32')
    const full = cast(n(36, [4, 3, 3, 3]), 'float32')
    expect({
      depthwise: pin({ x, w }, (p) => depthwiseConv(p.x, p.w, { padding: 1 })),
      conv: pin({ x, w: full }, (p) => conv2d(p.x, p.w, { padding: 1, stride: 2 })),
    }).toEqual(EXPECTED['float32conv'])
  })
})

describe.skipIf(!bitExact)('pooling keeps its bits', () => {
  it('max pooling with strides, padding, dilation and ceil mode, in one to three axes', () => {
    const a = { x: n(40, [2, 3, 8, 7]) }
    const line = { x: n(41, [2, 3, 9]) }
    const cube = { x: n(42, [1, 2, 4, 5, 4]) }
    expect({
      plain: pin(a, (p) => maxPool(p.x, 2)),
      overlapping: pin(a, (p) => maxPool(p.x, 3, { stride: 2, padding: 1 })),
      strideOne: pin(a, (p) => maxPool(p.x, [3, 2], { stride: 1 })),
      dilated: pin(a, (p) => maxPool(p.x, 2, { dilation: 2, stride: 1 })),
      ceil: pin(a, (p) => maxPool(p.x, 3, { stride: 2, ceilMode: true })),
      line: pin(line, (p) => maxPool(p.x, [3], { stride: 2, padding: 1, ceilMode: true })),
      cube: pin(cube, (p) => maxPool(p.x, 2, { stride: 1 })),
      unbatched: pin({ x: n(43, [3, 6, 6]) }, (p) => maxPool(p.x, [2, 2])),
    }).toEqual(EXPECTED['maxPool'])
  })

  it('max pooling shares the gradient of tied values equally: small integers, equal windows, -Infinity padding and NaN', () => {
    const t = { x: ties(44, [2, 2, 6, 6]) }
    const flat = {
      x: tensor([
        [
          [
            [2, 2, 2, 2],
            [2, 2, 2, 2],
            [2, 2, 2, 2],
            [2, 2, 2, 2],
          ],
        ],
      ]),
    }
    const low = Number.NEGATIVE_INFINITY
    const inf = {
      x: tensor([
        [
          [
            [low, low, 1, low],
            [low, 3, 3, low],
            [low, low, low, low],
          ],
        ],
      ]),
    }
    const zeros = {
      x: tensor([
        [
          [
            [0, -0, 0, -0],
            [-0, -0, 0, 0],
            [-0, 0, -0, 0],
          ],
        ],
      ]),
    }
    const nan = {
      x: tensor([
        [
          [
            [1, Number.NaN, 2, 3],
            [4, 5, 6, 6],
          ],
        ],
      ]),
    }
    expect({
      ties: pin(t, (p) => maxPool(p.x, 2)),
      tiesOverlapping: pin(t, (p) => maxPool(p.x, 3, { stride: 1, padding: 1 })),
      tiesDilated: pin(t, (p) => maxPool(p.x, 2, { stride: 1, dilation: 2 })),
      equal: pin(flat, (p) => maxPool(p.x, 2)),
      equalPadded: pin(flat, (p) => maxPool(p.x, 3, { stride: 1, padding: 1 })),
      minusInfinity: pin(inf, (p) => maxPool(p.x, 2, { stride: 1, padding: 1 })),
      signedZeros: pin(zeros, (p) => maxPool(p.x, 2, { stride: 1 })),
      nan: pin(nan, (p) => maxPool(p.x, 2, { stride: 1 })),
    }).toEqual(EXPECTED['maxTies'])
  })

  it('max pooling with a cotangent of Infinity and NaN', () => {
    const x = { x: ties(45, [1, 2, 4, 4]) }
    const cotangent = tensor([
      [
        [
          [Number.POSITIVE_INFINITY, 1, Number.NaN, -1],
          [1, 2, 3, 4],
        ],
        [
          [0, Number.NEGATIVE_INFINITY, 2, 3],
          [1, 1, 1, 1],
        ],
      ],
    ])
    expect({
      infinite: pin(x, (p) => maxPool(p.x, [2, 1]), cotangent),
      overlapping: pin(x, (p) => maxPool(p.x, [2, 2], { stride: 1 }), n(901, [1, 2, 3, 3])),
    }).toEqual(EXPECTED['maxInfiniteCotangent'])
  })

  it('average pooling: padding counted or not, ceil mode, a divisor, overlapping windows', () => {
    const a = { x: n(46, [2, 3, 8, 7]) }
    const line = { x: n(47, [2, 3, 9]) }
    const cube = { x: n(48, [1, 2, 4, 5, 4]) }
    expect({
      plain: pin(a, (p) => avgPool(p.x, 2)),
      padded: pin(a, (p) => avgPool(p.x, 3, { stride: 2, padding: 1 })),
      notCounted: pin(a, (p) => avgPool(p.x, 3, { stride: 2, padding: 1, countIncludePad: false })),
      ceil: pin(a, (p) => avgPool(p.x, 3, { stride: 2, ceilMode: true })),
      ceilNotCounted: pin(a, (p) => avgPool(p.x, 3, { stride: 2, padding: 1, ceilMode: true, countIncludePad: false })),
      strideOne: pin(a, (p) => avgPool(p.x, [3, 2], { stride: 1 })),
      divisor: pin(a, (p) => avgPool(p.x, 2, { divisorOverride: 3 })),
      line: pin(line, (p) => avgPool(p.x, [4], { stride: 3, padding: 2 })),
      cube: pin(cube, (p) => avgPool(p.x, 2, { stride: 1 })),
      unbatched: pin({ x: n(49, [3, 6, 6]) }, (p) => avgPool(p.x, [2, 2])),
      lp: pin(a, (p) => lpPool(p.x, 2, 2)),
      lpInfinity: pin(a, (p) => lpPool(p.x, Number.POSITIVE_INFINITY, 2)),
    }).toEqual(EXPECTED['avgPool'])
  })

  it('adaptive pooling, global pooling and the indices of max pooling', () => {
    const a = { x: n(50, [2, 3, 7, 5]) }
    const line = { x: n(51, [2, 3, 10]) }
    const cube = { x: n(52, [1, 2, 5, 4, 3]) }
    const small = { x: n(53, [1, 2, 3, 2]) }
    const t = ties(54, [2, 2, 6, 6])
    const { indices } = maxPoolWithIndices(t, [2, 2], { stride: 1, padding: 1 })
    const unpooled = { v: n(55, [1, 1, 2, 2]) }
    const idx = maxPoolWithIndices(n(56, [1, 1, 4, 4]), [2, 2]).indices
    expect({
      adaptive: pin(a, (p) => adaptiveAvgPool(p.x, [3, 2])),
      adaptiveSame: pin(a, (p) => adaptiveAvgPool(p.x, [7, 5])),
      adaptiveKeep: pin(a, (p) => adaptiveAvgPool(p.x, [3, null])),
      adaptiveUp: pin(small, (p) => adaptiveAvgPool(p.x, [5, 3])),
      adaptiveLine: pin(line, (p) => adaptiveAvgPool(p.x, 4)),
      adaptiveCube: pin(cube, (p) => adaptiveAvgPool(p.x, [2, 3, 2])),
      adaptiveUnbatched: pin({ x: n(57, [3, 8]) }, (p) => adaptiveAvgPool(p.x, [3])),
      adaptiveMax: pin(a, (p) => adaptiveMaxPool(p.x, [3, 2])),
      globalAvg: pin(a, (p) => globalAvgPool(p.x)),
      globalAvgKept: pin(cube, (p) => globalAvgPool(p.x, true)),
      globalMax: pin(a, (p) => globalMaxPool(p.x)),
      indices: bitsPin([indices]),
      unpool: pin(unpooled, (p) => maxUnpool(p.v, idx, [2, 2])),
    }).toEqual(EXPECTED['adaptive'])
  })

  it('adaptive pooling keeps what Infinity and NaN do to the other windows of a row', () => {
    const x = tensor([[[1, 2, Number.POSITIVE_INFINITY, 4, 5, 6]], [[1, Number.NaN, 3, 4, 5, 6]]])
    const cotangent = tensor([[[Number.POSITIVE_INFINITY, 1, 2]], [[1, 2, Number.NaN]]])
    expect({
      forward: pin({ x }, (p) => adaptiveAvgPool(p.x, 3)),
      infiniteCotangent: pin({ x: n(58, [2, 1, 6]) }, (p) => adaptiveAvgPool(p.x, 3), cotangent),
    }).toEqual(EXPECTED['adaptiveSpecial'])
  })

  it('float32 keeps the chain of operations', () => {
    const x = cast(n(59, [2, 3, 8, 7]), 'float32')
    expect({
      max: pin({ x }, (p) => maxPool(p.x, 3, { stride: 2, padding: 1 })),
      avg: pin({ x }, (p) => avgPool(p.x, 3, { stride: 2, padding: 1, countIncludePad: false })),
      adaptive: pin({ x }, (p) => adaptiveAvgPool(p.x, [3, 2])),
    }).toEqual(EXPECTED['float32pool'])
  })
})
