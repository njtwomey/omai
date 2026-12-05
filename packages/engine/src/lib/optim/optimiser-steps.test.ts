import { describe, expect, it } from 'vitest'
import { bitExact } from '../../testing/pins.ts'
import { jvp } from '../autodiff/index.ts'
import { add, cast, isValue, mul, sin, tensor, toFlat, type Value, zeros } from '../tensor/index.ts'
import { mapFused } from './_fused.ts'
import {
  adadelta,
  adagrad,
  adam,
  adamax,
  adamw,
  advi,
  adviDecay,
  amsgrad,
  applyUpdates,
  chain,
  clipByGlobalNorm,
  type GradientTransformation,
  lamb,
  lion,
  nadam,
  radam,
  rmsprop,
  scaleByAdam,
  scaleByLearningRate,
  sgd,
  signSgd,
  sophiaLite,
} from './index.ts'

// The element-wise optimisers run their updates as fused kernels where the leaves are concrete float64 tensors, and as the
// chain of tensor operations inside a transformation. The trajectories below were taken from the code that was the chain
// everywhere (twelve steps of every optimiser, each update, state and parameter hashed, and two steps on a gradient of zeros,
// tiny and huge numbers, a NaN and an infinity), so they pin every bit of the update across the change to the kernels.

type Params = { w: Value; b: Value }

function startParams(): Params {
  return {
    w: tensor([
      [0.5, -1.25, 2, 0.1],
      [-0.3, 0.75, 1.5, -2.2],
      [0.9, -0.05, 1.1, 0.6],
    ]),
    b: tensor([0.2, -0.7, 1.3, 0, -1.6]),
  }
}

// A gradient that depends on the point and the step: sin(1.7 p + 0.3 step) + 0.1 p.
function gradientAt(p: Params, step: number): Params {
  const g = (x: Value): Value => add(sin(add(mul(x, 1.7), 0.3 * step)), mul(x, 0.1))
  return { w: g(p.w), b: g(p.b) }
}

// Every number of a tree of tensors, numbers, arrays and records, in key order.
function collect(x: unknown, out: number[]): void {
  if (typeof x === 'number') out.push(x)
  else if (Array.isArray(x)) for (const e of x) collect(e, out)
  else if (x !== null && typeof x === 'object') {
    if ('dtype' in x && 'shape' in x) out.push(...toFlat(x as Value))
    else for (const k of Object.keys(x).sort()) collect((x as Record<string, unknown>)[k], out)
  }
}

// FNV-1a over the 32-bit words of the doubles' bytes, every NaN alike: equal exactly when every number is equal bit for bit.
function bitsHash(xs: readonly number[]): string {
  const bytes = new Float64Array(1)
  const words = new Uint32Array(bytes.buffer)
  let h = 0x811c9dc5
  const mix = (w: number): void => {
    h ^= w
    h = Math.imul(h, 0x01000193) >>> 0
  }
  for (const x of xs) {
    bytes[0] = Number.isNaN(x) ? 0 : x
    mix(Number.isNaN(x) ? 0x7ff80000 : (words[0] as number))
    mix(Number.isNaN(x) ? 1 : (words[1] as number))
  }
  return h.toString(16)
}

// Twelve steps on gradients that follow the point: the hash covers every update, state and parameter of every step.
function trajectory(opt: GradientTransformation): { hash: string; head: number[] } {
  let params = startParams()
  let state = opt.init(params)
  const numbers: number[] = []
  for (let step = 0; step < 12; step++) {
    const r = opt.update(gradientAt(params, step), state, params)
    state = r.state
    params = applyUpdates(params, r.updates) as Params
    collect(r.updates, numbers)
    collect(r.state, numbers)
    collect(params, numbers)
  }
  return { hash: bitsHash(numbers), head: toFlat(params.w).slice(0, 3) }
}

// Two steps on a gradient that holds zeros of both signs, tiny and huge entries, a NaN and an infinity.
function edges(opt: GradientTransformation): string {
  const params = {
    w: tensor([0, -0, 1e-300, -1e-300, 1e300, 1, -1, 3e-9]),
    b: tensor([7, Number.NaN, Number.POSITIVE_INFINITY, 0.5]),
  }
  let state = opt.init(params)
  const numbers: number[] = []
  for (let step = 0; step < 2; step++) {
    const r = opt.update(params, state, params)
    state = r.state
    collect(r.updates, numbers)
    collect(r.state, numbers)
  }
  return bitsHash(numbers)
}

const makers: Record<string, () => GradientTransformation> = {
  adam: () => adam({ learningRate: 1e-2 }),
  'adam with weight decay': () => adam({ learningRate: 1e-2, weightDecay: 0.1, b1: 0.8, b2: 0.99, eps: 1e-6 }),
  'adam with amsgrad': () => adam({ learningRate: 1e-2, amsgrad: true }),
  amsgrad: () => amsgrad({ learningRate: 5e-3, weightDecay: 0.01 }),
  adamw: () => adamw({ learningRate: 1e-2 }),
  'adamw with amsgrad': () => adamw({ learningRate: 1e-2, amsgrad: true, weightDecay: 0.05 }),
  'adam on a schedule': () => adam({ learningRate: (t: number) => 0.05 / (1 + t) }),
  'adam after clipping': () => chain(clipByGlobalNorm(0.5), adam({ learningRate: 1e-2 })),
  nadam: () => nadam({ learningRate: 2e-3 }),
  'nadam with decoupled decay': () => nadam({ learningRate: 2e-3, weightDecay: 0.1, decoupledWeightDecay: true }),
  radam: () => radam({ learningRate: 1e-3 }),
  'radam with decay': () => radam({ learningRate: 1e-3, weightDecay: 0.1 }),
  adamax: () => adamax({ learningRate: 2e-3, weightDecay: 0.05 }),
  lion: () => lion({ learningRate: 1e-3 }),
  lamb: () => lamb({ learningRate: 1e-3, weightDecay: 0.01 }),
  rmsprop: () => rmsprop({ learningRate: 1e-2 }),
  'centred rmsprop': () => rmsprop({ learningRate: 1e-2, centered: true, decay: 0.9 }),
  'rmsprop with momentum and decay': () =>
    rmsprop({ learningRate: 1e-2, centered: true, momentum: 0.9, weightDecay: 0.1, eps: 1e-6 }),
  adagrad: () => adagrad({ learningRate: 0.1 }),
  'adagrad with decay and accumulator': () =>
    adagrad({ learningRate: 0.1, lrDecay: 0.05, initialAccumulator: 0.1, weightDecay: 0.01 }),
  adadelta: () => adadelta({ weightDecay: 0.01 }),
  advi: () => advi({ learningRate: adviDecay(0.5) }),
  sgd: () => sgd({ learningRate: 0.05 }),
  'sgd with momentum': () => sgd({ learningRate: 0.05, momentum: 0.9 }),
  'sgd with dampened Nesterov momentum': () =>
    sgd({ learningRate: 0.05, momentum: 0.9, dampening: 0.1, weightDecay: 0.01, nesterov: true }),
  'sgd with Nesterov momentum': () => sgd({ learningRate: 0.05, momentum: 0.8, nesterov: true }),
  'sophia-lite': () => sophiaLite({ learningRate: 1e-3, hessianEvery: 3 }),
  signum: () => signSgd({ learningRate: 0.01, momentum: 0.9 }),
  'scaleByAdam with a learning rate': () => chain(scaleByAdam(0.9, 0.999, 1e-8), scaleByLearningRate(0.01)),
}

const pins: Record<string, { hash: string; edges: string; head: number[] }> = {
  adam: { hash: '2f240fa2', edges: 'fc62c50', head: [0.3976337558396955, -1.158967320644732, 2.098470506416215] },
  'adam with weight decay': {
    hash: '68410c01',
    edges: '68166886',
    head: [0.40474205052205553, -1.165223825446672, 2.0501892376860775],
  },
  'adam with amsgrad': {
    hash: '4d1d42e7',
    edges: 'ef297f39',
    head: [0.3976345956438307, -1.1589707518269865, 2.098470506416215],
  },
  amsgrad: {
    hash: 'e3beafad',
    edges: 'a6316ac7',
    head: [0.44968585342541656, -1.2031340134560826, 2.0496210889160444],
  },
  adamw: { hash: 'c854c377', edges: '3511df26', head: [0.39708031117106063, -1.1575859920321128, 2.0961122505024217] },
  'adamw with amsgrad': {
    hash: 'dd329b89',
    edges: '6a204a61',
    head: [0.39487347031259423, -1.152079868682086, 2.0867028068640403],
  },
  'adam on a schedule': {
    hash: '9c209d7e',
    edges: 'ef82f85d',
    head: [0.35165145132811476, -1.1112796107878062, 2.137946859595387],
  },
  'adam after clipping': {
    hash: 'b65fa94',
    edges: 'fc62c50',
    head: [0.39841748273754646, -1.1607976389495538, 2.0977241576895196],
  },
  nadam: { hash: '2fd712f1', edges: '493ea8ba', head: [0.48969478274113315, -1.241015290308196, 2.014984477877979] },
  'nadam with decoupled decay': {
    hash: '1536e390',
    edges: '9172faae',
    head: [0.48850269017850273, -1.2380687131671564, 2.0102405926899705],
  },
  radam: { hash: 'e25b873b', edges: '35a0fa67', head: [0.49524566141850856, -1.2446449391681647, 2.001791753800138] },
  'radam with decay': {
    hash: 'bd73ddc1',
    edges: 'a593eaee',
    head: [0.49498756271872923, -1.2439995039575231, 2.0007335214438737],
  },
  adamax: { hash: '83342a94', edges: '73abc2a8', head: [0.4825739370009975, -1.2330324689723573, 2.0096359738285723] },
  lion: { hash: 'a5b6a961', edges: '4eb18bd4', head: [0.4919940640327799, -1.2419850640822794, 2.0099759341322203] },
  lamb: { hash: '93120ac', edges: 'b3008da', head: [0.48604972878437247, -1.2366204436672048, 2.014255267675034] },
  rmsprop: {
    hash: '36634228',
    edges: '38490c03',
    head: [0.009056042001819848, -1.0934546143694266, 2.248053434649598],
  },
  'centred rmsprop': {
    hash: '49242eb',
    edges: '2f6a50a2',
    head: [0.3424548201710506, -1.1628383297617737, 2.147468615546864],
  },
  'rmsprop with momentum and decay': {
    hash: 'ba448fa4',
    edges: '5462e2ab',
    head: [-1.949017903042116, -0.21803816497734482, 2.404607849181288],
  },
  adagrad: { hash: 'b99d4cb8', edges: 'f2af572', head: [0.013537300186065962, -1.0898750317979709, 2.251116807678043] },
  'adagrad with decay and accumulator': {
    hash: 'ef3b9a7b',
    edges: '247cde08',
    head: [0.0995850506487284, -1.0601858809691675, 2.2077299812605693],
  },
  adadelta: { hash: 'a2b8c3af', edges: '305ad8b', head: [0.4826414742901376, -1.2364739627921426, 2.032676232906967] },
  advi: { hash: '1cbc8c6d', edges: '514e5a57', head: [-0.7926291749349481, -1.0992510022398327, 2.1596358200608545] },
  sgd: { hash: '3448e92f', edges: '82a5f225', head: [0.11280248703218297, -1.157631009765982, 2.1029441589157036] },
  'sgd with momentum': {
    hash: '2b9d45b5',
    edges: '68a44c63',
    head: [-1.9220494150750544, -0.7285386284746688, 2.4452476047631975],
  },
  'sgd with dampened Nesterov momentum': {
    hash: '1e667fe9',
    edges: '4585766d',
    head: [-1.828973466224376, -1.0185561276723991, 2.2322154232154334],
  },
  'sgd with Nesterov momentum': {
    hash: '8102d295',
    edges: '1ccd4a7c',
    head: [-1.5021241597225852, -1.1773899178438003, 2.1762267953850123],
  },
  'sophia-lite': {
    hash: '9d5e1bc6',
    edges: '6e62171a',
    head: [0.48740692769051963, -1.2365074225255572, 2.009594721759604],
  },
  signum: { hash: '6aafd77c', edges: '83b75f07', head: [0.3799999999999999, -1.13, 2.1199999999999974] },
  'scaleByAdam with a learning rate': {
    hash: '2f240fa2',
    edges: 'fc62c50',
    head: [0.3976337558396955, -1.158967320644732, 2.098470506416215],
  },
}

describe.skipIf(!bitExact)('the optimisers keep the bits of their updates', () => {
  for (const [name, make] of Object.entries(makers)) {
    it(name, () => {
      const pin = pins[name] as { hash: string; edges: string; head: number[] }
      const run = trajectory(make())
      expect(run.head).toEqual(pin.head)
      expect(run.hash).toBe(pin.hash)
      expect(edges(make())).toBe(pin.edges)
    })
  }
})

// A traced value takes the chain of operations, a concrete one the kernels: both give the same bits, step after step.
function tensorsOf(x: unknown, out: Value[] = []): Value[] {
  if (isValue(x)) out.push(x)
  else if (Array.isArray(x)) for (const e of x) tensorsOf(e, out)
  else if (x !== null && typeof x === 'object')
    for (const k of Object.keys(x).sort()) tensorsOf((x as Record<string, unknown>)[k], out)
  return out
}

// These read the value of a gradient (a norm that decides a branch), which a traced gradient does not give.
const needsConcrete = new Set(['adam after clipping', 'lamb'])

describe('inside a transformation the chain of operations gives the bits of the kernels', () => {
  for (const [name, make] of Object.entries(makers)) {
    if (needsConcrete.has(name)) continue
    it(name, () => {
      const opt = make()
      let params = startParams()
      let state = opt.init(params)
      for (let step = 0; step < 8; step++) {
        const grads = gradientAt(params, step)
        const r = opt.update(grads, state, params)
        const inside = jvp(
          (g: Params) => {
            const q = opt.update(g, state, params)
            return [q.updates, tensorsOf(q.state)]
          },
          grads,
          grads,
        ).out
        const expected: number[] = []
        collect(r.updates, expected)
        collect(tensorsOf(r.state), expected)
        const actual: number[] = []
        collect(inside, actual)
        expect(bitsHash(actual)).toBe(bitsHash(expected))
        state = r.state
        params = applyUpdates(params, r.updates) as Params
      }
    })
  }
})

describe('leaves of any shape', () => {
  it('a scalar, an empty array and a matrix take the kernels and the chain alike', () => {
    const params = {
      s: tensor(2),
      e: zeros([0]),
      m: tensor([
        [0.5, -1],
        [2, 0.25],
      ]),
    }
    for (const opt of [
      adam({ learningRate: 0.1, amsgrad: true }),
      rmsprop({ learningRate: 0.1, centered: true, momentum: 0.5 }),
    ]) {
      const state = opt.init(params)
      const outside = opt.update(params, state, params)
      const inside = jvp((g: typeof params) => opt.update(g, state, params).updates, params, params).out
      const a = outside.updates as typeof params
      const b = inside as typeof params
      for (const k of ['s', 'e', 'm'] as const) {
        expect(a[k].shape).toEqual(params[k].shape)
        expect(bitsHash(toFlat(a[k]))).toBe(bitsHash(toFlat(b[k])))
      }
    }
  })
})

describe('mapFused', () => {
  const weights = { a: tensor([1, 2]), b: tensor([3]) }
  const compose =
    (counter: { calls: number }) =>
    (g: Value, p: Value): Value[] => {
      counter.calls += 1
      return [add(g, mul(p, 0.5))]
    }

  it('takes the kernel for concrete float64 leaves and the composition for the others', () => {
    const counter = { calls: 0 }
    const [fused] = mapFused('decay', 1, [0.5], compose(counter), weights, weights) as [typeof weights]
    expect(counter.calls).toBe(0)
    expect(Object.keys(fused)).toEqual(['a', 'b'])
    expect(toFlat(fused.a)).toEqual([1.5, 3])
    const single = { a: cast(weights.a, 'float32'), b: cast(weights.b, 'float32') }
    const [composed] = mapFused('decay', 1, [0.5], compose(counter), single, single) as [typeof single]
    expect(counter.calls).toBe(2)
    expect(composed.a.dtype).toBe('float32')
    expect(toFlat(composed.b)).toEqual([4.5])
  })

  it('keeps an empty tree and refuses trees of different structure', () => {
    const counter = { calls: 0 }
    expect(mapFused('decay', 1, [0.5], compose(counter), {}, {})).toEqual([{}])
    expect(() => mapFused('decay', 1, [0.5], compose(counter), { a: weights.a }, { b: weights.a })).toThrow(
      'different structures',
    )
  })

  it('leaves an optimiser of float32 parameters in float32', () => {
    const params = { w: cast(tensor([0.5, -1]), 'float32') }
    const opt = adam({ learningRate: 0.1 })
    const { updates } = opt.update(params, opt.init(params), params)
    expect((updates as typeof params).w.dtype).toBe('float32')
  })
})
