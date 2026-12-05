import { describe, expect, it } from 'vitest'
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
// chain of tensor operations inside a transformation. Three things are tested: each update against a plain scalar reference of its
// formula (the golden tests hold the optimisers to torch.optim and optax), the kernels against the chain of operations, step
// after step and on gradients of zeros, tiny and huge numbers, a NaN and an infinity, and the shapes and dtypes of the leaves.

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

// Plain scalar references of the update rules, in torch's conventions. Each takes the gradient and the parameters of a step and
// returns the update; the state is kept in the closure. The optimiser under test is given the same gradients and parameters.
type Ref = (g: readonly number[], p: readonly number[], step: number) => number[]
const lrAt = (lr: number | ((t: number) => number), t: number): number => (typeof lr === 'number' ? lr : lr(t))

function refSgd(o: {
  lr: number
  momentum?: number
  dampening?: number
  nesterov?: boolean
  weightDecay?: number
}): Ref {
  const momentum = o.momentum ?? 0
  const dampening = o.dampening ?? 0
  let buf: number[] | undefined
  return (g, p) => {
    const first = buf === undefined
    buf = buf ?? Array.from(g, () => 0)
    return g.map((gi, i) => {
      let d = gi + (o.weightDecay ?? 0) * (p[i] as number)
      if (momentum > 0) {
        const next = first ? d : momentum * (buf?.[i] as number) + (1 - dampening) * d
        ;(buf as number[])[i] = next
        d = o.nesterov ? d + momentum * next : next
      }
      return -o.lr * d
    })
  }
}

function refAdam(o: {
  lr: number | ((t: number) => number)
  b1?: number
  b2?: number
  eps?: number
  weightDecay?: number
  amsgrad?: boolean
  decoupled?: boolean
}): Ref {
  const b1 = o.b1 ?? 0.9
  const b2 = o.b2 ?? 0.999
  const eps = o.eps ?? 1e-8
  let m: number[] | undefined
  let v: number[] | undefined
  let top: number[] | undefined
  return (g, p, step) => {
    m = m ?? g.map(() => 0)
    v = v ?? g.map(() => 0)
    top = top ?? g.map(() => 0)
    const t = step + 1
    return g.map((gi, i) => {
      const gg = o.decoupled ? gi : gi + (o.weightDecay ?? 0) * (p[i] as number)
      m = m as number[]
      v = v as number[]
      top = top as number[]
      m[i] = b1 * (m[i] as number) + (1 - b1) * gg
      v[i] = b2 * (v[i] as number) + (1 - b2) * gg * gg
      top[i] = Math.max(top[i] as number, v[i] as number)
      const second = o.amsgrad ? (top[i] as number) : (v[i] as number)
      const u = (m[i] as number) / (1 - b1 ** t) / (Math.sqrt(second) / Math.sqrt(1 - b2 ** t) + eps)
      return -lrAt(o.lr, step) * (o.decoupled ? u + (o.weightDecay ?? 0.01) * (p[i] as number) : u)
    })
  }
}

function refRmsprop(o: {
  lr: number
  decay?: number
  eps?: number
  momentum?: number
  centered?: boolean
  weightDecay?: number
}): Ref {
  const decay = o.decay ?? 0.99
  const eps = o.eps ?? 1e-8
  let v: number[] | undefined
  let mean: number[] | undefined
  let buf: number[] | undefined
  return (g, p) => {
    v = v ?? g.map(() => 0)
    mean = mean ?? g.map(() => 0)
    const first = buf === undefined
    buf = buf ?? g.map(() => 0)
    return g.map((gi, i) => {
      const gg = gi + (o.weightDecay ?? 0) * (p[i] as number)
      v = v as number[]
      mean = mean as number[]
      buf = buf as number[]
      v[i] = decay * (v[i] as number) + (1 - decay) * gg * gg
      let denom: number
      if (o.centered) {
        mean[i] = (mean[i] as number) + (gg - (mean[i] as number)) * (1 - decay)
        denom = Math.sqrt((v[i] as number) - (mean[i] as number) ** 2) + eps
      } else denom = Math.sqrt(v[i] as number) + eps
      let d = gg / denom
      if ((o.momentum ?? 0) > 0) {
        buf[i] = first ? d : (o.momentum as number) * (buf[i] as number) + d
        d = buf[i] as number
      }
      return -o.lr * d
    })
  }
}

function refAdagrad(o: {
  lr: number
  eps?: number
  initialAccumulator?: number
  lrDecay?: number
  weightDecay?: number
}): Ref {
  let sum: number[] | undefined
  return (g, p, step) => {
    sum = sum ?? g.map(() => o.initialAccumulator ?? 0)
    return g.map((gi, i) => {
      const gg = gi + (o.weightDecay ?? 0) * (p[i] as number)
      sum = sum as number[]
      sum[i] = (sum[i] as number) + gg * gg
      return (-o.lr / (1 + step * (o.lrDecay ?? 0))) * (gg / (Math.sqrt(sum[i] as number) + (o.eps ?? 1e-10)))
    })
  }
}

function refAdadelta(o: { rho?: number; eps?: number; weightDecay?: number }): Ref {
  const rho = o.rho ?? 0.9
  const eps = o.eps ?? 1e-6
  let sq: number[] | undefined
  let acc: number[] | undefined
  return (g, p) => {
    sq = sq ?? g.map(() => 0)
    acc = acc ?? g.map(() => 0)
    return g.map((gi, i) => {
      const gg = gi + (o.weightDecay ?? 0) * (p[i] as number)
      sq = sq as number[]
      acc = acc as number[]
      sq[i] = rho * (sq[i] as number) + (1 - rho) * gg * gg
      const delta = (Math.sqrt((acc[i] as number) + eps) / Math.sqrt((sq[i] as number) + eps)) * gg
      acc[i] = rho * (acc[i] as number) + (1 - rho) * delta * delta
      return -delta
    })
  }
}

function refAdamax(o: { lr: number; weightDecay?: number }): Ref {
  let m: number[] | undefined
  let u: number[] | undefined
  return (g, p, step) => {
    m = m ?? g.map(() => 0)
    u = u ?? g.map(() => 0)
    return g.map((gi, i) => {
      const gg = gi + (o.weightDecay ?? 0) * (p[i] as number)
      m = m as number[]
      u = u as number[]
      m[i] = 0.9 * (m[i] as number) + 0.1 * gg
      u[i] = Math.max(0.999 * (u[i] as number), Math.abs(gg) + 1e-8)
      return (-o.lr * (m[i] as number)) / ((u[i] as number) * (1 - 0.9 ** (step + 1)))
    })
  }
}

const references: Record<string, () => Ref> = {
  adam: () => refAdam({ lr: 1e-2 }),
  'adam with weight decay': () => refAdam({ lr: 1e-2, weightDecay: 0.1, b1: 0.8, b2: 0.99, eps: 1e-6 }),
  'adam with amsgrad': () => refAdam({ lr: 1e-2, amsgrad: true }),
  amsgrad: () => refAdam({ lr: 5e-3, weightDecay: 0.01, amsgrad: true }),
  adamw: () => refAdam({ lr: 1e-2, decoupled: true }),
  'adamw with amsgrad': () => refAdam({ lr: 1e-2, amsgrad: true, weightDecay: 0.05, decoupled: true }),
  'adam on a schedule': () => refAdam({ lr: (t: number) => 0.05 / (1 + t) }),
  adamax: () => refAdamax({ lr: 2e-3, weightDecay: 0.05 }),
  rmsprop: () => refRmsprop({ lr: 1e-2 }),
  'centred rmsprop': () => refRmsprop({ lr: 1e-2, centered: true, decay: 0.9 }),
  'rmsprop with momentum and decay': () =>
    refRmsprop({ lr: 1e-2, centered: true, momentum: 0.9, weightDecay: 0.1, eps: 1e-6 }),
  adagrad: () => refAdagrad({ lr: 0.1 }),
  'adagrad with decay and accumulator': () =>
    refAdagrad({ lr: 0.1, lrDecay: 0.05, initialAccumulator: 0.1, weightDecay: 0.01 }),
  adadelta: () => refAdadelta({ weightDecay: 0.01 }),
  sgd: () => refSgd({ lr: 0.05 }),
  'sgd with momentum': () => refSgd({ lr: 0.05, momentum: 0.9 }),
  'sgd with dampened Nesterov momentum': () =>
    refSgd({ lr: 0.05, momentum: 0.9, dampening: 0.1, weightDecay: 0.01, nesterov: true }),
  'sgd with Nesterov momentum': () => refSgd({ lr: 0.05, momentum: 0.8, nesterov: true }),
}

// Twelve steps on gradients that follow the point: every update is the reference's, given the same gradient and parameters.
describe('each update is the formula of the optimiser, step after step', () => {
  for (const [name, reference] of Object.entries(references)) {
    it(name, () => {
      const opt = (makers[name] as () => GradientTransformation)()
      const ref = reference()
      let params = startParams()
      let state = opt.init(params)
      for (let step = 0; step < 12; step++) {
        const grads = gradientAt(params, step)
        const r = opt.update(grads, state, params)
        const got: number[] = []
        const g: number[] = []
        const p: number[] = []
        collect(r.updates, got)
        collect(grads, g)
        collect(params, p)
        const want = ref(g, p, step)
        expect(got.length).toBe(want.length)
        for (const [i, w] of want.entries()) expect(got[i] as number).toBeCloseTo(w, 11)
        state = r.state
        params = applyUpdates(params, r.updates) as Params
      }
    })
  }

  it('the first step of Adam moves every coordinate by the learning rate against the sign of its gradient', () => {
    const opt = adam({ learningRate: 0.01, eps: 1e-12 })
    const params = startParams()
    const grads = gradientAt(params, 0)
    const got: number[] = []
    const g: number[] = []
    collect(opt.update(grads, opt.init(params), params).updates, got)
    collect(grads, g)
    for (const [i, u] of got.entries()) expect(u).toBeCloseTo(-0.01 * Math.sign(g[i] as number), 8)
  })

  const plainNames = new Set([
    'adam',
    'adam on a schedule',
    'rmsprop',
    'centred rmsprop',
    'adagrad',
    'sgd',
    'sgd with momentum',
    'sgd with Nesterov momentum',
    'signum',
  ])
  it('every optimiser with a zero gradient and no weight decay leaves the parameters where they are', () => {
    const params = startParams()
    const zero = { w: zeros([3, 4]), b: zeros([5]) }
    for (const [name, make] of Object.entries(makers)) {
      if (!plainNames.has(name)) continue
      const opt = make()
      const got: number[] = []
      collect(opt.update(zero, opt.init(params), params).updates, got)
      for (const u of got) expect(Math.abs(u), name).toBeLessThan(1e-12)
    }
  })
})

// Two steps on a gradient that holds zeros of both signs, tiny and huge entries, a NaN and an infinity.
function edgeParams(): Params {
  return {
    w: tensor([0, -0, 1e-300, -1e-300, 1e300, 1, -1, 3e-9]),
    b: tensor([7, Number.NaN, Number.POSITIVE_INFINITY, 0.5]),
  }
}

// The same numbers with the sign of zero made plain: the kernels and the chain agree on every value, NaN and infinity included.
const plain = (xs: readonly number[]): number[] => xs.map((x) => x + 0)

// A traced value takes the chain of operations, a concrete one the kernels: both give the same numbers, step after step.
function tensorsOf(x: unknown, out: Value[] = []): Value[] {
  if (isValue(x)) out.push(x)
  else if (Array.isArray(x)) for (const e of x) tensorsOf(e, out)
  else if (x !== null && typeof x === 'object')
    for (const k of Object.keys(x).sort()) tensorsOf((x as Record<string, unknown>)[k], out)
  return out
}

// These read the value of a gradient (a norm that decides a branch), which a traced gradient does not give.
const needsConcrete = new Set(['adam after clipping', 'lamb'])

describe('inside a transformation the chain of operations gives the numbers of the kernels', () => {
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
        expect(plain(actual)).toEqual(plain(expected))
        state = r.state
        params = applyUpdates(params, r.updates) as Params
      }
    })
  }
})

describe('the kernels and the chain agree on gradients of zeros, tiny and huge numbers, a NaN and an infinity', () => {
  for (const [name, make] of Object.entries(makers)) {
    if (needsConcrete.has(name)) continue
    it(name, () => {
      const opt = make()
      const params = edgeParams()
      let state = opt.init(params)
      for (let step = 0; step < 2; step++) {
        const outside = opt.update(params, state, params)
        const inside = jvp(
          (g: Params) => {
            const q = opt.update(g, state, params)
            return [q.updates, tensorsOf(q.state)]
          },
          params,
          params,
        ).out
        const expected: number[] = []
        collect(outside.updates, expected)
        collect(tensorsOf(outside.state), expected)
        const actual: number[] = []
        collect(inside, actual)
        expect(plain(actual)).toEqual(plain(expected))
        state = outside.state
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
        expect(plain(toFlat(a[k]))).toEqual(plain(toFlat(b[k])))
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
