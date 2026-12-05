import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, hessian, jvp, taylorCoefficients, vmap } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import type { Backend } from '../backend.ts'
import { cpu } from '../cpu.ts'
import {
  add,
  cast,
  concat,
  fusedGruStep,
  fusedLstmStep,
  mul,
  reshape,
  sigmoid,
  sigmoidSlope,
  split,
  sub,
  sum,
  tanh,
  tanhSlope,
  tensor,
  toFlat,
  type Value,
} from '../index.ts'
import type { Tensor } from '../tensor.ts'

// The fused LSTM and GRU steps against the chains of public operations they replace (a sum of the two parts, a split, the logistic
// functions and tanh, the products and sums of the state update): the forward value and the first gradient are those chains to the
// bit, in the ordinary range and where tanh and the logistic function saturate, the derivative rules are checked at the second
// order, under vmap and in Taylor mode, and a backend without the kernels (and float32) takes the chain itself. The chain is the
// reference; the networks built from the steps are pinned in nn/functional/recurrent.pins.test.ts.

const n = (seed: number, shape: number[], scale = 1): Value => mul(normal(key(seed), shape), scale)
const bits = (v: Value): number[] => Array.from(toFlat(v))
const asTensors = (xs: readonly Value[]): [Tensor, Tensor, Tensor] => xs as unknown as [Tensor, Tensor, Tensor]

/** The chain of operations an LSTM step was made of (gate order input, forget, cell, output). */
function lstmChain(xi: Value, hp: Value, c: Value): readonly [Value, Value] {
  const [zi, zf, zg, zo] = split(add(xi, hp), 4, -1) as [Value, Value, Value, Value]
  const c2 = add(mul(sigmoid(zf), c), mul(sigmoid(zi), tanh(zg)))
  return [mul(sigmoid(zo), tanh(c2)), c2]
}

/** The chain of operations a GRU step was made of (gate order reset, update, new). */
function gruChain(xi: Value, hp: Value, h: Value): Value {
  const [xr, xz, xn] = split(xi, 3, -1) as [Value, Value, Value]
  const [hr, hz, hn] = split(hp, 3, -1) as [Value, Value, Value]
  const r = sigmoid(add(xr, hr))
  const z = sigmoid(add(xz, hz))
  const nn = tanh(add(xn, mul(r, hn)))
  return add(nn, mul(z, sub(h, nn)))
}

const HIDDEN = 5

interface Case {
  readonly name: string
  readonly lead: number[]
  /** The scale of the pre-activations: 6 reaches the saturated range of tanh and the logistic function (|z| beyond 8). */
  readonly scale: number
  /** The scale of the state. */
  readonly state: number
}

const CASES: Case[] = [
  { name: 'a batch', lead: [3], scale: 0.7, state: 1 },
  { name: 'a batch in the saturated range', lead: [3], scale: 6, state: 12 },
  { name: 'a vector', lead: [], scale: 0.7, state: 1 },
  { name: 'two leading axes', lead: [2, 3], scale: 2, state: 3 },
  { name: 'a single row', lead: [1], scale: 3, state: 9 },
]

/** The inputs of an LSTM step (`gates` = 4) or a GRU step (3) of a case. */
function inputs(c: Case, gates: number, seed: number): [Value, Value, Value] {
  return [
    n(seed, [...c.lead, gates * HIDDEN], c.scale),
    n(seed + 1, [...c.lead, gates * HIDDEN], c.scale),
    n(seed + 2, [...c.lead, HIDDEN], c.state),
  ]
}

type Use = 'both' | 'h' | 'c'
const USES: Use[] = ['both', 'h', 'c']

/** The loss of an LSTM step through `step`, from the state it returns (both, only the hidden state or only the cell state). */
const lstmLoss =
  (step: (xi: Value, hp: Value, c: Value) => readonly [Value, Value], use: Use, seed: number) =>
  (p: Value[]): Value => {
    const [h, c2] = step(p[0] as Value, p[1] as Value, p[2] as Value)
    const lh = sum(mul(h, n(seed, [...h.shape])))
    const lc = sum(mul(c2, n(seed + 1, [...c2.shape])))
    return use === 'both' ? add(lh, lc) : use === 'h' ? lh : lc
  }

const gruLoss =
  (step: (xi: Value, hp: Value, h: Value) => Value, seed: number) =>
  (p: Value[]): Value =>
    sum(mul(step(p[0] as Value, p[1] as Value, p[2] as Value), n(seed, [...(p[2] as Value).shape])))

/** A backend without the fused cell kernels: the steps then run as the chain. */
function bareBackend(): Backend {
  const { lstmStep: _a, lstmStepGrad: _b, gruStep: _c, gruStepGrad: _d, ...rest } = cpu
  return rest
}
const onBare = (v: Value, bare: Backend): Value => bare.wrap(v.dtype, v.shape, (v as unknown as { data: never }).data)

describe('the fused LSTM step', () => {
  for (const c of CASES) {
    it(`gives the chain's value to the bit: ${c.name}`, () => {
      const [xi, hp, cell] = inputs(c, 4, 1)
      const [h, c2] = fusedLstmStep(xi, hp, cell)
      const [hc, cc] = lstmChain(xi, hp, cell)
      expect(bits(h)).toEqual(bits(hc))
      expect(bits(c2)).toEqual(bits(cc))
      expect(h.shape).toEqual(hc.shape)
    })

    for (const use of USES) {
      it(`gives the chain's gradient with respect to the pre-activations and the state to the bit: ${c.name}, ${use}`, () => {
        const point = inputs(c, 4, 10)
        const fused = grad(lstmLoss(fusedLstmStep, use, 50))(point) as Value[]
        const chained = grad(lstmLoss(lstmChain, use, 50))(point) as Value[]
        fused.forEach((g, i) => {
          expect(bits(g)).toEqual(bits(chained[i] as Value))
        })
      })
    }
  }

  it('keeps the special values of the chain, forward and in the gradient: NaN, infinities, zeros of both signs, huge arguments', () => {
    const special = [
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      800,
      -800,
      -0,
      0,
      1e-300,
      9,
      -9,
      7.99,
      8.01,
    ]
    const xi = tensor([special])
    const hp = tensor([[...special].reverse()])
    const cell = tensor([[0.5, -0, 9]])
    const point = [xi, hp, cell] as Value[]
    const [h, c2] = fusedLstmStep(xi, hp, cell)
    const [hc, cc] = lstmChain(xi, hp, cell)
    expect(bits(h)).toEqual(bits(hc))
    expect(bits(c2)).toEqual(bits(cc))
    for (const use of USES) {
      const fused = grad(lstmLoss(fusedLstmStep, use, 60))(point) as Value[]
      const chained = grad(lstmLoss(lstmChain, use, 60))(point) as Value[]
      fused.forEach((g, i) => {
        expect(bits(g)).toEqual(bits(chained[i] as Value))
      })
    }
  })

  it("differentiates only what needs it: a gradient with respect to the state alone is the chain's", () => {
    const [xi, hp, cell] = inputs(CASES[1] as Case, 4, 20)
    const fused = grad((s: Value) => lstmLoss(fusedLstmStep, 'both', 70)([xi, hp, s]))(cell) as Value
    const chained = grad((s: Value) => lstmLoss(lstmChain, 'both', 70)([xi, hp, s]))(cell) as Value
    expect(bits(fused)).toEqual(bits(chained))
    const hidden = grad((s: Value) => lstmLoss(fusedLstmStep, 'both', 70)([xi, s, cell]))(hp) as Value
    const hiddenChain = grad((s: Value) => lstmLoss(lstmChain, 'both', 70)([xi, s, cell]))(hp) as Value
    expect(bits(hidden)).toEqual(bits(hiddenChain))
  })

  it('passes checkPrimitive to the second order and under vmap, for the hidden state and for the cell state', () => {
    const point = inputs({ name: '', lead: [2], scale: 0.8, state: 1 }, 4, 30)
    const hidden = (xi: Value, hp: Value, c: Value): Value => fusedLstmStep(xi, hp, c)[0]
    const cell = (xi: Value, hp: Value, c: Value): Value => fusedLstmStep(xi, hp, c)[1]
    expect(checkPrimitive(hidden, point, { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
    expect(checkPrimitive(cell, point, { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
  })

  it("has second derivatives, forward mode and Taylor series equal to the chain's", () => {
    const [xi, hp, cell] = inputs(CASES[3] as Case, 4, 40)
    const close = (a: Value, b: Value): void => {
      const x = bits(a)
      const y = bits(b)
      const scale = Math.max(1, ...y.map(Math.abs))
      expect(Math.max(...x.map((v, i) => Math.abs(v - (y[i] as number)))) / scale).toBeLessThan(1e-12)
    }
    const loss = (step: typeof lstmChain) => (s: Value) => lstmLoss(step, 'both', 80)([xi, s, cell])
    close(hessian(loss(fusedLstmStep))(hp) as Value, hessian(loss(lstmChain))(hp) as Value)
    const direction = n(41, [...hp.shape])
    const forward = (step: typeof lstmChain) => (s: Value) => concat([...step(xi, s, cell)], -1)
    close(jvp(forward(fusedLstmStep), hp, direction).tangent, jvp(forward(lstmChain), hp, direction).tangent)
    const series = taylorCoefficients(forward(fusedLstmStep), hp, direction, 3)
    const reference = taylorCoefficients(forward(lstmChain), hp, direction, 3)
    series.forEach((term, k) => {
      close(term, reference[k] as Value)
    })
  })

  it('works under vmap: the value and the per-example gradient equal a loop over the examples', () => {
    const [xi, hp, cell] = inputs({ name: '', lead: [4, 3], scale: 1.5, state: 2 }, 4, 90)
    const example = (v: Value, i: number): Value => reshape(split(v, 4, 0)[i] as Value, v.shape.slice(1))
    const step = (a: Value, b: Value, c: Value): Value => concat([...fusedLstmStep(a, b, c)], -1)
    const batched = vmap(step, [0, 0, 0])(xi, hp, cell)
    const looped = [0, 1, 2, 3].flatMap((i) => bits(step(example(xi, i), example(hp, i), example(cell, i))))
    expect(bits(batched)).toEqual(looped)
    const perExample = vmap(
      (a: Value, b: Value, c: Value) => grad(lstmLoss(fusedLstmStep, 'both', 95))([a, b, c]),
      [0, 0, 0],
    )
    const rows = perExample(xi, hp, cell) as unknown as Value[]
    const reference = [0, 1, 2, 3].map((i) =>
      grad(lstmLoss(fusedLstmStep, 'both', 95))([example(xi, i), example(hp, i), example(cell, i)]),
    ) as Value[][]
    rows.forEach((r, k) => {
      expect(bits(r)).toEqual(reference.flatMap((g) => bits(g[k] as Value)))
    })
  })

  it('takes the chain for float32 and for operands that differ in dtype, and for a backend without the kernel', () => {
    const [xi, hp, cell] = inputs(CASES[0] as Case, 4, 100)
    const to32 = [xi, hp, cell].map((v) => cast(v, 'float32')) as [Value, Value, Value]
    const [h32] = fusedLstmStep(...to32)
    expect(h32.dtype).toBe('float32')
    expect(bits(h32)).toEqual(bits(lstmChain(...to32)[0]))
    const mixed = fusedLstmStep(xi, to32[1], cell)
    expect(bits(mixed[0])).toEqual(bits(lstmChain(xi, to32[1], cell)[0]))
    const bare = bareBackend()
    const onChain = [xi, hp, cell].map((v) => onBare(v, bare)) as [Value, Value, Value]
    expect(bits(fusedLstmStep(...onChain)[0])).toEqual(bits(lstmChain(xi, hp, cell)[0]))
    for (const use of USES) {
      const fused = grad(lstmLoss(fusedLstmStep, use, 110))(onChain) as Value[]
      const chained = grad(lstmLoss(lstmChain, use, 110))([xi, hp, cell]) as Value[]
      fused.forEach((g, i) => {
        expect(bits(g)).toEqual(bits(chained[i] as Value))
      })
    }
  })

  it('has a CPU kernel that declines what it cannot take and returns the residuals of a gradient to follow', () => {
    const [xi, hp, cell] = inputs(CASES[0] as Case, 4, 120)
    const [a, b, s] = asTensors([xi, hp, cell])
    const plain = cpu.lstmStep?.(a, b, s, false)
    expect(plain?.length).toBe(2)
    const kept = cpu.lstmStep?.(a, b, s, true)
    expect(kept?.length).toBe(3)
    expect(kept?.[2]?.shape).toEqual([3, 5 * HIDDEN])
    expect(bits(kept?.[0] as Value)).toEqual(bits(plain?.[0] as Value))
    expect(bits(kept?.[1] as Value)).toEqual(bits(plain?.[1] as Value))
    const [a32, b32, s32] = asTensors([xi, hp, cell].map((v) => cast(v, 'float32')))
    expect(cpu.lstmStep?.(a32, b32, s32, false)).toBeUndefined()
    const wrongShape = n(121, [3, 4 * HIDDEN + 1]) as never
    expect(cpu.lstmStep?.(wrongShape, wrongShape, s, false)).toBeUndefined()
    const badResiduals = n(122, [3, HIDDEN]) as never
    expect(cpu.lstmStepGrad?.(a, b, s, s, undefined, badResiduals)).toBeUndefined()
    expect(cpu.lstmStepGrad?.(a, b, s, undefined, undefined, kept?.[2] as never)).toBeUndefined()
  })
})

describe('the fused GRU step', () => {
  for (const c of CASES) {
    it(`gives the chain's value to the bit: ${c.name}`, () => {
      const [xi, hp, h] = inputs(c, 3, 201)
      expect(bits(fusedGruStep(xi, hp, h))).toEqual(bits(gruChain(xi, hp, h)))
    })

    it(`gives the chain's gradient with respect to the pre-activations and the state to the bit: ${c.name}`, () => {
      const point = inputs(c, 3, 210)
      const fused = grad(gruLoss(fusedGruStep, 250))(point) as Value[]
      const chained = grad(gruLoss(gruChain, 250))(point) as Value[]
      fused.forEach((g, i) => {
        expect(bits(g)).toEqual(bits(chained[i] as Value))
      })
    })
  }

  it('keeps the special values of the chain, forward and in the gradient', () => {
    const special = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 800, -800, -0, 0, 1e-300, 9]
    const xi = tensor([special])
    const hp = tensor([[...special].reverse()])
    const h = tensor([[0.5, -0, 1e300]])
    expect(bits(fusedGruStep(xi, hp, h))).toEqual(bits(gruChain(xi, hp, h)))
    const fused = grad(gruLoss(fusedGruStep, 260))([xi, hp, h]) as Value[]
    const chained = grad(gruLoss(gruChain, 260))([xi, hp, h]) as Value[]
    fused.forEach((g, i) => {
      expect(bits(g)).toEqual(bits(chained[i] as Value))
    })
  })

  it('differentiates only what needs it', () => {
    const [xi, hp, h] = inputs(CASES[1] as Case, 3, 270)
    const fused = grad((s: Value) => gruLoss(fusedGruStep, 280)([xi, hp, s]))(h) as Value
    const chained = grad((s: Value) => gruLoss(gruChain, 280)([xi, hp, s]))(h) as Value
    expect(bits(fused)).toEqual(bits(chained))
    const input = grad((s: Value) => gruLoss(fusedGruStep, 280)([s, hp, h]))(xi) as Value
    const inputChain = grad((s: Value) => gruLoss(gruChain, 280)([s, hp, h]))(xi) as Value
    expect(bits(input)).toEqual(bits(inputChain))
  })

  it('passes checkPrimitive to the second order and under vmap', () => {
    const point = inputs({ name: '', lead: [2], scale: 0.8, state: 1 }, 3, 290)
    expect(checkPrimitive(fusedGruStep, point, { order: 2, rtol: 1e-5, atol: 1e-7 }).failures).toEqual([])
  })

  it("has second derivatives, forward mode and Taylor series equal to the chain's", () => {
    const [xi, hp, h] = inputs(CASES[3] as Case, 3, 300)
    const close = (a: Value, b: Value): void => {
      const x = bits(a)
      const y = bits(b)
      const scale = Math.max(1, ...y.map(Math.abs))
      expect(Math.max(...x.map((v, i) => Math.abs(v - (y[i] as number)))) / scale).toBeLessThan(1e-12)
    }
    const loss = (step: typeof gruChain) => (s: Value) => gruLoss(step, 310)([xi, s, h])
    close(hessian(loss(fusedGruStep))(hp) as Value, hessian(loss(gruChain))(hp) as Value)
    const direction = n(301, [...hp.shape])
    const forward = (step: typeof gruChain) => (s: Value) => step(xi, s, h)
    close(jvp(forward(fusedGruStep), hp, direction).tangent, jvp(forward(gruChain), hp, direction).tangent)
    const series = taylorCoefficients(forward(fusedGruStep), hp, direction, 3)
    const reference = taylorCoefficients(forward(gruChain), hp, direction, 3)
    series.forEach((term, k) => {
      close(term, reference[k] as Value)
    })
  })

  it('works under vmap: the value and the per-example gradient equal a loop over the examples', () => {
    const [xi, hp, h] = inputs({ name: '', lead: [4, 3], scale: 1.5, state: 2 }, 3, 320)
    const example = (v: Value, i: number): Value => reshape(split(v, 4, 0)[i] as Value, v.shape.slice(1))
    expect(bits(vmap(fusedGruStep, [0, 0, 0])(xi, hp, h))).toEqual(
      [0, 1, 2, 3].flatMap((i) => bits(fusedGruStep(example(xi, i), example(hp, i), example(h, i)))),
    )
    const perExample = vmap((a: Value, b: Value, c: Value) => grad(gruLoss(fusedGruStep, 330))([a, b, c]), [0, 0, 0])
    const rows = perExample(xi, hp, h) as unknown as Value[]
    const reference = [0, 1, 2, 3].map((i) =>
      grad(gruLoss(fusedGruStep, 330))([example(xi, i), example(hp, i), example(h, i)]),
    ) as Value[][]
    rows.forEach((r, k) => {
      expect(bits(r)).toEqual(reference.flatMap((g) => bits(g[k] as Value)))
    })
  })

  it('takes the chain for float32 and for a backend without the kernel', () => {
    const [xi, hp, h] = inputs(CASES[0] as Case, 3, 340)
    const to32 = [xi, hp, h].map((v) => cast(v, 'float32')) as [Value, Value, Value]
    const out = fusedGruStep(...to32)
    expect(out.dtype).toBe('float32')
    expect(bits(out)).toEqual(bits(gruChain(...to32)))
    const bare = bareBackend()
    const onChain = [xi, hp, h].map((v) => onBare(v, bare)) as [Value, Value, Value]
    expect(bits(fusedGruStep(...onChain))).toEqual(bits(gruChain(xi, hp, h)))
    const fused = grad(gruLoss(fusedGruStep, 350))(onChain) as Value[]
    const chained = grad(gruLoss(gruChain, 350))([xi, hp, h]) as Value[]
    fused.forEach((g, i) => {
      expect(bits(g)).toEqual(bits(chained[i] as Value))
    })
  })

  it('has a CPU kernel that declines what it cannot take and returns the residuals of a gradient to follow', () => {
    const [xi, hp, h] = inputs(CASES[0] as Case, 3, 360)
    const [a, b, s] = asTensors([xi, hp, h])
    expect(cpu.gruStep?.(a, b, s, false)?.length).toBe(1)
    const kept = cpu.gruStep?.(a, b, s, true)
    expect(kept?.length).toBe(2)
    expect(kept?.[1]?.shape).toEqual([3, 3 * HIDDEN])
    const [a32, b32, s32] = asTensors([xi, hp, h].map((v) => cast(v, 'float32')))
    expect(cpu.gruStep?.(a32, b32, s32, false)).toBeUndefined()
    const badResiduals = n(361, [3, HIDDEN]) as never
    expect(cpu.gruStepGrad?.(a, b, s, s, badResiduals)).toBeUndefined()
  })
})

describe('the slopes the fused gradients use', () => {
  const xs = [-40, -12, -8.5, -8, -7.99, -3, -0.5, -0, 0, 0.3, 2.5, 7.99, 8, 8.5, 12, 40, Number.NaN]
  const x = tensor(xs)

  it('sigmoidSlope is the gradient of sigmoid, to the bit', () => {
    expect(bits(sigmoidSlope(x))).toEqual(bits(grad((v: Value) => sum(sigmoid(v)))(x) as Value))
  })

  it('tanhSlope is the gradient of tanh given its value, to the bit, saturated entries included', () => {
    expect(bits(tanhSlope(x, tanh(x)))).toEqual(bits(grad((v: Value) => sum(tanh(v)))(x) as Value))
  })
})
