import { describe, expect, it } from 'vitest'
import { eigvals } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import {
  arange,
  concat,
  full,
  matmul,
  mul,
  norm,
  reshape,
  sin,
  sliceAxis,
  sub,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { esnFit, esnGenerate, esnPredict, reservoir, reservoirStates } from './reservoir.ts'

const radiusOf = (w: Value): number => {
  const { re, im } = eigvals(w)
  const imag = toFlat(im)
  return Math.max(...toFlat(re).map((a, i) => Math.hypot(a, imag[i] ?? 0)))
}
const maxAbsDiff = (a: Value, b: Value): number => Math.max(...toFlat(sub(a, b)).map(Math.abs))

describe('reservoir', () => {
  it('has the requested spectral radius, whatever the size and the density', () => {
    for (const rho of [0.5, 0.9, 1.3])
      expect(radiusOf(reservoir({ units: 12, spectralRadius: rho }, key(0)).w)).toBeCloseTo(rho, 9)
    expect(radiusOf(reservoir({ units: 40, spectralRadius: 0.8, density: 0.25 }, key(1)).w)).toBeCloseTo(0.8, 9)
  })

  it('keeps about the share density of the recurrent weights, and none of them zeroed by chance when dense', () => {
    const sparse = toFlat(reservoir({ units: 40, spectralRadius: 0.8, density: 0.25 }, key(1)).w)
    const share = sparse.filter((v) => v !== 0).length / sparse.length
    expect(share).toBeGreaterThan(0.2)
    expect(share).toBeLessThan(0.3)
    expect(toFlat(reservoir({ units: 10, spectralRadius: 0.8 }, key(1)).w).every((v) => v !== 0)).toBe(true)
  })

  it('draws input weights uniform in [-1, 1] on the bias and every channel', () => {
    const res = reservoir({ units: 30, spectralRadius: 0.9, inputSize: 3 }, key(2))
    expect(res.win.shape).toEqual([30, 4])
    for (const v of toFlat(res.win)) expect(Math.abs(v)).toBeLessThanOrEqual(1)
    expect(Math.max(...toFlat(res.win))).toBeGreaterThan(0.8)
    expect(Math.min(...toFlat(res.win))).toBeLessThan(-0.8)
  })

  it('is a function of the key alone, and a spectral radius of 0 gives a zero matrix', () => {
    const [a, b, c] = [key(0), key(0), key(1)].map((k) => reservoir({ units: 5, spectralRadius: 0.9 }, k))
    expect(maxAbsDiff((a as { w: Value }).w, (b as { w: Value }).w)).toBe(0)
    expect(maxAbsDiff((a as { w: Value }).w, (c as { w: Value }).w)).toBeGreaterThan(0.1)
    expect(toFlat(reservoir({ units: 4, spectralRadius: 0 }, key(0)).w).every((v) => v === 0)).toBe(true)
  })

  it('refuses units, spectral radius, leak, density, input scale and channels out of range', () => {
    const bad =
      (o: object): (() => unknown) =>
      () =>
        reservoir({ units: 4, spectralRadius: 0.9, ...o }, key(0))
    expect(() => reservoir({ units: 0, spectralRadius: 0.9 }, key(0))).toThrow(/units/)
    expect(bad({ spectralRadius: -1 })).toThrow(/spectralRadius/)
    expect(bad({ leak: 0 })).toThrow(/leak/)
    expect(bad({ leak: 1.5 })).toThrow(/leak/)
    expect(bad({ density: 0 })).toThrow(/density/)
    expect(bad({ inputScale: 0 })).toThrow(/inputScale/)
    expect(bad({ inputSize: 0 })).toThrow(/inputSize/)
  })
})

describe('reservoirStates', () => {
  const res = reservoir({ units: 3, spectralRadius: 0.8, leak: 0.4, inputScale: 0.7, bias: 0.5 }, key(5))
  const u = [0.3, -0.5, 0.8, 0.1]

  it('is the leaky tanh update x = (1 - a) x + a tanh(s W_in [b, u] + W x), step by step in plain numbers', () => {
    const w = toArray(res.w) as number[][]
    const win = toArray(res.win) as number[][]
    let x = [0, 0, 0]
    const want: number[][] = []
    for (const input of u) {
      x = x.map((xi, i) => {
        const [biasWeight = 0, inputWeight = 0] = win[i] as number[]
        const drive = 0.7 * (biasWeight * 0.5 + inputWeight * input)
        const recurrent = (w[i] as number[]).reduce((s, wij, j) => s + wij * (x[j] as number), 0)
        return 0.6 * xi + 0.4 * Math.tanh(drive + recurrent)
      })
      want.push(x)
    }
    const got = reservoirStates(res, tensor(u))
    expect(got.shape).toEqual([4, 3])
    expect(maxAbsDiff(got, tensor(want))).toBeLessThan(1e-12)
  })

  it('takes inputs as [T] or [T, 1] alike, and continues from a given state as the whole run does', () => {
    const a = reservoirStates(res, tensor(u))
    const b = reservoirStates(res, reshape(tensor(u), [4, 1]))
    expect(maxAbsDiff(a, b)).toBe(0)
    const rest = reservoirStates(res, tensor(u.slice(2)), reshape(sliceAxis(a, 0, 1, 2), [3]))
    expect(maxAbsDiff(rest, sliceAxis(a, 0, 2, 4))).toBeLessThan(1e-14)
  })

  it('stays at zero without input and bias, and forgets the initial state (the echo state property) below radius 1', () => {
    const quiet = reservoir({ units: 4, spectralRadius: 0.9, bias: 0 }, key(0))
    for (const v of toFlat(reservoirStates(quiet, zeros([5])))) expect(v).toBe(0)
    const calm = reservoir({ units: 20, spectralRadius: 0.5 }, key(0))
    const inputs = normal(key(1), [40, 1])
    const a = reservoirStates(calm, inputs, normal(key(2), [20]))
    const b = reservoirStates(calm, inputs)
    const gap = (t: number): number =>
      toFlat(norm(sub(sliceAxis(a, 0, t, t + 1), sliceAxis(b, 0, t, t + 1))))[0] as number
    expect(gap(0)).toBeGreaterThan(0.1)
    expect(gap(39)).toBeLessThan(1e-10)
  })

  it('refuses inputs of another number of channels and a state of the wrong size', () => {
    expect(() => reservoirStates(res, zeros([4, 2]))).toThrow(/inputs must be/)
    expect(() => reservoirStates(res, zeros([4]), zeros([5]))).toThrow(/x0/)
  })
})

describe('esnFit', () => {
  const res = reservoir({ units: 6, spectralRadius: 0.5 }, key(0))
  const u = normal(key(1), [80, 1])
  const states = reservoirStates(res, u)
  // A target that is exactly linear in the features [1, u, x]: 0.5 + 2 u - 3 x_2.
  const y = sub(mul(u, 2), sub(mul(sliceAxis(states, 1, 2, 3), 3), 0.5))

  it('recovers the weights of a target that is linear in the features [1, u, x]', () => {
    const model = esnFit(res, u, y, { washout: 5, ridge: 1e-10 })
    expect(model.weights.shape).toEqual([8, 1])
    const want = [0.5, 2, 0, 0, -3, 0, 0, 0]
    for (const [i, v] of toFlat(model.weights).entries()) expect(v).toBeCloseTo(want[i] as number, 6)
  })

  it("satisfies the ridge normal equations (Z'Z + ridge I) W = Z'Y on the rows after the washout", () => {
    const model = esnFit(res, u, normal(key(3), [80, 2]), { washout: 10, ridge: 0.3 })
    const target = normal(key(3), [80, 2])
    const z = concat([full([70, 1], 1), sliceAxis(u, 0, 10, 80), sliceAxis(states, 0, 10, 80)], 1)
    const lhs = matmul(matmul(transpose(z), z), model.weights)
    const penalty = mul(model.weights, 0.3)
    const rhs = matmul(transpose(z), sliceAxis(target, 0, 10, 80))
    expect(maxAbsDiff(sub(lhs, rhs), mul(penalty, -1))).toBeLessThan(1e-9)
    expect(model.weights.shape).toEqual([8, 2])
    expect(model.outputSize).toBe(2)
  })

  it('ignores the targets of the washout rows, and shrinks the weights as the penalty grows', () => {
    const base = esnFit(res, u, y, { washout: 5, ridge: 0.01 })
    const corrupted = concat([full([5, 1], 1000), sliceAxis(y, 0, 5, 80)], 0)
    expect(maxAbsDiff(base.weights, esnFit(res, u, corrupted, { washout: 5, ridge: 0.01 }).weights)).toBeLessThan(1e-12)
    const sizes = [1e-6, 1e-2, 1, 100].map(
      (ridge) => toFlat(norm(esnFit(res, u, y, { washout: 5, ridge }).weights))[0] as number,
    )
    for (let i = 1; i < sizes.length; i++) expect(sizes[i] as number).toBeLessThan(sizes[i - 1] as number)
  })

  it('fits each output column as it would be fitted alone', () => {
    const both = concat([y, mul(y, -2)], 1)
    const model = esnFit(res, u, both, { washout: 5, ridge: 0.1 })
    const first = esnFit(res, u, y, { washout: 5, ridge: 0.1 })
    expect(maxAbsDiff(sliceAxis(model.weights, 1, 0, 1), first.weights)).toBeLessThan(1e-12)
    expect(maxAbsDiff(sliceAxis(model.weights, 1, 1, 2), mul(first.weights, -2))).toBeLessThan(1e-12)
  })

  it('keeps the state after the last input and the last target for a continuation', () => {
    const model = esnFit(res, u, y, { washout: 5 })
    expect(maxAbsDiff(model.state, reshape(sliceAxis(states, 0, 79, 80), [6]))).toBeLessThan(1e-14)
    expect(toFlat(model.last)[0]).toBe(toFlat(y)[79])
  })

  it('refuses targets of another length, a washout that leaves no rows, and a negative penalty', () => {
    expect(() => esnFit(res, u, zeros([10, 1]))).toThrow(/targets/)
    expect(() => esnFit(res, u, y, { washout: 80 })).toThrow(/washout/)
    expect(() => esnFit(res, u, y, { ridge: -1 })).toThrow(/ridge/)
  })
})

describe('esnPredict and esnGenerate', () => {
  const series = sin(mul(arange(0, 321), 0.3))
  const r = reservoir({ units: 30, spectralRadius: 0.9, inputScale: 0.5 }, key(0))
  const model = esnFit(r, sliceAxis(series, 0, 0, 250), sliceAxis(series, 0, 1, 251), { washout: 30, ridge: 1e-6 })
  const truth = sliceAxis(series, 0, 251, 271)
  const rmse = (a: Value, b: Value): number =>
    Math.sqrt(toFlat(sub(a, reshape(b, a.shape))).reduce((s, v) => s + v * v, 0) / toFlat(a).length)

  it('forecasts a sine wave one step ahead: teacher forced and free running 20 steps, to 1e-3', () => {
    const fitted = esnPredict(model, sliceAxis(series, 0, 0, 250))
    expect(rmse(sliceAxis(fitted, 0, 30, 250), sliceAxis(series, 0, 31, 251))).toBeLessThan(1e-3)
    expect(rmse(esnGenerate(model, 20, { teacher: truth }), truth)).toBeLessThan(1e-3)
    expect(rmse(esnGenerate(model, 20), truth)).toBeLessThan(1e-3)
  })

  it('teacher forced equals the readout over the reservoir driven by the last target then the teacher', () => {
    const teacher = sliceAxis(series, 0, 251, 258)
    const inputs = concat([reshape(model.last, [1, 1]), reshape(sliceAxis(teacher, 0, 0, 6), [6, 1])], 0)
    const states = reservoirStates(r, inputs, model.state)
    const want = matmul(concat([full([7, 1], 1), inputs, states], 1), model.weights)
    expect(maxAbsDiff(esnGenerate(model, 7, { teacher }), want)).toBeLessThan(1e-12)
  })

  it('free running is teacher forcing with its own outputs as the teacher', () => {
    const free = esnGenerate(model, 12)
    expect(free.shape).toEqual([12, 1])
    expect(maxAbsDiff(free, esnGenerate(model, 12, { teacher: free }))).toBeLessThan(1e-12)
  })

  it('refuses no steps, a short teacher, and free running when outputs are not the inputs', () => {
    expect(() => esnGenerate(model, 0)).toThrow(/steps/)
    expect(() => esnGenerate(model, 10, { teacher: zeros([3]) })).toThrow(/teacher/)
    const two = esnFit(
      r,
      sliceAxis(series, 0, 0, 100),
      concat([reshape(sliceAxis(series, 0, 1, 101), [100, 1]), full([100, 1], 0)], 1),
      {
        washout: 10,
      },
    )
    expect(() => esnGenerate(two, 5)).toThrow(/free running/)
  })
})
