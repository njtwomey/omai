import { describe, expect, it } from 'vitest'
import { cases } from '../../../testing/observables-nn-cases.ts'
import { endOf, failureOf } from '../../../testing/runs.ts'
import { jacrev, valueAndGrad } from '../../autodiff/index.ts'
import { sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  arange,
  div,
  expandDims,
  lessEqual,
  matmul,
  mean,
  mul,
  ones,
  pow,
  square,
  sub,
  tanh,
  tensor,
  toArray,
  toFlat,
  treeFlatten,
  type Value,
  where,
} from '../../tensor/index.ts'
import { metricSeries, recorder, runAlgorithm } from '../../trace/index.ts'
import type { Params } from '../module/module.ts'
import { GRU, LSTM, RNN } from '../module/recurrent.ts'
import {
  gradientByLag,
  lagProfile,
  recurrentStepper,
  truncatedBptt,
  truncatedBpttAlgorithm,
  truncatedBpttGradients,
  truncationStart,
} from './truncated-bptt.ts'

// h_s = a h_{s-1} + x_s, read through the loss weight_s h_s.
const stepper = (p: Params, x: Value, h: Value): { output: Value; state: Value } => {
  const s = add(mul(p['a'] as Value, h), x)
  return { output: s, state: s }
}
const weighted = (o: Value, w: Value): Value => mul(o, w)
const xs = [1, 2, 0.5, 1, -1, 2, 1, 0.5]
const ws = [1, -1, 2, 0.5, 1, 1, -2, 1]
const a = 0.5

/** The gradient of every update by forward sensitivities in plain numbers: d_s = h_{s-1} + a d_{s-1}, d_w = 0. */
function oracle(k1: number, k2: number): { end: number; grad: number }[] {
  const h = [0]
  for (const x of xs) h.push(a * (h[h.length - 1] as number) + x)
  const out: { end: number; grad: number }[] = []
  for (let previous = 0; previous < xs.length; previous += k1) {
    const u = Math.min(xs.length, previous + k1)
    const w = Math.max(0, u - k2)
    let d = 0
    let total = 0
    for (let s = w + 1; s <= u; s++) {
      d = (h[s - 1] as number) + a * d
      if (s > Math.max(previous, w)) total += (ws[s - 1] as number) * d
    }
    out.push({ end: u, grad: total / (u - previous) })
  }
  return out
}

describe('truncationStart', () => {
  it('starts the window at update - k2 + 1, the 1-based rule of BPTT(k1, k2)', () => {
    expect(truncationStart(7, 20, { k1: 5, k2: 8 })).toBe(3)
    expect(truncationStart(1, 20, { k1: 5, k2: 8 })).toBe(1)
    expect(truncationStart(20, 20, { k1: 5, k2: 8 })).toBe(13)
  })

  it('has the loss reach no state (t + 1) when it falls before its update window, k2 below k1', () => {
    expect(truncationStart(6, 20, { k1: 10, k2: 4 })).toBe(7)
    expect(truncationStart(7, 20, { k1: 10, k2: 4 })).toBe(7)
    expect(truncationStart(8, 20, { k1: 10, k2: 4 })).toBe(7)
  })

  it('shortens the last window to the length of the sequence and refuses non-positive lengths', () => {
    expect(truncationStart(12, 12, { k1: 5, k2: 5 })).toBe(8)
    expect(() => truncationStart(1, 5, { k1: 0, k2: 2 })).toThrow(/k1/)
    expect(() => truncationStart(1, 5, { k1: 2, k2: 1.5 })).toThrow(/k2/)
  })
})

describe('truncatedBpttGradients', () => {
  const run = (k1: number, k2: number) =>
    truncatedBpttGradients(stepper, { a: tensor(a) }, tensor(xs), tensor(ws), {
      truncate: { k1, k2 },
      loss: weighted,
      state0: tensor(0),
    })

  for (const [k1, k2] of [
    [8, 8],
    [2, 2],
    [2, 5],
    [4, 2],
    [3, 3],
    [3, 1],
    [1, 1],
    [1, 4],
  ] as const)
    it(`matches the forward-sensitivity gradient of every update for k1 = ${k1}, k2 = ${k2}`, () => {
      const got = run(k1, k2)
      const want = oracle(k1, k2)
      expect(got.map((u) => u.end)).toEqual(want.map((u) => u.end))
      for (const [i, u] of got.entries())
        expect(toFlat(u.grad['a'] as Value)[0]).toBeCloseTo((want[i] as { grad: number }).grad, 12)
    })

  it('gives each step its own gradient for k1 = k2 = 1: with the previous state held constant, dh_t/da = h_{t-1}', () => {
    const h = [0, 1, 2.5, 1.75]
    const updates = truncatedBpttGradients(stepper, { a: tensor(a) }, tensor([1, 2, 0.5]), tensor([1, 1, 1]), {
      truncate: { k1: 1, k2: 1 },
      loss: weighted,
      state0: tensor(0),
    })
    // h = [0, 1, 2.5, 1.75]: h_1 = 1, h_2 = 0.5 + 2 = 2.5, h_3 = 1.25 + 0.5 = 1.75.
    expect(updates.map((u) => toFlat(u.grad['a'] as Value)[0])).toEqual(h.slice(0, 3))
  })

  it('sends no gradient from a loss that falls before its update window when k2 is below k1', () => {
    const early = tensor([1, 1, 0, 0])
    const [u] = truncatedBpttGradients(stepper, { a: tensor(a) }, tensor([1, 2, 3, 4]), early, {
      truncate: { k1: 4, k2: 2 },
      loss: weighted,
      state0: tensor(0),
    })
    expect(toFlat((u as { grad: Params }).grad['a'] as Value)[0]).toBe(0)
    // The same sequence with k2 = 4 does reach them.
    const [full] = truncatedBpttGradients(stepper, { a: tensor(a) }, tensor([1, 2, 3, 4]), early, {
      truncate: { k1: 4, k2: 4 },
      loss: weighted,
      state0: tensor(0),
    })
    expect(Math.abs(toFlat((full as { grad: Params }).grad['a'] as Value)[0] as number)).toBeGreaterThan(0.1)
  })

  it('reports the window of each update and carries the exact state with fixed parameters', () => {
    const updates = run(2, 4)
    expect(updates.map((u) => [u.start, u.end])).toEqual([
      [1, 2],
      [1, 4],
      [3, 6],
      [5, 8],
    ])
    const h = [0]
    for (const x of xs) h.push(a * (h[h.length - 1] as number) + x)
    const last = updates[updates.length - 1]
    expect(toFlat(last?.states[last.states.length - 1] as Value)[0]).toBeCloseTo(h[8] as number, 12)
  })

  it('refuses inputs and targets of different lengths and a bad k', () => {
    const options = { truncate: { k1: 2, k2: 2 }, loss: weighted, state0: tensor(0) }
    expect(() => truncatedBpttGradients(stepper, { a: tensor(a) }, tensor(xs), tensor([1, 2]), options)).toThrow(
      /target rows/,
    )
    expect(() =>
      truncatedBpttGradients(stepper, { a: tensor(a) }, tensor(xs), tensor(ws), {
        ...options,
        truncate: { k1: 2, k2: 0 },
      }),
    ).toThrow(/k2/)
  })
})

describe('recurrent modules as steppers', () => {
  const inputs = normal(key(3), [5, 2, 2])
  const targets = normal(key(4), [5, 2, 3])
  const msePerStep = (o: Value, y: Value): Value => mean(square(sub(o, y)))

  for (const [name, make] of [
    ['RNN', () => new RNN(2, 3, { key: key(0) })],
    ['GRU', () => new GRU(2, 3, { key: key(0) })],
    ['LSTM', () => new LSTM(2, 3, { key: key(0) })],
  ] as const)
    it(`gives full BPTT (k1 = k2 = T) the gradient of the unrolled ${name}, and the exact final state when chunked`, () => {
      const module = make()
      const options = { truncate: { k1: 5, k2: 5 }, loss: msePerStep, state0: undefined }
      const [update] = truncatedBpttGradients(recurrentStepper(module), module.params, inputs, targets, options)
      const direct = valueAndGrad((p: Params) =>
        mean(square(sub(module.apply(p, { input: inputs }).output as Value, targets))),
      )(module.params).grad
      const [got, want] = [treeFlatten((update as { grad: Params }).grad).leaves, treeFlatten(direct).leaves]
      expect(got.length).toBe(want.length)
      for (const [i, g] of got.entries()) {
        const w = toFlat(want[i] as Value)
        for (const [j, v] of toFlat(g).entries()) expect(v).toBeCloseTo(w[j] as number, 10)
      }
      // Chunks of two steps carry the state: the last window ends in the state of the whole run.
      const chunks = truncatedBpttGradients(recurrentStepper(module), module.params, inputs, targets, {
        ...options,
        truncate: { k1: 2, k2: 2 },
      })
      const last = chunks[chunks.length - 1]
      const finalState = last?.states[last.states.length - 1]
      const whole = module.apply(module.params, { input: inputs })
      for (const [i, v] of toFlat((finalState as { h: Value }).h).entries())
        expect(v).toBeCloseTo(toFlat(whole.h)[i] as number, 12)
    })

  it('refuses a batch-first module', () => {
    expect(() => recurrentStepper(new GRU(2, 3, { batchFirst: true }))).toThrow(/sequence-first/)
  })
})

describe('truncatedBpttAlgorithm and truncatedBptt', () => {
  const T = 16
  const target = div(sub(1, pow(0.8, arange(1, T + 1))), 0.2)
  const unit = ones([T])
  const squared = (o: Value, y: Value): Value => square(sub(o, y))

  it('trains one parameter to the one that made the targets, with an update every k1 steps', () => {
    const fit = truncatedBptt(stepper, { a: tensor(0.2) }, unit, target, {
      truncate: { k1: 4, k2: 4 },
      loss: squared,
      state0: tensor(0),
      optimizer: sgd({ learningRate: 0.005 }),
      epochs: 40,
    })
    expect(fit.ends.slice(0, 4)).toEqual([4, 8, 12, 16])
    expect(fit.losses).toHaveLength(160)
    // The first update's loss by hand: states 1, 1.2, 1.24, 1.248 against 1, 1.8, 2.44, 2.952 at a = 0.2 and 0.8.
    expect(fit.losses[0]).toBeCloseTo((0 + 0.36 + 1.44 + 1.704 ** 2) / 4, 12)
    expect(toFlat(fit.params['a'] as Value)[0]).toBeCloseTo(0.8, 6)
    expect(fit.losses[fit.losses.length - 1] as number).toBeLessThan(1e-10)
  })

  it('logs the window of every update on the tape and stops after epochs passes', () => {
    const rec = recorder()
    const alg = truncatedBpttAlgorithm(stepper, { a: tensor(0.2) }, tensor(xs), tensor(ws), {
      truncate: { k1: 2, k2: 4 },
      loss: weighted,
      state0: tensor(0),
      epochs: 2,
    })
    const result = runAlgorithm(alg, { maxSteps: 100, key: key(0), tracer: rec })
    expect(result.steps).toBe(8)
    expect(metricSeries(rec.run(), 'bptt/windowStart').values).toEqual([1, 1, 3, 5, 1, 1, 3, 5])
    expect(metricSeries(rec.run(), 'bptt/windowEnd').values).toEqual([2, 4, 6, 8, 2, 4, 6, 8])
  })

  it('refuses a bad number of epochs', () => {
    expect(() =>
      truncatedBpttAlgorithm(stepper, { a: tensor(0.2) }, tensor(xs), tensor(ws), {
        truncate: { k1: 2, k2: 2 },
        loss: weighted,
        state0: tensor(0),
        epochs: 0,
      }),
    ).toThrow(/epochs/)
  })
})

describe('gradientByLag', () => {
  it('halves the signal at every step back for h_t = 0.5 h_{t-1} + x_t, and is NaN above the diagonal', () => {
    const cell = (x: Value, h: Value): Value => add(mul(h, 0.5), x)
    const table = toArray(gradientByLag(cell, tensor([1, 1, 1, 1]), tensor(0), () => tensor(1))) as number[][]
    for (const [t, row] of table.entries())
      for (const [k, v] of row.entries()) {
        if (k > t) expect(v).toBeNaN()
        else expect(v).toBeCloseTo(0.5 ** (t - k), 14)
      }
  })

  it('follows the tanh cell: the factor per step is (1 - h_k^2) w, from the states of the run', () => {
    const w = 1.3
    const cell = (x: Value, h: Value): Value => tanh(add(mul(h, w), x))
    const inputs = tensor([0.5, -0.3, 0.8, 0.1])
    const table = toArray(gradientByLag(cell, inputs, tensor(0.2), () => tensor(1))) as number[][]
    const h = [0.2]
    for (const x of [0.5, -0.3, 0.8, 0.1]) h.push(Math.tanh(w * (h[h.length - 1] as number) + x))
    for (let t = 0; t < 4; t++) {
      let product = 1
      for (let k = t; k >= 0; k--) {
        expect((table[t] as number[])[k]).toBeCloseTo(Math.abs(product), 12)
        product *= (1 - (h[k + 1] as number) ** 2) * w
      }
    }
  })

  it('agrees with the product of Jacobians from jacrev for a two-unit cell, and passes the loss the state', () => {
    const W = tensor([
      [0.6, -0.4],
      [0.3, 0.8],
    ])
    const cell = (x: Value, h: Value): Value => tanh(add(matmul(W, h), x))
    const inputs = tensor([
      [0.2, 0.1],
      [-0.4, 0.5],
      [0.3, 0.3],
    ])
    const r = tensor([0.6, 0.8])
    const table = toArray(gradientByLag(cell, inputs, tensor([0, 0]), () => r)) as number[][]
    // The Jacobian route: state by state with jacrev of the cell at the input row.
    const rows = toArray(inputs) as number[][]
    let h: Value = tensor([0, 0])
    const jacobians: Value[] = []
    for (const row of rows) {
      jacobians.push(jacrev((s: Value) => cell(tensor(row), s))(h))
      h = cell(tensor(row), h)
    }
    for (let t = 0; t < 3; t++) {
      let v: Value = r
      expect((table[t] as number[])[t]).toBeCloseTo(Math.hypot(...toFlat(v)), 12)
      for (let k = t - 1; k >= 0; k--) {
        v = matmul(v, jacobians[k + 1] as Value)
        expect((table[t] as number[])[k]).toBeCloseTo(Math.hypot(...toFlat(v)), 12)
      }
    }
    // The loss gradient may depend on the state: L = |h|^2 / 2 has gradient h, so the diagonal is the state's norm.
    const states = gradientByLag(cell, inputs, tensor([0, 0]), (_t, state) => state)
    const hFirst = toFlat(cell(tensor(rows[0] as number[]), tensor([0, 0])))
    expect((toArray(states) as number[][])[0]?.[0]).toBeCloseTo(Math.hypot(...hFirst), 12)
  })

  it('refuses an empty sequence', () => {
    expect(() =>
      gradientByLag(
        (_x, h) => h,
        tensor([]),
        tensor(0),
        () => tensor(1),
      ),
    ).toThrow(/at least one step/)
  })
})

describe('lagProfile', () => {
  const T = 12
  // A table of ones on and below the diagonal, NaN above.
  const flat = (): Value => where(lessEqual(expandDims(arange(0, T), 0), expandDims(arange(0, T), 1)), 1, Number.NaN)

  it('keeps everything for k1 = k2 = T: truncated equals full and the share kept is 1', () => {
    const p = lagProfile(flat(), { k1: T, k2: T })
    for (const v of toFlat(p.kept)) expect(v).toBe(1)
    for (const [i, v] of toFlat(p.truncated).entries()) expect(v).toBeCloseTo(toFlat(p.full)[i] as number, 14)
  })

  it('keeps only lag 0 for k1 = k2 = 1', () => {
    const p = lagProfile(flat(), { k1: 1, k2: 1 })
    expect(toFlat(p.kept)[0]).toBe(1)
    for (const v of toFlat(p.kept).slice(1)) expect(v).toBe(0)
  })

  it('keeps (T / k)(k - l) / (T - l) of the lag-l terms for chunks of k, and agrees with truncationStart for any k1, k2', () => {
    const chunks = toFlat(lagProfile(flat(), { k1: 4, k2: 4 }).kept)
    expect(chunks[0]).toBeCloseTo(1, 14)
    expect(chunks[1]).toBeCloseTo(9 / 11, 14)
    expect(chunks[3]).toBeCloseTo(3 / 9, 14)
    expect(chunks[4]).toBe(0)
    for (const [k1, k2] of [
      [5, 3],
      [3, 7],
      [4, 9],
    ] as const) {
      const kept = toFlat(lagProfile(flat(), { k1, k2 }).kept)
      for (let lag = 0; lag < T; lag++) {
        let count = 0
        for (let t = lag; t < T; t++) if (t - lag + 1 >= truncationStart(t + 1, T, { k1, k2 })) count++
        expect(kept[lag]).toBeCloseTo(count / (T - lag), 14)
      }
    }
  })

  it('averages the signal of the table by lag', () => {
    const norms = tensor([
      [1, Number.NaN, Number.NaN],
      [0.5, 1, Number.NaN],
      [0.25, 0.5, 1],
    ])
    const p = lagProfile(norms, { k1: 3, k2: 3 })
    expect(toFlat(p.full)).toEqual([1, 0.5, 0.25])
  })

  it('refuses a table that is not square', () => {
    expect(() => lagProfile(tensor([[1, 2, 3]]), { k1: 1, k2: 1 })).toThrow(/square/)
  })
})

describe('a loss that is not finite', () => {
  it('ends the run diverged at the update that made it', () => {
    const end = endOf(failureOf(cases, 'truncatedBpttAlgorithm'), 8)
    expect(end).toMatchObject({ status: 'diverged', steps: 1, reason: 'objective or state not finite' })
  })
})
