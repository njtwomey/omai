import { describe, expect, it } from 'vitest'
import { foldIn, key, normal } from '../../random/index.ts'
import { matmul, mean, mul, relu, square, tensor, transpose, type Value, zeros } from '../../tensor/index.ts'
import { type CoordinateCheckModel, coordinateCheck, mupScales, type Parameterisation } from './mup.ts'

const shapes = (n: number): { input: Value; hidden: Value; output: Value; bias: Value } => ({
  input: zeros([n, 8]),
  hidden: zeros([n, n]),
  output: zeros([4, n]),
  bias: zeros([n]),
})

describe('mupScales', () => {
  const base = shapes(16)
  const wide = shapes(64)

  it('gives muP with Adam: input as standard with rate 1, hidden and output at n0 / n, output std sqrt(1 / n0) n0 / n', () => {
    const { std, lr } = mupScales(wide, { baseShapes: base })
    expect(std.input).toBeCloseTo(Math.sqrt(1 / 8), 14)
    expect(lr.input).toBe(1)
    expect(std.hidden).toBeCloseTo(1 / 8, 14)
    expect(lr.hidden).toBe(0.25)
    expect(std.output).toBeCloseTo(Math.sqrt(1 / 16) * 0.25, 14)
    expect(lr.output).toBe(0.25)
    expect(std.bias).toBe(0)
    expect(lr.bias).toBe(1)
  })

  it('gives muP with SGD: input at n / n0, hidden 1, output n0 / n, a growing bias at n / n0', () => {
    const { std, lr } = mupScales(wide, { baseShapes: base, optimiser: 'sgd' })
    expect([lr.input, lr.hidden, lr.output, lr.bias]).toEqual([4, 1, 0.25, 4])
    expect(std.hidden).toBeCloseTo(1 / 8, 14)
    expect(std.output).toBeCloseTo(Math.sqrt(1 / 16) * 0.25, 14)
  })

  it('gives the standard parameterisation 1 / sqrt(fan-in) everywhere and a rate of 1, for either optimiser', () => {
    for (const optimiser of ['adam', 'sgd'] as const) {
      const { std, lr } = mupScales(wide, { baseShapes: base, optimiser, parameterisation: 'sp' })
      expect([std.input, std.hidden, std.output, std.bias]).toEqual([Math.sqrt(1 / 8), 1 / 8, 1 / 8, 0])
      expect([lr.input, lr.hidden, lr.output, lr.bias]).toEqual([1, 1, 1, 1])
    }
  })

  it('is the standard parameterisation at the base width, whichever optimiser', () => {
    for (const optimiser of ['adam', 'sgd'] as const) {
      const mup = mupScales(base, { baseShapes: base, optimiser })
      const sp = mupScales(base, { baseShapes: base, optimiser, parameterisation: 'sp' })
      expect(mup.std).toEqual(sp.std)
      expect(mup.lr).toEqual(sp.lr)
    }
  })

  it('takes the fan-in of a convolution kernel as its input channels times the window, and keeps the structure of the tree', () => {
    const params = { layers: [{ w: zeros([64, 3, 3, 3]) }, { w: zeros([64, 64, 3, 3]) }], head: zeros([10, 64]) }
    const baseline = { layers: [{ w: zeros([16, 3, 3, 3]) }, { w: zeros([16, 16, 3, 3]) }], head: zeros([10, 16]) }
    const { std, lr } = mupScales(params, { baseShapes: baseline })
    expect(std.layers[0]?.w).toBeCloseTo(Math.sqrt(1 / 27), 14)
    expect(lr.layers[0]?.w).toBe(1)
    expect(std.layers[1]?.w).toBeCloseTo(Math.sqrt(1 / (64 * 9)), 14)
    expect(lr.layers[1]?.w).toBe(0.25)
    expect(lr.head).toBe(0.25)
  })

  it('refuses a base of another structure or rank, and an unknown optimiser or parameterisation', () => {
    expect(() => mupScales(wide, { baseShapes: { input: base.input } })).toThrow(/structure/)
    expect(() => mupScales({ w: zeros([4, 4]) }, { baseShapes: { w: zeros([4]) } })).toThrow(/rank/)
    expect(() => mupScales(wide, { baseShapes: base, optimiser: 'lion' as never })).toThrow(/optimiser/)
    expect(() => mupScales(wide, { baseShapes: base, parameterisation: 'ntk' as never })).toThrow(/parameterisation/)
  })
})

describe('coordinateCheck', () => {
  const linear = (lr?: { w: number }) => (): CoordinateCheckModel<{ w: Value }> => ({
    params: { w: tensor([[1]]) },
    forward: (p, x) => ({ output: matmul(x, transpose(p.w)) }),
    ...(lr === undefined ? {} : { lr }),
  })
  const data = { x: tensor([[1], [2]]), y: tensor([[0], [0]]) }

  it('measures the change of the output by hand: one SGD step on w x against 0 moves w from 1 to 0.5', () => {
    // mse = mean((w x)^2) = 2.5 w^2, gradient 5 w, step 0.1: w = 0.5, the output moves by x (0.5 - 1) = [-0.5, -1].
    const out = coordinateCheck(linear(), [3, 9], { steps: 1, learningRate: 0.1, optimiser: 'sgd', data })
    expect(out.output).toHaveLength(2)
    for (const v of out.output) expect(v).toBeCloseTo(Math.sqrt((0.25 + 1) / 2), 12)
  })

  it('applies the learning-rate multipliers of the model: half the rate moves w to 0.75', () => {
    const out = coordinateCheck(linear({ w: 0.5 }), [3], {
      steps: 1,
      learningRate: 0.1,
      optimiser: 'sgd',
      data,
    })
    expect(out.output[0]).toBeCloseTo(Math.sqrt((0.0625 + 0.25) / 2), 12)
  })

  it('moves nothing in zero steps and reports every named activation', () => {
    const named = (): CoordinateCheckModel<{ w: Value }> => ({
      params: { w: tensor([[1]]) },
      forward: (p, x) => ({ output: matmul(x, transpose(p.w)), hidden: mul(x, p.w) }),
    })
    const still = coordinateCheck(named, [2, 4], { steps: 0, learningRate: 0.1, data })
    expect(Object.keys(still).sort()).toEqual(['hidden', 'output'])
    expect(Object.values(still)).toEqual([
      [0, 0],
      [0, 0],
    ])
  })

  it('follows a custom loss: twice the default doubles the gradient, so one step of 0.1 takes w from 1 to 0', () => {
    const doubled = (a: { output: Value }): Value => mul(mean(square(a.output)), 2)
    const out = coordinateCheck(linear(), [3], {
      steps: 1,
      learningRate: 0.1,
      optimiser: 'sgd',
      data,
      loss: doubled,
    })
    // The output moves by x (0 - 1) = [-1, -2].
    expect(out.output[0]).toBeCloseTo(Math.sqrt((1 + 4) / 2), 12)
  })

  const mlp = (parameterisation: Parameterisation, optimiser: 'adam' | 'sgd') => (n: number) => {
    const s = mupScales(shapes(n), { baseShapes: shapes(8), optimiser, parameterisation })
    const params = {
      input: mul(normal(foldIn(key(1), 1), [n, 8]), s.std.input),
      hidden: mul(normal(foldIn(key(1), 2), [n, n]), s.std.hidden),
      output: mul(normal(foldIn(key(1), 3), [4, n]), s.std.output),
    }
    return {
      params,
      lr: { input: s.lr.input, hidden: s.lr.hidden, output: s.lr.output },
      forward: (q: typeof params, x: Value) => {
        const h1 = relu(matmul(x, transpose(q.input)))
        const h2 = relu(matmul(h1, transpose(q.hidden)))
        return { input: h1, hidden: h2, output: matmul(h2, transpose(q.output)) }
      },
    }
  }
  const widths = [8, 32, 128, 512]
  const batch = { x: normal(key(7), [32, 8]), y: normal(key(8), [32, 4]) }
  const spread = (v: readonly number[] | undefined): number => Math.max(...(v ?? [])) / Math.min(...(v ?? []))

  it('shows muP with Adam keeping every layer moving by one order at every width, where SP grows by more than 5 times', () => {
    const run = (p: Parameterisation): Record<string, number[]> =>
      coordinateCheck(mlp(p, 'adam'), widths, { steps: 3, learningRate: 0.02, optimiser: 'adam', data: batch })
    const sp = run('sp')
    const mup = run('mup')
    for (const layer of ['input', 'hidden', 'output']) expect(spread(mup[layer])).toBeLessThan(1.5)
    for (const layer of ['hidden', 'output']) expect(spread(sp[layer])).toBeGreaterThan(5)
  })

  it('shows the same with SGD', () => {
    const run = (p: Parameterisation): Record<string, number[]> =>
      coordinateCheck(mlp(p, 'sgd'), widths, { steps: 3, learningRate: 0.2, optimiser: 'sgd', data: batch })
    const sp = run('sp')
    const mup = run('mup')
    for (const layer of ['input', 'hidden', 'output']) expect(spread(mup[layer])).toBeLessThan(2.2)
    for (const layer of ['hidden', 'output']) expect(spread(sp[layer])).toBeGreaterThan(5)
  })

  it('refuses no widths, a bad number of steps and an unknown optimiser', () => {
    const base = { steps: 1, learningRate: 0.1, data }
    expect(() => coordinateCheck(linear(), [], base)).toThrow(/width/)
    expect(() => coordinateCheck(linear(), [2], { ...base, steps: -1 })).toThrow(/steps/)
    expect(() => coordinateCheck(linear(), [2], { ...base, optimiser: 'lion' as never })).toThrow(/optimiser/)
  })
})
