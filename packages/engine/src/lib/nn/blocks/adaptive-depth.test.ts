import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key } from '../../random/index.ts'
import { add, mean, mul, sigmoid, sum, tensor, toArray, toFlat, type Value } from '../../tensor/index.ts'
import { adaptiveHalting } from '../adaptive-halting.ts'
import { Lambda } from '../module/containers.ts'
import type { Params } from '../module/module.ts'
import { AdaptiveDepth } from './adaptive-depth.ts'
import { timestepEmbedding } from './generative.ts'
import { TransformerBlock } from './transformer.ts'

/** The halting unit set to h = sigmoid(w . state + b) by hand. */
const halting = (layer: AdaptiveDepth, weight: readonly number[], bias: number): Params => ({
  ...layer.params,
  halt: { weight: tensor([weight]), bias: tensor([bias]) },
})

const rows = (v: Value): number[][] => toArray(v) as number[][]

describe('AdaptiveDepth', () => {
  it('weights the states of a constant block by the halting: h = 0.5 gives s0 + 1.5 c in two steps', () => {
    const layer = new AdaptiveDepth(new Lambda((x) => add(x, tensor([1, 2]))), {
      dim: 2,
      maxSteps: 5,
      timestepEmbedding: false,
      timePenalty: 0.1,
      key: key(0),
    })
    const r = layer.apply(
      halting(layer, [0, 0], 0),
      tensor([
        [0, 10],
        [3, -1],
      ]),
    )
    // Step 1 halts with 0.5, step 2 reaches 1 and takes the remainder 0.5: 0.5 (s0 + c) + 0.5 (s0 + 2c).
    expect(rows(r.output)).toEqual([
      [1.5, 13],
      [4.5, 2],
    ])
    expect(toFlat(r.steps)).toEqual([2, 2])
    expect(toFlat(r.ponder)).toEqual([2.5, 2.5])
    expect(toFlat(r.loss)[0]).toBeCloseTo(0.25, 12)
    // Every position halted at step 2, so no third step was run.
    expect(r.weights.shape).toEqual([2, 2])
  })

  it('reads the step limit: h = 0.1 for ever uses all maxSteps and puts 0.8 on the last', () => {
    const layer = new AdaptiveDepth(new Lambda((x) => add(x, 1)), { dim: 1, maxSteps: 3, timestepEmbedding: false })
    const r = layer.apply(halting(layer, [0], Math.log(0.1 / 0.9)), tensor([[0]]))
    expect(toFlat(r.steps)).toEqual([3])
    expect(toFlat(r.weights).map((v) => Math.round(v * 1e9) / 1e9)).toEqual([0.1, 0.1, 0.8])
    expect(toFlat(r.output)[0]).toBeCloseTo(0.1 * 1 + 0.1 * 2 + 0.8 * 3, 12)
  })

  it('adds the embedding of the step before each application', () => {
    const layer = new AdaptiveDepth(new Lambda((x) => x), { dim: 4, maxSteps: 4, key: key(0) })
    const r = layer.apply(halting(layer, [0, 0, 0, 0], 0), tensor([[1, 2, 3, 4]]))
    const e0 = toFlat(timestepEmbedding([0], 4))
    const e1 = toFlat(timestepEmbedding([1], 4))
    // s1 = s0 + e0, s2 = s1 + e1, output = 0.5 s1 + 0.5 s2.
    toFlat(r.output).forEach((v, j) => {
      expect(v).toBeCloseTo(([1, 2, 3, 4][j] ?? 0) + (e0[j] as number) + 0.5 * (e1[j] as number), 12)
    })
  })

  it('stops each position at its own step and holds its state, as a plain loop of the definition does', () => {
    // A block that mixes positions, so a frozen state is seen by the others: x + 0.5 mean over positions + 0.4 on feature 0.
    const mix = (x: Value): Value => add(add(x, mul(mean(x, -2, true), 0.5)), tensor([0.4, 0]))
    const layer = new AdaptiveDepth(new Lambda(mix), { dim: 2, maxSteps: 6, epsilon: 0.01, timestepEmbedding: false })
    const w0 = 1.5
    const b = -2
    const x0 = [
      [-3, 0],
      [0, 0],
      [2, 0],
    ]
    const r = layer.apply(halting(layer, [w0, 0], b), tensor([x0]))

    // The same loop in numbers.
    const sig = (v: number): number => 1 / (1 + Math.exp(-v))
    let state = x0.map((row) => [...row])
    const cum = [0, 0, 0]
    const states: number[][][] = []
    const table: number[][] = [[], [], []]
    for (let t = 0; t < 6; t++) {
      const running = cum.map((c) => c < 0.99)
      if (t > 0 && !running.some(Boolean)) break
      const m = [0, 1].map((j) => state.reduce((s, row) => s + (row[j] as number), 0) / 3)
      const raw = state.map((row) => [
        (row[0] as number) + 0.5 * (m[0] as number) + 0.4,
        (row[1] as number) + 0.5 * (m[1] as number),
      ])
      raw.forEach((row, i) => {
        const h = sig(w0 * (row[0] as number) + b)
        table[i]?.push(h)
        if (running[i]) cum[i] = (cum[i] as number) + h
      })
      state = state.map((row, i) => (running[i] ? (raw[i] as number[]) : row))
      states.push(state.map((row) => [...row]))
    }
    const want = adaptiveHalting(tensor(table))
    const steps = toFlat(want.steps)
    // The positions halt at different steps, or the test would not tell frozen states from running ones.
    expect(new Set(steps).size).toBeGreaterThan(1)
    expect(toFlat(r.steps)).toEqual(steps)
    const weights = toFlat(want.weights)
    const columns = table[0]?.length ?? 0
    const expected = [0, 1, 2].map((i) =>
      [0, 1].map((j) =>
        states.reduce((s, st, t) => s + (weights[i * columns + t] as number) * ((st[i] as number[])[j] as number), 0),
      ),
    )
    const got = toArray(r.output) as number[][][]
    expected.forEach((row, i) => {
      row.forEach((v, j) => {
        expect((got[0] as number[][])[i]?.[j]).toBeCloseTo(v, 10)
      })
    })
    expect(toFlat(r.ponder)).toEqual(toFlat(want.ponder).map((v) => expect.closeTo(v, 12)))
  })

  it('has a ponder loss whose gradient with respect to the halting bias is the derivative of the step weights', () => {
    const layer = new AdaptiveDepth(new Lambda((x) => add(x, 0.3)), {
      dim: 1,
      maxSteps: 6,
      timestepEmbedding: false,
      timePenalty: 1,
    })
    const x = tensor([[0.2], [0.7]])
    // Loss as a function of the halting bias, with the halting weight 1 on the single feature.
    const loss = (bias: Value): Value => layer.apply({ ...layer.params, halt: { weight: tensor([[1]]), bias } }, x).loss
    const b0 = tensor([-0.5])
    const g = toFlat(grad(loss)(b0))[0] as number
    const h = 1e-6
    const fd =
      ((toFlat(loss(tensor([-0.5 + h])))[0] as number) - (toFlat(loss(tensor([-0.5 - h])))[0] as number)) / (2 * h)
    expect(g).toBeCloseTo(fd, 6)
    // A larger bias halts sooner, so the loss falls.
    expect(g).toBeLessThan(0)
  })

  it('wraps a transformer block, whose output is a record, and starts the halting unit at bias 1', () => {
    const block = new TransformerBlock(4, 2, { causal: false, key: key(1) })
    const layer = new AdaptiveDepth(block, { dim: 4, maxSteps: 3, key: key(2) })
    const r = layer.forward(
      tensor([
        [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
        ],
      ]),
    )
    expect(r.output.shape).toEqual([1, 3, 4])
    expect(r.steps.shape).toEqual([1, 3])
    expect(layer.parameterCount()).toBe(block.parameterCount() + 5)
    expect(toFlat((layer.params['halt'] as Params)['bias'] as Value)).toEqual([1])
    expect(toFlat(sum(sigmoid(tensor([1]))))[0]).toBeCloseTo(0.731, 3)
    expect(
      toFlat(
        layer.resetParameters(key(5)).params['halt']
          ? ((layer.params['halt'] as Params)['bias'] as Value)
          : tensor([0]),
      ),
    ).toEqual([1])
  })

  it('refuses a width or step limit that is not a positive integer', () => {
    expect(() => new AdaptiveDepth(new Lambda((x) => x), { dim: 0, maxSteps: 3 })).toThrow(/positive integers/)
    expect(() => new AdaptiveDepth(new Lambda((x) => x), { dim: 2, maxSteps: 0 })).toThrow(/positive integers/)
  })
})
