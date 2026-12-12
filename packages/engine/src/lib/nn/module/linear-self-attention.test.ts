import { describe, expect, it } from 'vitest'
import { gradCheck, valueAndGrad } from '../../autodiff/index.ts'
import { linearRegressionPrompts, promptGradientDescent } from '../../datasets/index.ts'
import { adam, applyUpdates, chain, clipByGlobalNorm } from '../../optim/index.ts'
import { key } from '../../random/index.ts'
import { item, mean, square, sub, tensor, toFlat, type Value } from '../../tensor/index.ts'
import {
  LinearSelfAttention,
  linearSelfAttentionStack,
  lsaGradientDescent,
  queryReadout,
} from './linear-self-attention.ts'
import type { Params } from './module.ts'

const arr = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 12): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}

describe('LinearSelfAttention', () => {
  // The formula z_j <- z_j + (1/n) sum_h P_h sum_i z_i (z_i . Q_h z_j), written out with loops.
  const apply = (m: readonly (readonly number[])[], v: readonly number[]): number[] =>
    m.map((row) => row.reduce((s, a, c) => s + a * (v[c] ?? 0), 0))
  const inner = (a: readonly number[], b: readonly number[]): number => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)
  const reference = (z: number[][], P: number[][][], Q: number[][][], queries: number): number[][] => {
    const n = z.length - queries
    return z.map((zj) => {
      const out = [...zj]
      for (const [h, Ph] of P.entries()) {
        for (const zi of z.slice(0, n)) {
          const score = inner(zi, apply(Q[h] ?? [], zj))
          for (const [r, v] of apply(Ph, zi).entries()) out[r] = (out[r] ?? 0) + (score / n) * v
        }
      }
      return out
    })
  }

  it('matches the written-out formula for one head and for two heads, on a batch of two prompts', () => {
    for (const heads of [1, 2]) {
      const layer = new LinearSelfAttention(3, { heads, key: key(heads), scale: 0.7 })
      const x = [
        [
          [1, 2, -1],
          [0.5, -0.3, 2],
          [1.5, 0.2, 0.1],
          [-1, 1, 0],
        ],
        [
          [0, 1, 1],
          [2, 2, -2],
          [0.3, 0.1, 0.9],
          [1, 0, -1],
        ],
      ]
      const out = layer.forward(x)
      const P = arr(layer.params['P'])
      const Q = arr(layer.params['Q'])
      const unpack = (m: ArrayLike<number>): number[][][] =>
        Array.from({ length: heads }, (_, h) =>
          Array.from({ length: 3 }, (_, a) => Array.from({ length: 3 }, (_, b) => m[(h * 3 + a) * 3 + b] ?? 0)),
        )
      x.forEach((prompt, b) => {
        const expected = reference(prompt, unpack(P), unpack(Q), 1).flat()
        const got = arr(out).slice(b * 12, (b + 1) * 12)
        close(got, expected)
      })
    }
  })

  it('does not attend to the query tokens: changing the query does not change the context tokens', () => {
    const layer = new LinearSelfAttention(2, { key: key(1), scale: 1 })
    const a = layer.forward([
      [
        [1, 2],
        [0, 1],
        [3, 0],
      ],
    ])
    const b = layer.forward([
      [
        [1, 2],
        [0, 1],
        [-5, 9],
      ],
    ])
    expect(arr(a).slice(0, 4)).toEqual(arr(b).slice(0, 4))
    expect(arr(a).slice(4)).not.toEqual(arr(b).slice(4))
  })

  it('is invariant to the order of the context tokens (the query row is unchanged)', () => {
    const layer = new LinearSelfAttention(2, { key: key(2), scale: 1 })
    const a = arr(
      layer.forward([
        [
          [1, 2],
          [0, 1],
          [3, 5],
          [1, 1],
        ],
      ]),
    )
    const b = arr(
      layer.forward([
        [
          [3, 5],
          [1, 2],
          [0, 1],
          [1, 1],
        ],
      ]),
    )
    expect(a.slice(6)).toEqual(b.slice(6))
  })

  it('with queries = 0 attends to every token', () => {
    const layer = new LinearSelfAttention(2, { queries: 0, key: key(3), scale: 1 })
    const x = [
      [
        [1, 2],
        [0, 1],
        [3, 5],
      ],
    ]
    const expected = reference(
      x[0] as number[][],
      [
        Array.from({ length: 2 }, (_, a) =>
          Array.from({ length: 2 }, (_, b) => arr(layer.params['P'])[a * 2 + b] ?? 0),
        ),
      ],
      [
        Array.from({ length: 2 }, (_, a) =>
          Array.from({ length: 2 }, (_, b) => arr(layer.params['Q'])[a * 2 + b] ?? 0),
        ),
      ],
      0,
    ).flat()
    close(arr(layer.forward(x)), expected)
  })

  it('has a gradient that matches finite differences in its input and counts 2 h d^2 parameters', () => {
    const layer = new LinearSelfAttention(2, { heads: 2, key: key(4), scale: 0.5 })
    expect(layer.parameterCount()).toBe(2 * 2 * 4)
    const x = tensor([
      [
        [1, 2],
        [0.5, -1],
        [2, 1],
      ],
    ])
    expect(gradCheck((v: Value) => mean(square(layer.apply(layer.params, v))), x, { vmap: false }).passed).toBe(true)
  })

  it('rejects a prompt with no context token', () => {
    expect(() => new LinearSelfAttention(2).forward([[[1, 2]]])).toThrow(/at least one context token/)
  })
})

describe('lsaGradientDescent: the constructed layers are gradient descent on the prompt', () => {
  it('reproduce L steps of gradient descent from w = 0 exactly (the prediction is minus the readout)', () => {
    const prompts = linearRegressionPrompts({ d: 3, n: 8, batch: 5, sigma: 0.3, key: key(11) })
    for (const layers of [1, 2, 4]) {
      const stack = linearSelfAttentionStack(4, layers)
      const out = stack.apply(lsaGradientDescent(3, { layers, rate: 0.3 }), prompts.tokens)
      const gd = promptGradientDescent(prompts.tokens, { rate: 0.3, steps: layers })
      const lsa = arr(queryReadout(out)).map((v) => -v)
      close(lsa, arr(gd), 10)
    }
  })

  it('also hold for context tokens: their target slots become the residuals y_i - w . x_i', () => {
    const prompts = linearRegressionPrompts({ d: 2, n: 6, batch: 1, key: key(12) })
    const out = arr(linearSelfAttentionStack(3, 1).apply(lsaGradientDescent(2, { rate: 0.5 }), prompts.tokens))
    const x = arr(prompts.x)
    const y = arr(prompts.y)
    const w = [0, 1].map(
      (c) => (0.5 / 6) * [0, 1, 2, 3, 4, 5].reduce((s, i) => s + (y[i] ?? 0) * (x[i * 2 + c] ?? 0), 0),
    )
    for (let i = 0; i < 6; i++)
      expect(out[i * 3 + 2]).toBeCloseTo(
        (y[i] ?? 0) - (w[0] ?? 0) * (x[i * 2] ?? 0) - (w[1] ?? 0) * (x[i * 2 + 1] ?? 0),
        12,
      )
  })
})

describe('training a layer on random prompts', () => {
  it('learns to predict much better than the zero predictor from random weights, in 150 clipped Adam steps', () => {
    const stack = linearSelfAttentionStack(3, 1, { key: key(5) })
    let params = stack.params as Params
    const opt = chain(clipByGlobalNorm(1), adam({ learningRate: 0.02 }))
    let state = opt.init(params)
    const lossOf = (p: Params, k: number, batch: number): Value => {
      const prompts = linearRegressionPrompts({ d: 2, n: 8, batch, sigma: 0.1, key: key(100 + k) })
      return mean(square(sub(queryReadout(stack.apply(p, prompts.tokens)), prompts.targets)))
    }
    for (let s = 0; s < 150; s++) {
      const { grad } = valueAndGrad((p: Params) => lossOf(p, s, 32))(params)
      const u = opt.update(grad, state, params)
      state = u.state
      params = applyUpdates(params, u.updates) as Params
    }
    const test = linearRegressionPrompts({ d: 2, n: 8, batch: 400, sigma: 0.1, key: key(999) })
    const zero = item(mean(square(test.targets)))
    const trained = item(mean(square(sub(queryReadout(stack.apply(params, test.tokens)), test.targets))))
    // The zero predictor's error is the variance of w . x, 2, plus the noise; the trained layer is far below it.
    expect(zero).toBeGreaterThan(1.5)
    expect(trained).toBeLessThan(0.6 * zero)
  })
})
