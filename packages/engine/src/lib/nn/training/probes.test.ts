import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { eigvalsh } from '../../numerics/linalg/index.ts'
import { sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  concat,
  div,
  matmul,
  mean,
  mul,
  ones,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { observedRun } from '../../trace/index.ts'
import { mlp } from '../module/containers.ts'
import { BatchNorm1d, Linear, Sequential, Tanh } from '../module/index.ts'
import { fit, fitAlgorithm, fitChannels } from './fit.ts'
import { gradientNoise, gradientNoiseLogger, rowLosses, rowLossLogger, sharpnessLogger } from './probes.ts'

const x = normal(key(0), [20, 3]) as Tensor
const y = add(matmul(x, tensor([[1], [-2], [0.5]])), mul(normal(key(1), [20, 1]), 0.3)) as Tensor
const data = xy(x, y)

/** The residuals of the linear model with these parameters, and the rows with a column of ones for the bias. */
function direct(weight: Value, bias: Value) {
  const z = concat([x, ones([20, 1])], 1)
  const w = concat([transpose(weight), reshape(bias, [1, 1])], 0)
  const residual = sub(matmul(z, w), y)
  // The gradient of one row's squared error is 2 r_i [x_i, 1].
  const gradients = mul(mul(residual, 2), z)
  const centre = mean(gradients, 0, true)
  return {
    losses: toFlat(square(residual)),
    variance: toFlat(mean(sum(square(sub(gradients, centre)), 1)))[0] as number,
    signal: toFlat(sum(square(centre)))[0] as number,
    sharpness: Math.max(...toFlat(eigvalsh(div(mul(matmul(transpose(z), z), 2), 20)))),
  }
}

const series = (run: { values: Tensor }): number[] => Array.from(toFlat(run.values))

describe('the probes of a training', () => {
  const options = {
    loss: mse,
    optimizer: sgd({ learningRate: 0.1 }),
    epochs: 4,
    callbacks: [rowLossLogger(), gradientNoiseLogger(), sharpnessLogger()] as const,
  }

  it('agree with the closed forms of linear least squares at the start and at the end', () => {
    const model = mlp([3, 1], { key: key(2) })
    const start = model.params['0'] as { weight: Value; bias: Value }
    const run = observedRun(
      fitAlgorithm(model, data, options),
      fitChannels(options),
      { rowLoss: true, 'gradNoise/variance': true, 'gradNoise/signal': true, sharpness: true },
      { maxSteps: 4 },
    )
    const end = (run.state.params['0'] ?? {}) as { weight: Value; bias: Value }
    const rows = run.observed.rowLoss.values as readonly Tensor[]
    expect(rows).toHaveLength(5)
    for (const [at, params] of [
      [0, start],
      [4, end],
    ] as const) {
      const truth = direct(params.weight, params.bias)
      for (const [i, v] of toFlat(rows[at] as Tensor).entries()) expect(v).toBeCloseTo(truth.losses[i] as number, 10)
      expect(series(run.observed['gradNoise/variance'])[at]).toBeCloseTo(truth.variance, 8)
      expect(series(run.observed['gradNoise/signal'])[at]).toBeCloseTo(truth.signal, 8)
      // The Hessian of least squares does not move with the parameters.
      expect(series(run.observed.sharpness)[at]).toBeCloseTo(truth.sharpness, 6)
    }
  })

  it('take what they need every few steps and at the last one, once', () => {
    const callbacks = [sharpnessLogger({ every: 3 })] as const
    const again = { ...options, callbacks }
    const run = observedRun(
      fitAlgorithm(mlp([3, 1], { key: key(2) }), data, again),
      fitChannels(again),
      { sharpness: true },
      { maxSteps: 4 },
    )
    expect(Array.from(run.observed.sharpness.steps.data)).toEqual([0, 3, 4])
  })

  it('change nothing in the training', () => {
    const plain = fit(mlp([3, 1], { key: key(2) }), data, { ...options, callbacks: [] })
    const watched = fit(mlp([3, 1], { key: key(2) }), data, options)
    expect(watched.losses).toEqual(plain.losses)
  })

  it('use the model in evaluation mode, with the statistics of the batch normalisation of that step', () => {
    const model = new Sequential(
      new Linear(3, 4, { key: key(3) }),
      new BatchNorm1d(4),
      new Tanh(),
      new Linear(4, 1, { key: key(4) }),
    )
    const callbacks = [rowLossLogger()] as const
    const again = { ...options, callbacks, epochs: 2 }
    const run = observedRun(fitAlgorithm(model, data, again), fitChannels(again), { rowLoss: true }, { maxSteps: 2 })
    const last = (run.observed.rowLoss.values as readonly Tensor[]).at(-1) as Tensor
    const predicted = model.apply(run.state.params, x, { train: false, buffers: run.state.buffers })
    const expected = toFlat(square(sub(predicted, y)))
    for (const [i, v] of toFlat(last).entries()) expect(v).toBeCloseTo(expected[i] as number, 10)
  })

  it('works on any loss over rows, without a training', () => {
    const loss = (params: Record<string, unknown>, rows: { x: unknown; y: unknown }) =>
      mse(matmul(rows.x as Value, params['w'] as Value), rows.y as Value)
    const w = { w: tensor([[1], [-2], [0.5]]) }
    const each = toFlat(rowLosses(loss as never, w, data))
    expect(each.reduce((a, b) => a + b, 0) / 20).toBeCloseTo(toFlat(loss(w, data) as Tensor)[0] as number, 12)
    // A sample spread over the data, or every row.
    expect(gradientNoise(loss as never, w, data).rows).toBe(20)
    expect(gradientNoise(loss as never, w, data, { rows: 5 }).rows).toBe(5)
  })
})
