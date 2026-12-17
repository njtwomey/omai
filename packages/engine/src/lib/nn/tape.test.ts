/**
 * What a run of `nn` leaves on its tape: why it ended, the runs a NaN stops, the activations and update sizes a
 * viewer can switch on, and the GPTQ loss against its own formula.
 */
import { describe, expect, it } from 'vitest'
import { xy } from '../data/index.ts'
import { mse } from '../losses/index.ts'
import { adam, sgd } from '../optim/index.ts'
import { key } from '../random/index.ts'
import {
  add,
  arange,
  cos,
  item,
  matmul,
  mean,
  mul,
  reshape,
  sin,
  stack,
  sub,
  sum,
  swapaxes,
  tensor,
} from '../tensor/index.ts'
import {
  type Algorithm,
  metricSeries,
  policies,
  recorder,
  runAlgorithm,
  type TraceEvent,
  validateAgainstSchema,
} from '../trace/index.ts'
import * as Nn from './index.ts'

const i = arange(16)
const x = stack([sin(mul(i, 0.7)), cos(mul(i, 1.3))], 1)
const rows = xy(x, reshape(sin(i), [16, 1]))
const net = (): Nn.Sequential =>
  new Nn.Sequential(new Nn.Linear(2, 4, { key: key(1) }), new Nn.ReLU(), new Nn.Linear(4, 1, { key: key(2) }))

const run = <S>(algorithm: Algorithm<S>, maxSteps = 40) => {
  const rec = recorder()
  runAlgorithm(algorithm, { maxSteps, tracer: rec, policy: policies.debug })
  const end = rec.events.find((e): e is Extract<TraceEvent, { type: 'end' }> => e.type === 'end')
  return { rec, end, problems: validateAgainstSchema(rec.events, algorithm.schema as never) }
}

describe('fit', () => {
  const fit = (callbacks: readonly Nn.Callback[], extra: Partial<Nn.FitOptions> = {}) =>
    Nn.fitAlgorithm(net(), rows, {
      loss: (p, t) => mse(p, t),
      optimizer: adam({ learningRate: 0.05 }),
      epochs: 2,
      batchSize: 8,
      callbacks,
      ...extra,
    })

  it('declares every name it writes, with the logging callbacks', () => {
    const { end, problems } = run(
      fit(
        [
          Nn.gradNormLogger(),
          Nn.paramNormLogger(),
          Nn.updateLogger(),
          Nn.learningRateMonitor(0.05),
          Nn.activationLogger({ norms: true, zeros: true }),
          Nn.valueLogger(),
        ],
        { clipNorm: 0.1, learningRate: 0.05, validation: { data: rows, metrics: { one: () => 1 } } },
      ),
    )
    expect(problems).toEqual([])
    expect(end?.reason).toBe('all 2 epochs done')
  })

  it('taps the output of every layer and counts the zeros of a ReLU', () => {
    const { rec } = run(fit([Nn.activationLogger({ zeros: true })]))
    const tensors = new Set(rec.events.flatMap((e) => (e.type === 'tensor' && e.role === 'activation' ? [e.name] : [])))
    expect([...tensors].filter((n) => n.startsWith('activations.')).sort()).toEqual([
      'activations.0.output',
      'activations.1.output',
      'activations.2.output',
    ])
    const dead = metricSeries(rec.run(), 'activation_zeros/1.output').values
    expect(dead).toHaveLength(4)
    expect(dead.every((v) => v >= 0 && v <= 1)).toBe(true)
  })

  it('logs the size of each update and whether it was clipped, at the step of its gradient', () => {
    const { rec } = run(fit([Nn.updateLogger(), Nn.gradNormLogger()], { clipNorm: 1e-3 }))
    const tape = rec.run()
    expect(metricSeries(tape, 'clipped').values).toEqual([1, 1, 1, 1])
    expect(metricSeries(tape, 'updateRatio/0.weight').values.every((v) => v > 0)).toBe(true)
    expect(metricSeries(tape, 'updateNorm/total').steps).toEqual(metricSeries(tape, 'gradNorm').steps)
    expect(metricSeries(tape, 'gradNorm/0.weight').steps).toEqual(metricSeries(tape, 'gradNorm').steps)
  })

  it('ends a stop by callback with the callback’s words', () => {
    const { end } = run(
      fit([Nn.earlyStopping({ monitor: 'loss', patience: 1 })], {
        optimizer: sgd({ learningRate: 0 }),
        batchSize: 16,
        epochs: 20,
      }),
    )
    expect(end?.status).toBe('stopped')
    expect(end?.reason).toBe('earlyStopping: loss did not improve for 1 epochs')
  })
})

describe('runs on values that are not numbers', () => {
  const nan = Number.NaN
  const lm = Nn.bigramLanguageModel(
    tensor([
      [nan, 1],
      [1, nan],
    ]),
  )

  it('end diverged, or are refused', () => {
    const weights = { w: reshape(sin(arange(8)), [2, 4]) }
    const q = mul(reshape(sin(arange(8)), [4, 2]), nan)
    const k = reshape(cos(arange(8)), [4, 2])
    const stored = tensor([[1, -1, 1, -1]])
    const bits = reshape(mul(arange(8), 0), [4, 2])
    const status = <S>(algorithm: Algorithm<S>) => run(algorithm).end?.status
    expect(status(Nn.decodingAlgorithm(lm, [0], { maxNewTokens: 3 }))).toBe('diverged')
    expect(status(Nn.beamSearchAlgorithm(lm, [0], { beamWidth: 2, maxNewTokens: 3 }))).toBe('diverged')
    expect(
      status(
        Nn.iterativeMagnitudePruningAlgorithm(weights, (p) => ({ w: mul(p['w'] as never, nan) }), {
          finalSparsity: 0.5,
        }),
      ),
    ).toBe('diverged')
    expect(status(Nn.ringAttentionAlgorithm(q, k, reshape(sin(arange(4)), [4, 1]), { devices: 4 }))).toBe('diverged')
    expect(status(Nn.blocks.contrastiveDivergenceAlgorithm(mul(bits, nan), { hidden: 2, steps: 3 }))).toBe('diverged')
    const memory = Nn.blocks.classicalMemory(mul(Nn.blocks.hopfieldWeights(stored), nan))
    expect(status(Nn.blocks.hopfieldRecallAlgorithm(memory, tensor([1, 1, 1, 1])))).toBe('diverged')
    expect(status(Nn.blocks.modernHopfieldAlgorithm(mul(stored, nan), tensor([1, 1, 1, 1])))).toBe('diverged')
    const smoothing = Nn.smoothingAlgorithm((v) => mul(matmul(v, tensor([[1, -1]])), nan), tensor([3]), { sigma: 1 })
    expect(() => runAlgorithm(smoothing, { maxSteps: 2 })).toThrow(/NaN/)
  })
})

describe('what a step records', () => {
  it('has Reptile’s step size for Reptile alone', () => {
    const task = () => {
      const u = reshape(arange(4), [4, 1])
      return { support: { x: u, y: mul(u, 2) }, query: { x: u, y: mul(u, 2) } }
    }
    const meta = (method: 'maml' | 'reptile') =>
      run(
        Nn.metaLearnAlgorithm({
          model: new Nn.Linear(1, 1, { key: key(3) }),
          sampleTask: task,
          iterations: 2,
          method,
        }),
      )
    for (const [method, length] of [
      ['maml', 0],
      ['reptile', 2],
    ] as const) {
      const { rec, problems } = meta(method)
      expect(problems).toEqual([])
      expect(metricSeries(rec.run(), 'meta/epsilon').values).toHaveLength(length)
    }
  })

  it('has the GPTQ loss of the whole weight after the last column', () => {
    const weight = reshape(sin(arange(12)), [3, 4])
    const inputs = reshape(cos(mul(arange(32), 0.9)), [8, 4])
    const { rec } = run(Nn.gptqAlgorithm(weight, inputs, { bits: 3 }))
    const losses = metricSeries(rec.run(), 'quant/loss').values
    const change = sub(weight, Nn.gptq(weight, inputs, { bits: 3 }).weight)
    // H = 2 X'X / n, and the damping of the diagonal is 0.01 of its mean (the default percDamp).
    const h = mul(matmul(swapaxes(inputs, 0, 1), inputs), 2 / 8)
    const diagonalMean = item(mean(mul(inputs, inputs))) * 2
    const whole = item(add(sum(mul(matmul(change, h), change)), mul(sum(mul(change, change)), 0.01 * diagonalMean)))
    expect(losses).toHaveLength(4)
    expect(losses[3]).toBeCloseTo(whole, 8)
  })
})
