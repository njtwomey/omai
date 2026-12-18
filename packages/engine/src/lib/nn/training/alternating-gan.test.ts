import { describe, expect, it } from 'vitest'
import { modeCoverage } from '../../metrics/index.ts'
import { adam, sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  cast,
  expandDims,
  full,
  item,
  min,
  mul,
  ones,
  reshape,
  softmax,
  square,
  sub,
  sum,
  tensor,
  toArray,
  treeLeaves,
  type Value,
} from '../../tensor/index.ts'
import { metricSeries, policies, recorder, runAlgorithm, tensorSeries } from '../../trace/index.ts'
import { mlp } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Params } from '../module/module.ts'
import { type GanOptions, ganAlgorithm } from './alternating.ts'

const still = sgd({ learningRate: 0 })

/** A bias-free linear map with the given `[out, in]` weights. */
const linearWith = (rows: number[][], bias?: number[]): Linear =>
  new Linear(rows[0]?.length ?? 0, rows.length, { bias: bias !== undefined }).setParams({
    weight: tensor(rows),
    ...(bias === undefined ? {} : { bias: tensor(bias) }),
  })

const labels = (n: number, c: number): Value => cast(full([n], c), 'int32')

describe('ganAlgorithm: R1, R2 and lazy regularisation', () => {
  // The discriminator is the linear map x -> 3 x_0 + 4 x_1 (input gradient (3, 4), squared norm 25) and the generator
  // outputs 0, so with the Wasserstein objective the adversarial loss is E D(0) - E D(real) = -3 for the real point (1, 0).
  const make = (extra: Partial<GanOptions>): GanOptions => ({
    generator: linearWith([
      [0, 0],
      [0, 0],
    ]),
    discriminator: linearWith([[3, 4]]),
    generatorOptimizer: still,
    discriminatorOptimizer: still,
    noiseDim: 2,
    sampleReal: (n: number) => mul(ones([n, 1]), tensor([[1, 0]])),
    batchSize: 4,
    rounds: 1,
    objective: 'wasserstein',
    nCritic: 1,
    gradientPenalty: 0,
    ...extra,
  })
  const discriminatorLoss = (extra: Partial<GanOptions>, rounds = 1): number =>
    runAlgorithm(ganAlgorithm(make({ rounds, ...extra })), { maxSteps: rounds, seed: 0 }).state.losses[
      'discriminator'
    ] as number

  it('without a penalty the discriminator loss is the adversarial one', () => {
    expect(discriminatorLoss({})).toBeCloseTo(-3, 12)
  })

  it('R1 adds (gamma / 2) |grad D|^2 on the real samples: gamma 2 and |grad D|^2 25 give 25', () => {
    expect(discriminatorLoss({ r1: 2 })).toBeCloseTo(-3 + 25, 12)
  })

  it('R2 adds the same on the generated samples, and the two add', () => {
    expect(discriminatorLoss({ r2: 2 })).toBeCloseTo(-3 + 25, 12)
    expect(discriminatorLoss({ r1: 2, r2: 4 })).toBeCloseTo(-3 + 25 + 50, 12)
  })

  it('lazy regularisation applies the penalty only on every k-th update, with k times the weight', () => {
    expect(discriminatorLoss({ r1: 2, regulariseEvery: 4 }, 1)).toBeCloseTo(-3, 12)
    expect(discriminatorLoss({ r1: 2, regulariseEvery: 4 }, 3)).toBeCloseTo(-3, 12)
    expect(discriminatorLoss({ r1: 2, regulariseEvery: 4 }, 4)).toBeCloseTo(-3 + 100, 12)
  })

  it('logs the penalties on the tape, and only the ones that are switched on', () => {
    const rec = recorder()
    runAlgorithm(ganAlgorithm(make({ r1: 2, rounds: 2 })), { maxSteps: 2, seed: 0, tracer: rec })
    expect(metricSeries(rec.run(), 'gan/r1').values).toEqual([25, 25])
    expect(metricSeries(rec.run(), 'gan/r2').values).toEqual([])
    expect(metricSeries(rec.run(), 'gan/penalty').values).toEqual([])
  })

  it('combines with the WGAN-GP penalty: the gradient penalty of a linear critic with slope 5 is 10 (5 - 1)^2', () => {
    expect(discriminatorLoss({ gradientPenalty: 10, r1: 2 })).toBeCloseTo(-3 + 160 + 25, 10)
  })

  it('keeps an unconditional run as it was: a pinned trajectory of the Wasserstein critic with its penalty', () => {
    const alg = ganAlgorithm({
      generator: mlp([2, 8, 2], { key: key(0) }),
      discriminator: mlp([2, 8, 1], { key: key(1) }),
      generatorOptimizer: adam({ learningRate: 1e-2 }),
      discriminatorOptimizer: adam({ learningRate: 1e-2 }),
      noiseDim: 2,
      sampleReal: (n, k) => normal(k, [n, 2]),
      batchSize: 16,
      rounds: 4,
      nCritic: 2,
    })
    const rec = recorder()
    const { state } = runAlgorithm(alg, { maxSteps: 4, key: key(5), tracer: rec })
    const total = (p: Params): number => treeLeaves(p).reduce((a, l) => a + item(sum(l as Value)), 0)
    expect(total(state.params['generator'] as Params)).toBeCloseTo(0.7069193179935883, 8)
    expect(total(state.params['discriminator'] as Params)).toBeCloseTo(-3.77181849160082, 8)
    expect(metricSeries(rec.run(), 'gan/wasserstein').values.at(-1)).toBeCloseTo(-0.27278282390633857, 8)
    expect(metricSeries(rec.run(), 'gan/penalty').values.at(-1)).toBeCloseTo(2.4803410510960076, 8)
  })
})

describe('ganAlgorithm: conditional', () => {
  // Three classes. Real samples are (1, 2) with class 1; the generator outputs the constant (1, 1) whatever its input,
  // and the generated samples are labelled 2 (sampleLabels), so the label is what separates them in the loss.
  const classes = 3
  const generator = (): Linear =>
    linearWith(
      [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
      ],
      [1, 1],
    )
  const sampleReal = (n: number): { x: Value; y: Value } => ({
    x: mul(ones([n, 1]), tensor([[1, 2]])),
    y: labels(n, 1),
  })
  const make = (extra: Partial<GanOptions>): GanOptions => ({
    generator: generator(),
    discriminator: linearWith([[0.5, 2, 7, -3, 4]]),
    generatorOptimizer: still,
    discriminatorOptimizer: still,
    noiseDim: 2,
    sampleReal,
    batchSize: 4,
    rounds: 1,
    objective: 'wasserstein',
    nCritic: 1,
    gradientPenalty: 0,
    classes,
    sampleLabels: (n) => labels(n, 2),
    ...extra,
  })
  const losses = (extra: Partial<GanOptions>): Readonly<Record<string, number>> =>
    runAlgorithm(ganAlgorithm(make(extra)), { maxSteps: 1, seed: 0 }).state.losses

  it('concatenation: the discriminator sees [x, onehot(label)], the real label with real samples, the drawn one with generated ones', () => {
    // D(x, c) = 0.5 x_0 + 2 x_1 + (7, -3, 4)[c]. Real (1, 2), class 1: 0.5 + 4 - 3 = 1.5. Generated (1, 1), class 2: 0.5 + 2 + 4 = 6.5.
    const l = losses({})
    expect(l['discriminator']).toBeCloseTo(6.5 - 1.5, 12)
    expect(l['generator']).toBeCloseTo(-6.5, 12)
  })

  it('by default generated samples carry the labels of the real batch', () => {
    // Generated (1, 1) with class 1: 0.5 + 2 - 3 = -0.5.
    const { sampleLabels: _drop, ...rest } = make({})
    const l = runAlgorithm(ganAlgorithm(rest), { maxSteps: 1, seed: 0 }).state.losses
    expect(l['discriminator']).toBeCloseTo(-0.5 - 1.5, 12)
  })

  it('projection: the logit is output 0 plus the output of the label, out[1 + y]', () => {
    // Outputs (x_0, x_1, 2 x_0, 3 x_1): real (1, 2) class 1: 1 + 2 = 3. Generated (1, 1) class 2: 1 + 3 = 4.
    const l = losses({
      discriminator: linearWith([
        [1, 0],
        [0, 1],
        [2, 0],
        [0, 3],
      ]),
      conditioning: 'projection',
    })
    expect(l['discriminator']).toBeCloseTo(4 - 3, 12)
    expect(l['generator']).toBeCloseTo(-4, 12)
  })

  it('auxiliary classifier: the cross-entropy of the class head on real and generated samples joins both losses', () => {
    // Logit x_0; class logits (0, 0, x_0). Real (1, 2) class 1: CE = log(2 + e). Generated (1, 1) class 2: log(2 + e) - 1.
    const ce = Math.log(2 + Math.E)
    const l = losses({
      discriminator: linearWith([
        [1, 0],
        [0, 0],
        [0, 0],
        [1, 0],
      ]),
      conditioning: 'auxiliary',
    })
    // The adversarial parts cancel (x_0 = 1 for both).
    expect(l['discriminator']).toBeCloseTo(2 * ce - 1, 12)
    expect(l['generator']).toBeCloseTo(-1 + ce - 1, 12)
  })

  it('generates from the noise and the one-hot label: row i of the samples track has class i mod classes', () => {
    // The generator copies the one-hot part of its input: weight [0 | I].
    const copy = linearWith([
      [0, 0, 1, 0, 0],
      [0, 0, 0, 1, 0],
      [0, 0, 0, 0, 1],
    ])
    const rec = recorder()
    const policy = {
      ...policies.minimal,
      metrics: true,
      tensors: true,
      roles: ['output' as const],
      detail: 'full' as const,
    }
    runAlgorithm(
      ganAlgorithm(
        make({
          generator: copy,
          sampleReal: (n: number) => ({ x: mul(ones([n, 1]), tensor([[1, 2, 3]])), y: labels(n, 1) }),
          discriminator: linearWith([[0, 0, 0, 0, 0, 0]]),
          sampleCount: 6,
          evalBatch: 6,
        }),
      ),
      {
        maxSteps: 1,
        seed: 0,
        tracer: rec,
        policy,
      },
    )
    const samples = tensorSeries(rec.run(), 'gan/samples')[0]
    expect(samples?.shape).toEqual([6, 3])
    expect(samples?.values).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1])
  })

  it('asks sampleReal for labels when classes is set', () => {
    const bad = make({ sampleReal: (n) => ones([n, 2]) })
    expect(() => runAlgorithm(ganAlgorithm(bad), { maxSteps: 1, seed: 0 })).toThrow(/sampleReal must return/)
  })

  it('trains a conditional GAN: both players update and the losses stay finite', () => {
    const alg = ganAlgorithm({
      generator: mlp([2 + classes, 8, 2], { key: key(0) }),
      discriminator: mlp([2 + classes, 8, 1], { key: key(1) }),
      generatorOptimizer: adam({ learningRate: 0.01 }),
      discriminatorOptimizer: adam({ learningRate: 0.01 }),
      noiseDim: 2,
      sampleReal: (n, k) => ({ x: normal(k, [n, 2]), y: cast(mul(ones([n]), 2), 'int32') }),
      batchSize: 8,
      rounds: 3,
      classes,
      objective: 'non-saturating',
      r1: 1,
    })
    const { state } = runAlgorithm(alg, { maxSteps: 3, seed: 0 })
    expect(state.updates).toEqual({ discriminator: 3, generator: 3 })
    expect(Number.isFinite(state.losses['discriminator'])).toBe(true)
    expect(Number.isFinite(state.losses['generator'])).toBe(true)
    expect(toArray(full([1], 0))).toEqual([0])
  })
})

describe('ganAlgorithm: mode coverage', () => {
  // A density that is high within one unit of (-2, 0) or (2, 0), with the mode of the nearer one.
  const centres = tensor([
    [-2, 0],
    [2, 0],
  ])
  const squared = (x: Value): Value => sum(square(sub(expandDims(x, 1), centres)), 2)
  const truth = {
    logProb: (x: Value): Value => mul(min(squared(x), 1), -0.5),
    posterior: (x: Value): Value => softmax(mul(squared(x), -1), 1),
  }
  const reference = normal(key(3), [64, 2])
  const options: GanOptions = {
    generator: mlp([2, 8, 2], { key: key(0) }),
    discriminator: mlp([2, 8, 1], { key: key(1) }),
    generatorOptimizer: adam({ learningRate: 0.05 }),
    discriminatorOptimizer: adam({ learningRate: 0.05 }),
    noiseDim: 2,
    sampleReal: (n, k) => add(normal(k, [n, 2]), 1),
    batchSize: 16,
    rounds: 4,
    objective: 'non-saturating',
    sampleCount: 32,
  }

  it('logs what modeCoverage gives on the samples it logs, round by round', () => {
    const trace = recorder()
    const data = add(mul(reference, 0.3), tensor([2, 0]))
    const coverage = { truth, reference: data, quantile: 0.05 }
    runAlgorithm(ganAlgorithm({ ...options, coverage }), {
      maxSteps: 4,
      seed: 0,
      tracer: trace,
      policy: policies.teaching,
    })
    const samples = tensorSeries(trace.run(), 'gan/samples')
    const counts = tensorSeries(trace.run(), 'gan/modeCounts')
    const hit = metricSeries(trace.run(), 'gan/modesHit').values
    const quality = metricSeries(trace.run(), 'gan/highQuality').values
    expect(samples).toHaveLength(4)
    samples.forEach((s, i) => {
      const want = modeCoverage(reshape(tensor(Array.from(s.values ?? [])), [32, 2]), truth, data, coverage)
      expect(hit[i]).toBe(want.hit)
      expect(quality[i]).toBe(want.precision)
      expect(Array.from(counts[i]?.values ?? [])).toEqual(want.counts)
    })
  })

  it('does not measure it unless asked', () => {
    const run = ganAlgorithm(options)
    expect(Object.keys(run.schema?.metrics ?? {}).filter((n) => /mode|Quality/.test(n))).toEqual([])
    expect(Object.keys(run.schema?.tensors ?? {})).not.toContain('gan/modeCounts')
  })
})
