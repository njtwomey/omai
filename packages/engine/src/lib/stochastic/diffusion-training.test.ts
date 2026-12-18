import { describe, expect, it } from 'vitest'
import { adam } from '../optim/index.ts'
import { foldIn, key, randint } from '../random/index.ts'
import { linspace, take, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { policies, recorder, runAlgorithm, untimed } from '../trace/index.ts'
import * as D from './index.ts'

const schedule = D.linearSchedule()
const modes = [
  [-1.5, -1.5],
  [1.5, -1.5],
  [-1.5, 1.5],
  [1.5, 1.5],
]
const truth = D.gaussianMixtureTruth({ means: modes, stds: 0.25 })

/** Train an epsilon network on the mixture and return it with its final parameters and the loss history. */
function train(
  steps: number,
  seed: number,
): { network: D.ScoreNetwork; params: ReturnType<typeof networkParams>; losses: number[] } {
  const network = D.scoreNetwork({ dim: 2, hidden: [64, 64], key: key(seed) })
  const trainer = D.diffusionTrainer({
    schedule,
    data: truth.sample(key(100), 1500).x,
    network,
    optimizer: adam({ learningRate: 3e-3 }),
    batchSize: 128,
    steps,
  })
  const losses: number[] = []
  let state = trainer.init(key(seed))
  for (let i = 0; i < steps; i++) {
    state = trainer.step(state, {
      t: i,
      key: key(i),
      run: undefined as never,
      log: (path: string, value: unknown) => {
        if (path === 'diffusion/loss') losses.push(value as number)
      },
      wants: () => true,
      emit: () => undefined,
      taps: undefined as never,
      span: untimed,
    })
  }
  return { network, params: networkParams(state), losses }
}
const networkParams = (state: { params: unknown }): D.ScoreNetwork['module']['params'] =>
  state.params as D.ScoreNetwork['module']['params']

describe('training a diffusion network on a toy mixture', () => {
  it('learns it: the loss falls, and samples land on the modes of the data', () => {
    const { network, params, losses } = train(700, 1)
    const head = losses.slice(0, 50).reduce((a, v) => a + v, 0) / 50
    const tail = losses.slice(-50).reduce((a, v) => a + v, 0) / 50
    expect(tail).toBeLessThan(head * 0.7)
    const quality = (model: D.DiffusionModel): { near: number; counts: number[] } => {
      const { x } = D.sampleDiffusion({ schedule, model, shape: [500, 2], steps: 40, method: 'ddim' }, key(5))
      const counts = [0, 0, 0, 0]
      let near = 0
      const rows = toArray(x) as number[][]
      for (const r of rows) {
        const d = modes.map((c) => Math.hypot((r[0] ?? 0) - (c[0] ?? 0), (r[1] ?? 0) - (c[1] ?? 0)))
        const k = d.indexOf(Math.min(...d))
        counts[k] = (counts[k] ?? 0) + 1
        if ((d[k] ?? 9) < 1) near += 1
      }
      return { near: near / rows.length, counts: counts.map((c) => c / rows.length) }
    }
    const trained = quality(D.networkModel(network, params))
    // The untrained network is far from the data; the exact score is the ceiling.
    const untrained = quality(D.networkModel(network, network.module.params))
    const exact = quality(truth.model(schedule, 'epsilon'))
    expect(untrained.near).toBeLessThan(0.3)
    expect(exact.near).toBeGreaterThan(0.95)
    expect(trained.near).toBeGreaterThan(0.7)
    for (const c of trained.counts) expect(c).toBeGreaterThan(0.1)
  }, 30_000)
})

describe('diffusion training: loss by noise level', () => {
  const data = truth.sample(key(100), 64).x
  const network = D.scoreNetwork({ dim: 2, hidden: [8], key: key(2) })
  const options = { schedule, data, network, optimizer: adam({ learningRate: 3e-3 }), batchSize: 32, steps: 3 }

  it('logs what the function gives on the minibatch of the step', () => {
    const trainer = D.diffusionTrainer({ ...options, noiseBins: 4 })
    const state = trainer.init(key(1))
    const logged = new Map<string, unknown>()
    trainer.step(state, {
      t: 0,
      key: key(3),
      run: undefined as never,
      log: (path: string, value: unknown) => void logged.set(path, value),
      wants: () => true,
      emit: () => undefined,
      taps: undefined as never,
      span: untimed,
    })
    // The step's minibatch again, from the same keys, through the network at the parameters the step began with.
    const rows = take(data, randint(foldIn(key(3), 0), [32], 0, 64), 0)
    const batch = D.diffusionBatch(schedule, rows, foldIn(key(3), 1))
    const out = network.module.apply(state.params, network.input(batch.xt, batch.times), { train: true })
    const each = D.diffusionSampleLosses(out, batch.x0, batch.noise, batch.times, schedule)
    const times = tensor([...batch.times])
    const want = D.lossByNoiseLevel(each, times, linspace(schedule.tMin, schedule.tMax, 5))
    const got = toFlat(logged.get('diffusion/lossByNoise') as Value)
    expect(got).toEqual(toFlat(want.loss))
    // The bins hold every sample once, so weighted by their counts they give back the step's loss.
    const count = toFlat(want.count) as number[]
    expect(count.reduce((a, b) => a + b, 0)).toBe(32)
    const total = (got as number[]).reduce(
      (a, v, k) => a + ((count[k] as number) > 0 ? v * (count[k] as number) : 0),
      0,
    )
    expect(total / 32).toBeCloseTo(logged.get('diffusion/loss') as number, 12)
  })

  it('is on the tape only when asked for, and changes nothing else', () => {
    const run = (noiseBins?: number) => {
      const trace = recorder()
      const trainer = D.diffusionTrainer({ ...options, ...(noiseBins === undefined ? {} : { noiseBins }) })
      runAlgorithm(trainer, { maxSteps: 3, key: key(1), tracer: trace, policy: policies.teaching })
      return trace.events
    }
    const names = (events: ReturnType<typeof run>): string[] =>
      events.flatMap((e) => (e.type === 'tensor' || e.type === 'metric' ? [e.name] : []))
    const off = run()
    const on = run(4)
    expect(names(off)).not.toContain('diffusion/lossByNoise')
    expect(names(on).filter((n) => n === 'diffusion/lossByNoise')).toHaveLength(3)
    const losses = (events: ReturnType<typeof run>): number[] =>
      events.flatMap((e) => (e.type === 'metric' && e.name === 'diffusion/loss' ? [e.value] : []))
    expect(losses(on)).toEqual(losses(off))
  })

  it('refuses bins or edges that make no sense', () => {
    expect(() => D.diffusionTrainer({ ...options, noiseBins: 0 })).toThrow('positive number of bins')
    expect(() => D.lossByNoiseLevel([1, 2], [0.1, 0.2], [0, 0])).toThrow('increasing')
    expect(() => D.lossByNoiseLevel([1, 2], [0.1], [0, 1])).toThrow('[N]')
  })
})
