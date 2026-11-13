// Minibatching through the program (gap 17 of the audit): the batch indices of a subsampled plate are drawn in time proportional
// to the batch, not to the plate; the minibatch log density is an unbiased estimate of the full one; and the `subsample` knob of
// the variational methods draws batches from a program written without any.
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import {
  add,
  arange,
  item,
  mean as meanOf,
  mul,
  sin,
  take,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import { Log, metricSeries, session } from '../../../trace/index.ts'
import { logJoint } from '../../density.ts'
import { seed, traceOf } from '../../handlers.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { sviMethod } from '../methods/svi-method.ts'
import { subsampled } from './_subsample.ts'

const y6 = tensor([0.2, 1.1, -0.4, 0.9, 1.6, 0.3])

const tiny =
  (batch: number | undefined): Model =>
  () => {
    plate('n', 6, (idx) => observe('y', normal(0.3, 1), batch === undefined ? y6 : take(y6, idx)), {
      ...(batch === undefined ? {} : { subsampleSize: batch }),
    })
  }

describe('the indices of a subsampled plate', () => {
  it('are a uniform random subset: distinct, in increasing order, each index as often as any other', () => {
    const counts = toFlat(zeros([6]))
    const draws = 6000
    for (let i = 0; i < draws; i++) {
      const site = traceOf(seed(tiny(2), key(i)), undefined).sites.get('n')
      const idx = site?.type === 'plate' ? Array.from(toFlat(site.value)) : []
      expect(idx).toHaveLength(2)
      expect((idx[0] ?? 0) < (idx[1] ?? 0)).toBe(true)
      for (const j of idx) counts[j] = (counts[j] ?? 0) + 1
    }
    for (const c of counts) expect(Math.abs(c / (draws * (2 / 6)) - 1)).toBeLessThan(0.06)
  })

  it('cost the same whether the plate has two thousand elements or two million', () => {
    const draw = (size: number): number => {
      const model: Model = () => {
        plate('n', size, () => undefined, { subsampleSize: 100 })
      }
      const t0 = performance.now()
      for (let i = 0; i < 40; i++) traceOf(seed(model, key(i)), undefined)
      return performance.now() - t0
    }
    draw(2000)
    // Drawing the head of a permutation of the whole plate costs a thousand times more at two million; a subset costs the same.
    expect(draw(20_000)).toBeLessThan(5 * draw(2000) + 20)
    expect(draw(2_000_000)).toBeLessThan(25 * draw(2000) + 50)
  })
})

describe('the minibatch log density', () => {
  it('is an unbiased estimate of the full one: its mean over batches is the full sum', () => {
    const full = item(logJoint(tiny(undefined), undefined).logJoint)
    let total = 0
    const draws = 4000
    for (let i = 0; i < draws; i++) total += item(logJoint(tiny(2), undefined, {}, { key: key(i) }).logJoint)
    expect(Math.abs(total / draws - full)).toBeLessThan(0.05 * Math.abs(full))
  })
})

describe('the subsample knob of the methods', () => {
  // m ~ N(0, 10), 400 observations of N(m, 1) around 1.3, written without any subsampling but reading its data by the plate's
  // indices, which is what lets the knob draw batches from it.
  const data = add(sin(mul(arange(400), 1.7)), 1.3)
  const program: Model = () => {
    const m = sample('m', normal(0, 10))
    plate('n', 400, (idx) => observe('y', normal(m, 1), take(data, idx)))
  }
  // The posterior mean is the data's mean shrunk by the N(0, 10) prior: 400 / (400 + 1/100) of it.
  const exactMean = (item(meanOf(data)) * 400) / (400 + 0.01)

  it('wraps the plates larger than the batch and leaves the others', () => {
    const batches = (model: Model): number[] =>
      [...traceOf(seed(model, key(0)), undefined).sites.values()].flatMap((s) =>
        s.type === 'plate' ? [s.value.shape[0] ?? 0] : [],
      )
    const two: Model = () => {
      plate('big', 400, () => undefined)
      plate('small', 30, () => undefined)
    }
    expect(batches(subsampled(two, 100))).toEqual([100, 30])
    expect(batches(subsampled(two, 0))).toEqual([400, 30])
  })

  it('fits from minibatches, with a noisier ELBO on the tape, and agrees with the full-data fit', () => {
    const fit = (subsample: number) => {
      const method = sviMethod(program)
      const s = session(method, {
        steps: 1500,
        mode: 'eager',
        seed: 1,
        config: { learningRate: 0.02, subsample },
        logs: { 'svi/elbo': Log() },
      })
      return { method, s, elbos: metricSeries(s.run(), 'svi/elbo').values }
    }
    const full = fit(0)
    const batched = fit(40)
    const mean = (r: ReturnType<typeof fit>) => item(r.method.posterior?.(r.s.state, r.s.config)?.mean('m') as Value)
    expect(Math.abs(mean(batched) - mean(full))).toBeLessThan(0.1)
    expect(Math.abs(mean(full) - exactMean)).toBeLessThan(0.15)
    const spread = (v: readonly number[]) => {
      const tail = v.slice(-500)
      const m = tail.reduce((a, b) => a + b, 0) / tail.length
      return Math.sqrt(tail.reduce((a, b) => a + (b - m) ** 2, 0) / tail.length)
    }
    expect(spread(batched.elbos)).toBeGreaterThan(2 * spread(full.elbos))
  })
})
