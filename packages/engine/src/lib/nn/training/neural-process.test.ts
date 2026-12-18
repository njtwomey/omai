import { describe, expect, it } from 'vitest'
import { cases } from '../../../testing/observables-nn-cases.ts'
import { endOf, failureOf } from '../../../testing/runs.ts'
import { valueAndGrad } from '../../autodiff/index.ts'
import { gpFunctionTasks } from '../../datasets/index.ts'
import { adam } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { item, ravel, reshape, stack, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../../trace/index.ts'
import type { Params } from '../module/module.ts'
import { neuralProcess } from '../module/neural-process.ts'
import { neuralProcessAlgorithm, neuralProcessLoss, trainNeuralProcess } from './neural-process.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const task = {
  x: reshape(tensor([-1.5, -1, -0.3, 0.2, 0.9, 1.4]), [1, 6, 1]),
  y: reshape(tensor([0.2, 0.5, -0.1, -0.4, 0.3, 0.9]), [1, 6, 1]),
}

describe('neuralProcessLoss', () => {
  const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, key: key(0) })

  it('is the mean Gaussian negative log-density of all the points given the context prefix, written out', () => {
    const c = 3
    const context = {
      x: reshape(tensor(flat(task.x).slice(0, c)), [1, c, 1]),
      y: reshape(tensor(flat(task.y).slice(0, c)), [1, c, 1]),
    }
    const { mean, std } = model.apply(model.params, context, task.x)
    const mu = flat(mean)
    const sd = flat(std)
    const y = flat(task.y)
    const nll = y.map(
      (v, i) => 0.5 * Math.log(2 * Math.PI * (sd[i] ?? 1) ** 2) + (v - (mu[i] ?? 0)) ** 2 / (2 * (sd[i] ?? 1) ** 2),
    )
    const expected = nll.reduce((s, v) => s + v, 0) / y.length
    expect(item(neuralProcessLoss(model, model.params, task, { contextSize: c }))).toBeCloseTo(expected, 10)
  })

  it('takes one task without a batch axis, and averages over the tasks of a batch', () => {
    const single = { x: reshape(task.x, [6, 1]), y: reshape(task.y, [6, 1]) }
    const a = item(neuralProcessLoss(model, model.params, single, { contextSize: 2 }))
    const b = item(neuralProcessLoss(model, model.params, task, { contextSize: 2 }))
    expect(a).toBeCloseTo(b, 12)
    const other = {
      x: reshape(tensor([-1, -0.6, 0, 0.5, 1, 1.8]), [1, 6, 1]),
      y: reshape(tensor([1, 0.8, 0.1, 0.3, -0.2, -1]), [1, 6, 1]),
    }
    const both = {
      x: stack([reshape(task.x, [6, 1]), reshape(other.x, [6, 1])]),
      y: stack([reshape(task.y, [6, 1]), reshape(other.y, [6, 1])]),
    }
    const lossOther = item(neuralProcessLoss(model, model.params, other, { contextSize: 2 }))
    expect(item(neuralProcessLoss(model, model.params, both, { contextSize: 2 }))).toBeCloseTo((a + lossOther) / 2, 10)
  })

  it('has the gradient the finite differences show, along a direction through the parameters', () => {
    const loss = (p: Params): Value => neuralProcessLoss(model, p, task, { contextSize: 3 })
    const { flat: theta, unravel } = ravel(model.params)
    const direction = Float64Array.from(theta, (_, i) => Math.sin(1.7 * i + 0.3))
    const { grad } = valueAndGrad(loss)(model.params)
    const g = ravel(grad).flat
    const analytic = g.reduce((s, v, i) => s + v * (direction[i] ?? 0), 0)
    const h = 1e-5
    const at = (t: number): number => item(loss(unravel(theta.map((v, i) => v + t * (direction[i] ?? 0))) as Params))
    expect((at(h) - at(-h)) / (2 * h)).toBeCloseTo(analytic, 5)
  })

  it('refuses a context size outside 1 to n', () => {
    expect(() => neuralProcessLoss(model, model.params, task, { contextSize: 0 })).toThrow(/context size/)
    expect(() => neuralProcessLoss(model, model.params, task, { contextSize: 7 })).toThrow(/context size/)
  })

  it('adds the KL to the Gaussian given the context for a latent model, which vanishes when all points are the context', () => {
    const latent = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, latent: 2, key: key(1) })
    const at = (contextSize: number, klWeight: number): number =>
      item(neuralProcessLoss(latent, latent.params, task, { contextSize, klWeight, key: key(5) }))
    expect(at(6, 1)).toBeCloseTo(at(6, 0), 12)
    expect(at(2, 1)).toBeGreaterThan(at(2, 0))
    // The KL is the same quantity a closed form gives: its term is KL / n.
    const posterior = latent.latentDistribution(latent.params, task)
    const prior = latent.latentDistribution(latent.params, {
      x: reshape(tensor(flat(task.x).slice(0, 2)), [1, 2, 1]),
      y: reshape(tensor(flat(task.y).slice(0, 2)), [1, 2, 1]),
    })
    const pm = flat(posterior.mean)
    const ps = flat(posterior.std)
    const qm = flat(prior.mean)
    const qs = flat(prior.std)
    const kl = pm.reduce(
      (s, m, i) =>
        s +
        Math.log((qs[i] ?? 1) / (ps[i] ?? 1)) +
        ((ps[i] ?? 1) ** 2 + (m - (qm[i] ?? 0)) ** 2) / (2 * (qs[i] ?? 1) ** 2) -
        0.5,
      0,
    )
    expect(at(2, 1) - at(2, 0)).toBeCloseTo(kl / 6, 10)
  })
})

describe('neuralProcessAlgorithm and trainNeuralProcess', () => {
  const tasks = gpFunctionTasks({ n: 12, noise: 0.02 })
  const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 16, key: key(0) })

  for (const aggregate of ['mean', 'attention'] as const) {
    it(`lowers the loss on functions drawn from a Gaussian process, below the prior predictive, with ${aggregate} aggregation`, () => {
      const net = neuralProcess({ xDim: 1, yDim: 1, hidden: 16, aggregate, key: key(0) })
      const { history } = trainNeuralProcess({
        model: net,
        sampleTask: tasks.sample,
        iterations: 400,
        batch: 8,
        contextSize: [1, 6],
        optimiser: adam({ learningRate: 0.01 }),
        key: key(2),
      })
      const average = (rows: typeof history): number => rows.reduce((s, r) => s + r.loss, 0) / rows.length
      expect(history).toHaveLength(400)
      // Without the context the best Gaussian is the prior: unit variance plus the noise, whose log-density is this.
      const priorNll = 0.5 * Math.log(2 * Math.PI * (1 + 0.02 ** 2)) + 0.5
      expect(average(history.slice(0, 20))).toBeGreaterThan(0.95 * priorNll)
      expect(average(history.slice(-50))).toBeLessThan(0.9 * average(history.slice(0, 20)))
      expect(average(history.slice(-50))).toBeLessThan(0.95 * priorNll)
      for (const entry of history) {
        expect(entry.contextSize).toBeGreaterThanOrEqual(1)
        expect(entry.contextSize).toBeLessThanOrEqual(6)
      }
    })
  }

  it('is determined by its key, logs its channels, and resumes from a saved state', () => {
    const options = { model, sampleTask: tasks.sample, iterations: 4, batch: 2, contextSize: 3, key: key(9) }
    const a = trainNeuralProcess(options)
    const b = trainNeuralProcess(options)
    expect(a.history.map((h) => h.loss)).toEqual(b.history.map((h) => h.loss))
    expect(a.history.every((h) => h.contextSize === 3)).toBe(true)
    const algorithm = neuralProcessAlgorithm(options)
    const run = runAlgorithm(algorithm, { maxSteps: 4, key: key(9) })
    expect(run.status).toBe('completed')
    const back = decodeState(algorithm, encodeState(algorithm, run.state) ?? null)
    expect(back?.iteration).toBe(4)
    expect(back?.history.map((h) => h.loss)).toEqual(a.history.map((h) => h.loss))
  })

  it('trains a latent attentive model without error, and refuses a non-positive batch', () => {
    const rich = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, aggregate: 'attention', latent: 2, key: key(3) })
    const { history } = trainNeuralProcess({
      model: rich,
      sampleTask: tasks.sample,
      iterations: 3,
      batch: 2,
      contextSize: [1, 4],
      key: key(1),
    })
    expect(history.every((h) => Number.isFinite(h.loss))).toBe(true)
    expect(() => neuralProcessAlgorithm({ model, sampleTask: tasks.sample, iterations: 3, batch: 0 })).toThrow(
      /at least 1/,
    )
    expect(normal(key(0), [1]).shape).toEqual([1])
  })
})

describe('a loss that is not finite', () => {
  it('ends the run diverged at the iteration that made it', () => {
    const end = endOf(failureOf(cases, 'neuralProcessAlgorithm'), 5)
    expect(end).toMatchObject({ status: 'diverged', steps: 1, reason: 'objective or state not finite' })
  })
})
