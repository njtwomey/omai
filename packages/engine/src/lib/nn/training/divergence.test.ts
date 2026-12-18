import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { adam, sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { log, mul, sqrt, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { recorder } from '../../trace/index.ts'
import { ReLU } from '../module/activations.ts'
import { Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { divergenceLocator, locateNonFinite } from './divergence.ts'
import { fit } from './fit.ts'

const net = (): Sequential =>
  new Sequential(
    new Linear(2, 4, { key: key(0) }),
    new ReLU(),
    new Linear(4, 4, { key: key(1) }),
    new ReLU(),
    new Linear(4, 1, { key: key(2) }),
  )
const x = normal(key(3), [8, 2])
const total = (y: Value): Value => sum(y)

/** The net's parameters with one tensor multiplied by a factor. */
const planted = (model: Sequential, path: string, factor: number): Record<string, unknown> => {
  const [layer = '', leaf = ''] = path.split('.')
  const own = model.params[layer] as Record<string, Value>
  return { ...model.params, [layer]: { ...own, [leaf]: mul(own[leaf] as Value, factor) } }
}

describe('locateNonFinite', () => {
  it('names nothing when all is well', () => {
    expect(locateNonFinite(net(), x, total)).toBeUndefined()
  })

  it('names a parameter that is not a number, before the layers it spoils', () => {
    const model = net()
    const site = locateNonFinite(model, x, total, { params: planted(model, '2.weight', Number.NaN) })
    expect(site).toEqual({ where: 'parameter', name: '2.weight', nan: 16, infinite: 0 })
  })

  it('names the first layer whose output overflows from finite parameters', () => {
    const model = net()
    // Finite weights and biases, large enough that the third layer's sums pass the largest float.
    let params = planted(model, '0.weight', 1e160)
    params = { ...params, '2': planted(model, '2.weight', 1e160)['2'] }
    const site = locateNonFinite(model, x, total, { params })
    expect(site?.where).toBe('layer')
    expect(site?.name).toBe('2.output')
  })

  it('names the input, then the loss, then a gradient', () => {
    const model = net()
    const rows = tensor([[1, Number.NaN]])
    expect(locateNonFinite(model, rows, total)).toEqual({ where: 'input', name: 'x', nan: 1, infinite: 0 })
    expect(locateNonFinite(model, x, (y) => log(mul(sum(y), 0)))).toMatchObject({ where: 'loss', infinite: 1 })
    // sqrt has an infinite slope at zero: a finite loss with a gradient that is not.
    const site = locateNonFinite(model, x, (y) => sqrt(mul(sum(y), 0)))
    expect(site?.where).toBe('gradient')
    // The backward pass reaches the last layer first.
    expect(site?.name.startsWith('4.')).toBe(true)
  })
})

describe('divergenceLocator', () => {
  const data = xy(normal(key(4), [32, 2]), normal(key(5), [32, 1]))

  it('names the place and the step where fit stopped being finite, and leaves the run as it was', () => {
    const locator = divergenceLocator()
    const options = { loss: mse, optimizer: sgd({ learningRate: 50 }), epochs: 200, batchSize: 8, key: key(6) }
    const rec = recorder()
    const watched = fit(net(), data, { ...options, callbacks: [locator], tracer: rec })
    const alone = fit(net(), data, options)
    expect(watched.status).toBe('diverged')
    expect(watched.status).toBe(alone.status)
    expect(watched.losses).toEqual(alone.losses)
    expect(locator.found?.step).toBeLessThanOrEqual(watched.steps)
    expect(locator.found?.nan).toBeDefined()
    expect((locator.found?.nan ?? 0) + (locator.found?.infinite ?? 0)).toBeGreaterThan(0)
    const lines = rec.events.filter((e) => e.type === 'log' && e.level === 'warn')
    expect(lines).toHaveLength(1)
  })

  it('names a NaN planted in a weight at the first step', () => {
    const model = net()
    model.setParams(planted(model, '2.weight', Number.NaN))
    const locator = divergenceLocator()
    fit(model, data, { loss: mse, optimizer: adam({ learningRate: 0.01 }), epochs: 1, callbacks: [locator] })
    expect(locator.found).toMatchObject({ where: 'parameter', name: '2.weight', step: 1 })
  })

  it('names a NaN in the data when it is given the data', () => {
    const bad = xy(
      tensor([
        [1, 2],
        [Number.NaN, 0],
      ]),
      tensor([[1], [0]]),
    )
    const told = divergenceLocator({ data: bad })
    fit(net(), bad, { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 1, callbacks: [told] })
    expect(told.found).toMatchObject({ where: 'input', name: 'x', step: 1 })
    const untold = divergenceLocator()
    fit(net(), bad, { loss: mse, optimizer: sgd({ learningRate: 0.1 }), epochs: 1, callbacks: [untold] })
    expect(untold.found).toMatchObject({ where: 'layer', name: '0.output' })
  })

  it('finds nothing on a run that stays finite, and forgets an earlier run', () => {
    const locator = divergenceLocator()
    const model = net()
    model.setParams(planted(model, '0.bias', Number.NaN))
    const run = { loss: mse, optimizer: sgd({ learningRate: 0.01 }), epochs: 2, callbacks: [locator] }
    fit(model, data, run)
    expect(locator.found?.name).toBe('0.bias')
    const trained = fit(net(), data, run)
    expect(trained.status).toBe('completed')
    expect(locator.found).toBeUndefined()
    expect(toFlat(tensor(trained.losses)).every((v) => Number.isFinite(v))).toBe(true)
  })
})
