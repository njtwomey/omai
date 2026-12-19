// Reading the member fits of a cross-validation and a search: the fold masks, each fold's fit with what it recorded,
// and a recorded curve of every member as a tensor on named axes, NaN padded.
import { describe, expect, it } from 'vitest'
import { mlpClassifier } from '../../networks/index.ts'
import { key } from '../../random/index.ts'
import { toArray, toFlat } from '../../tensor/index.ts'
import { metricSeries } from '../../trace/index.ts'
import { crossValidate } from './cross-validation.ts'
import { gridSearchCV, randomizedSearchCV } from './search.ts'

const data = {
  x: [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [0.1, 0.2],
    [0.9, 0.8],
    [0.2, 0.9],
    [0.8, 0.1],
    [0.5, 0.5],
    [0.3, 0.3],
    [0.7, 0.7],
    [0.4, 0.6],
  ],
  y: [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
}
const net = mlpClassifier({ hidden: [4], epochs: 2, batchSize: 3 }).withObservables({
  fit: { 'train/loss': true, 'eval/loss': true },
})

describe('a cross-validation read back', () => {
  const cv = crossValidate(net, data, { cv: 3, key: key(0), validateOnHeldOut: true })

  it('has the masks of its folds', () => {
    const masks = toArray(cv.masks) as number[][]
    expect(cv.masks.shape).toEqual([3, 12])
    expect(cv.masks.dtype).toBe('int32')
    for (const [f, fold] of cv.folds.entries()) {
      expect(masks[f]?.flatMap((m, row) => (m === 0 ? [row] : []))).toEqual([...fold.test].sort((a, b) => a - b))
      expect(masks[f]?.filter((m) => m === 1)).toHaveLength(fold.train.length)
    }
  })

  it("gives each fold's fit with the curves its model switched on", () => {
    const fold = cv.fit(2)
    expect(toFlat(fold.observed['train/loss'].values)).toEqual(metricSeries(fold.run, 'train/loss').values)
    expect(toFlat(fold.observed['eval/loss'].values).length).toBeGreaterThan(0)
    expect(() => cv.fit(3)).toThrow(/no fold 3/)
  })

  it('gives a curve of every fold on axes fold and step', () => {
    const s = cv.series('eval/loss')
    expect(s.axes).toEqual(['fold', 'step'])
    expect(s.coords['fold']).toEqual([0, 1, 2])
    expect(s.values.shape).toEqual([3, 6])
    expect(toFlat(s.lengths)).toEqual([6, 6, 6])
    const second = (toArray(s.values) as number[][])[1]
    expect(second).toEqual(metricSeries(cv.fit(1).run, 'eval/loss').values)
  })

  it('pads curves of different lengths with NaN and keeps each length', () => {
    // Ten rows in three folds: 6, 7 and 7 training rows, so 2, 3 and 3 minibatches of 3 an epoch.
    const ten = { x: data.x.slice(0, 10), y: data.y.slice(0, 10) }
    const ragged = crossValidate(net, ten, { cv: 3, key: key(0) }).series('train/loss')
    const lengths = toFlat(ragged.lengths)
    expect([...lengths].sort()).toEqual([4, 6, 6])
    const rows = toArray(ragged.values) as number[][]
    const short = lengths.indexOf(4)
    expect(rows[short]?.slice(4).every(Number.isNaN)).toBe(true)
    expect(rows[short]?.slice(0, 4).some(Number.isNaN)).toBe(false)
    expect((toArray(ragged.steps) as number[][])[short]?.slice(0, 4)).toEqual([0, 1, 2, 3])
  })

  it('says why a curve is missing', () => {
    expect(() => cv.series('train/gradNorm')).toThrow(/switched on with withObservables/)
    const off = crossValidate(net, data, { cv: 3, key: key(0), members: 'off' })
    expect(() => off.series('train/loss')).toThrow(/no member recorded train\/loss/)
    // The fits are kept all the same.
    expect(off.fit(0).estimator).toBe('mlp-classifier')
  })
})

describe('a search read back', () => {
  const grid = { hidden: [[4], [6]], learningRate: [0.01, 0.1] }
  const search = gridSearchCV(net, grid, data, { cv: 2, key: key(0), refit: false, validateOnHeldOut: true })

  it('gives a curve of every member on the axes of its grid', () => {
    const s = search.series('eval/loss')
    expect(s.axes).toEqual(['hidden', 'learningRate', 'fold', 'step'])
    expect(s.coords['learningRate']).toEqual([0.01, 0.1])
    expect(s.values.shape).toEqual([2, 2, 2, 4])
    expect(toFlat(s.lengths)).toEqual([4, 4, 4, 4, 4, 4, 4, 4])
    // hidden [6], learningRate 0.1 is the last candidate; its second fold is the last row.
    const last = toFlat(s.values).slice(-4)
    expect(last).toEqual(metricSeries(search.fit(3, 1).run, 'eval/loss').values)
    expect(search.masks.shape).toEqual([2, 12])
  })

  it('selects a member by its hyperparameters and fold', () => {
    const picked = search.select({ hidden: [6], learningRate: 0.1, fold: 1 })
    expect(picked).toBe(search.fit(3, 1))
    expect(toFlat(picked.observed['eval/loss'].values)).toHaveLength(4)
    expect(() => search.select({ learningRate: 0.1, fold: 1 })).toThrow(/2 candidates have/)
    expect(() => search.select({ learningRate: 0.5, fold: 1 })).toThrow(/no candidate has/)
  })

  it('lays the candidates of a random search on one axis', () => {
    const random = randomizedSearchCV(net, { learningRate: [0.01, 0.1, 0.3] }, data, {
      cv: 2,
      nIter: 2,
      key: key(0),
      refit: false,
    })
    const s = random.series('train/loss')
    expect(s.axes).toEqual(['candidate', 'fold', 'step'])
    expect(s.values.shape.slice(0, 2)).toEqual([2, 2])
    expect(s.coords['candidate']).toEqual(random.params)
  })
})
