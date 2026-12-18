import { expect } from 'vitest'
import { learnGolden, num, str } from '../../testing/learn.ts'
import { grad } from '../autodiff/index.ts'
import { asTensor, toFlat, type Value } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  fitLearnedShapelets,
  type LearnedShapeletData,
  learnedShapeletProblem,
  learnedShapeletsAlgorithm,
  predictLearnedShapelets,
} from './learned-shapelets.ts'

// The model of Grabocka et al. written out in torch (tslearn's version needs keras): the objective, its autograd
// gradient and the class probabilities at given parameters, and the parameters, objective and accuracy after a fixed
// number of full-batch steps of SGD, SGD with momentum and Adam from given shapelets.
learnGolden('learned shapelets against the model of the paper in torch', 'timeseries/learned_shapelets', {
  objective: ([x, labels, theta], p) => {
    const T = (x as { shape: readonly number[] }).shape[1] ?? 0
    const series = Array.from({ length: toFlat(labels as never).length }, (_, i) =>
      Array.from(toFlat(x as never).slice(i * T, (i + 1) * T)),
    )
    const data: LearnedShapeletData = {
      series,
      labels: Array.from(toFlat(labels as never)),
      nClasses: num(p, 'classes'),
    }
    const config = {
      nShapelets: num(p, 'nShapelets'),
      length: num(p, 'length'),
      alpha: num(p, 'alpha'),
      ridge: num(p, 'ridge'),
    }
    const problem = learnedShapeletProblem(data, config)
    const f = problem.objective as unknown as (x: Value) => Value
    const point = asTensor(Float64Array.from(toFlat(theta as never)))
    const K = config.nShapelets
    const L = config.length
    const flat = toFlat(theta as never)
    const model = {
      shapelets: Array.from({ length: K }, (_, k) => Array.from(flat.slice(k * L, (k + 1) * L))),
      weights: Array.from({ length: data.nClasses }, (_, c) =>
        Array.from(flat.slice(K * L + c * (K + 1), K * L + (c + 1) * (K + 1))),
      ),
      alpha: config.alpha,
      nClasses: data.nClasses,
      accuracy: 0,
      objective: 0,
    }
    return {
      value: toFlat(f(point))[0] ?? Number.NaN,
      gradient: Array.from(toFlat(grad((v: Value) => f(v))(point) as Value)),
      probabilities: predictLearnedShapelets(model, series).probabilities,
    }
  },
  fit: ([x, labels, start], p) => {
    const T = (x as { shape: readonly number[] }).shape[1] ?? 0
    const n = toFlat(labels as never).length
    const series = Array.from({ length: n }, (_, i) => Array.from(toFlat(x as never).slice(i * T, (i + 1) * T)))
    const data: LearnedShapeletData = {
      series,
      labels: Array.from(toFlat(labels as never)),
      nClasses: num(p, 'classes'),
    }
    const K = num(p, 'nShapelets')
    const L = num(p, 'length')
    const startFlat = toFlat(start as never)
    const rate = num(p, 'learningRate')
    const optimiser =
      str(p, 'optimiser') === 'adam'
        ? { kind: 'adam' }
        : { kind: 'sgd', ...(p['momentum'] === undefined ? {} : { momentum: num(p, 'momentum') }) }
    // The whole set at every step (batch 0), a constant learning rate and no early stop.
    const options = {
      nShapelets: K,
      length: L,
      alpha: num(p, 'alpha'),
      ridge: num(p, 'ridge'),
      start: Array.from({ length: K }, (_, k) => Array.from(startFlat.slice(k * L, (k + 1) * L))),
      solver: { kind: 'gradient', optimiser, learningRate: rate, batch: 0, gradTol: 1e-14 },
      tol: 1e-14,
    }
    const steps = num(p, 'steps')
    const state = runAlgorithm(learnedShapeletsAlgorithm(data, options), { maxSteps: steps }).state
    // The convenience fit is the algorithm run for the same steps.
    expect(fitLearnedShapelets(data, options, steps).objective).toBeCloseTo(state.objective, 12)
    return { parameters: state.parameters, objective: state.objective, accuracy: state.accuracy }
  },
})
