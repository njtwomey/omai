import { goldenSuite } from '../../testing/suite.ts'
import { fromStorage, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import * as T from './index.ts'

const vector = (values: number[]): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [values.length], 'float64')

goldenSuite('dynamic time warping methods against references', 'timeseries/dtw', {
  // The value and the expected alignment, against every alignment enumerated.
  softDtw: ([x, y], o) => {
    const found = T.softDtwAlignment(x as Tensor, y as Tensor, { gamma: o['gamma'] as number })
    return vector([found.value, ...toFlat(found.expected)])
  },
  dtwDistances: ([a, b], o) => T.dtwDistances(a, b, o['window'] === undefined ? {} : { window: o['window'] as number }),
  // The average after a number of realignments and its cost, against dtw-python's paths.
  dtwBarycentre: ([series, start], o) => {
    const run = runAlgorithm(T.dtwBarycentreAlgorithm(series, { init: toFlat(start as Tensor) }), {
      maxSteps: o['steps'] as number,
    })
    return vector([...run.state.centre, run.state.cost])
  },
  // Predicted classes and class shares, against scikit-learn on the precomputed distances.
  dtwKnn: ([train, labels, test], o) => {
    const fitted = T.dtwNeighboursClassifier({
      nNeighbors: o['k'] as number,
      weights: o['weights'] as 'uniform' | 'distance',
    }).fit({ x: train as Tensor, y: labels as Tensor })
    return vector([...toFlat(fitted.predict(test as Tensor)), ...toFlat(fitted.predictProba(test as Tensor))])
  },
  rocket: ([series, weights, sizes, biases, dilations, paddings]) => {
    const rows = toArray(weights as Tensor) as number[][]
    const kernels = toFlat(sizes as Tensor).map((size, k) => ({
      weights: (rows[k] as number[]).slice(0, size),
      bias: toFlat(biases as Tensor)[k] as number,
      dilation: toFlat(dilations as Tensor)[k] as number,
      padding: toFlat(paddings as Tensor)[k] as number,
    }))
    return T.rocketTransform(series, kernels, { normalise: false }).features
  },
})
