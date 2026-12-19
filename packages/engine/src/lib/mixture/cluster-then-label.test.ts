import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  clusterThenLabel,
  clusterThenLabelAlgorithm,
  clusterThenLabelChannels,
  clusterThenLabelClassifier,
} from './cluster-then-label.ts'
import { gaussianEmAlgorithm } from './gaussian.ts'

const code = (f: () => unknown): string | undefined => {
  try {
    f()
  } catch (e) {
    return e instanceof OmaiError ? e.code : 'other'
  }
  return undefined
}

const HYPER = {
  covarianceType: 'full',
  tol: 1e-9,
  regCovar: 1e-4,
  minMass: 1e-6,
  maxIterations: 200,
  nInit: 1,
  init: 'kmeans',
} as const

/** Two clumps of five rows, the first rows of each labelled. */
const x = [[0], [0.3], [-0.2], [0.1], [-0.1], [10], [10.3], [9.8], [10.1], [9.9]]
const y = [0, -1, -1, -1, -1, 1, -1, -1, -1, -1]

describe('clusterThenLabel', () => {
  it('names each cluster for the class with most labelled mass, and none where there is next to none', () => {
    const resp = [
      [1, 0, 0],
      [0, 1, 0],
      [0.9, 0.1, 0],
      [0, 0.2, 0.8],
    ]
    const named = clusterThenLabel(resp, [0, 1, -1, -1])
    expect(toFlat(named.clusterClass)).toEqual([0, 1, -1])
    expect(toArray(named.mass)).toEqual([
      [1, 0],
      [0, 1],
      [0, 0],
    ])
    expect(toFlat(named.purity)).toEqual([1, 1, 0])
    expect(named.classes).toEqual([0, 1])
  })

  it('shares a point among the classes of its clusters, uniform when it has none named', () => {
    const named = clusterThenLabel(
      [
        [1, 0, 0],
        [0, 1, 0],
      ],
      [0, 1],
    )
    // A cluster with no labelled row is not counted: only the named share renormalises.
    const p = toArray(
      named.proba([
        [0.3, 0.1, 0.6],
        [0.5, 0.5, 0],
        [0, 0, 1],
      ]),
    ) as number[][]
    expect(p[0]?.[0]).toBeCloseTo(0.75, 12)
    expect(p[0]?.[1]).toBeCloseTo(0.25, 12)
    expect(p[1]).toEqual([0.5, 0.5])
    expect(p[2]).toEqual([0.5, 0.5])
  })

  it('splits ties to the first class, takes the classes as given and treats NaN as unknown', () => {
    const resp = [
      [1, 0],
      [1, 0],
      [0, 1],
    ]
    expect(toFlat(clusterThenLabel(resp, [0, 1, 1]).clusterClass)).toEqual([0, 1])
    const given = clusterThenLabel(resp, [7, 5, Number.NaN], { classes: [7, 5] })
    expect(toFlat(given.clusterClass)).toEqual([7, -1])
    expect(toArray(given.mass)).toEqual([
      [1, 1],
      [0, 0],
    ])
  })

  it('counts a cluster under minMass as unnamed', () => {
    const resp = [
      [1, 1e-9],
      [1e-9, 1],
    ]
    expect(toFlat(clusterThenLabel(resp, [0, -1]).clusterClass)).toEqual([0, -1])
    expect(toFlat(clusterThenLabel(resp, [0, -1], { minMass: 1e-12 }).clusterClass)[1]).toBe(0)
  })

  it('refuses labels that are not one per row, unseen labels, and no labelled row', () => {
    const resp = [
      [1, 0],
      [0, 1],
    ]
    expect(code(() => clusterThenLabel(resp, [0, 1, 1]))).toBe('shape')
    expect(code(() => clusterThenLabel([1, 0], [0, 1]))).toBe('shape')
    expect(code(() => clusterThenLabel(resp, [0, 2], { classes: [0, 1] }))).toBe('value')
    expect(code(() => clusterThenLabel(resp, [-1, -1]))).toBe('value')
    expect(code(() => clusterThenLabel(resp, [0, 1]).proba([[1, 0, 0]]))).toBe('shape')
  })
})

describe('clusterThenLabelClassifier', () => {
  it('classifies the unlabelled rows of each clump by the one labelled row in it', () => {
    const f = clusterThenLabelClassifier({ regCovar: 1e-4, tol: 1e-9 }).fit({ x, y }, { key: key(0) })
    expect(f.transduction).toEqual([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    expect(toFlat(f.predict([[1], [9], [-3], [14]]))).toEqual([0, 1, 0, 1])
    expect([...f.clusterClass].sort()).toEqual([0, 1])
    expect(f.params.labelledAccuracy).toBe(1)
    const p = toArray(f.predictProba?.([[0.1], [9.9]]) as never) as number[][]
    expect(p[0]?.[0]).toBeCloseTo(1, 9)
    expect(p[1]?.[1]).toBeCloseTo(1, 9)
  })

  it('clusters the rows as the mixture does, whatever the labels are', () => {
    const start = { weights: [0.5, 0.5], means: [[1], [9]], covariances: [[[1]], [[1]]] }
    const options = { covarianceType: 'full', regCovar: 1e-4, tol: 1e-9 } as const
    const plain = runAlgorithm(gaussianEmAlgorithm(x, start, options), { maxSteps: 200 }).state
    const hyper = { ...HYPER, init: start }
    const other = [5, 5, -1, 5, 5, 3, 3, -1, 3, 3]
    for (const labels of [y, other]) {
      const run = runAlgorithm(clusterThenLabelAlgorithm({ x, y: labels }, hyper, key(0)), { maxSteps: 200 })
      expect(run.state.means).toEqual(plain.means)
      expect(run.state.weights).toEqual(plain.weights)
      expect(run.state.logLikelihood).toBe(plain.logLikelihood)
    }
  })

  it('reads NaN as an unknown label, as -1', () => {
    const a = clusterThenLabelClassifier().fit({ x, y }, { key: key(0) })
    const b = clusterThenLabelClassifier().fit({ x, y: y.map((v) => (v < 0 ? Number.NaN : v)) }, { key: key(0) })
    expect(b.transduction).toEqual(a.transduction)
    expect(b.params.means).toEqual(a.params.means)
  })

  it('gives a class that spreads over two clusters the same name twice, and leaves a cluster with no label unnamed', () => {
    const rows = [[0], [0.2], [-0.2], [10], [10.2], [9.8], [20], [20.2], [19.8]]
    const labels = [0, -1, -1, 0, -1, -1, 1, -1, -1]
    const f = clusterThenLabelClassifier({ nComponents: 3, regCovar: 1e-3 }).fit(
      { x: rows, y: labels },
      { key: key(2) },
    )
    expect([...f.clusterClass].sort()).toEqual([0, 0, 1])
    expect(f.transduction).toEqual([0, 0, 0, 0, 0, 0, 1, 1, 1])
    const lone = clusterThenLabelClassifier({ nComponents: 3, regCovar: 1e-3 }).fit(
      { x: rows, y: [0, -1, -1, -1, -1, -1, 1, -1, -1] },
      { key: key(2) },
    )
    expect([...lone.clusterClass].sort()).toEqual([-1, 0, 1])
    // A point of the unnamed clump goes to the named clusters it is nearest to, not to a class of its own.
    expect(toFlat(lone.predict([[10]])).length).toBe(1)
  })

  it('shows the cluster assumption failing: classes alternating inside a clump are named for one class', () => {
    const rows = [[0], [0.1], [0.2], [0.3], [0.4], [0.5], [10], [10.1], [10.2], [10.3], [10.4], [10.5]]
    const mixed = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    const f = clusterThenLabelClassifier({ regCovar: 1e-3 }).fit({ x: rows, y: mixed }, { key: key(0) })
    expect(f.params.labelledAccuracy).toBeLessThanOrEqual(0.5)
    const clumps = clusterThenLabelClassifier({ regCovar: 1e-3 }).fit(
      { x: rows, y: [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] },
      { key: key(0) },
    )
    expect(clumps.params.labelledAccuracy).toBe(1)
  })

  it('records the naming at each step: the classes the clusters would take, what the labelled rows put on them, the accuracy', () => {
    const start = { weights: [0.5, 0.5], means: [[4], [6]], covariances: [[[4]], [[4]]] }
    const alg = clusterThenLabelAlgorithm({ x, y }, { ...HYPER, init: start }, key(0))
    const run = runAlgorithm(alg, { maxSteps: 200 })
    expect(run.status).toBe('converged')
    expect(run.state.labelledAccuracy).toBe(1)
    expect(run.state.mass.map((row) => row.reduce((a, b) => a + b, 0)).reduce((a, b) => a + b, 0)).toBeCloseTo(2, 9)
    expect(Object.keys(clusterThenLabelChannels)).toEqual(
      expect.arrayContaining([
        'labelledAccuracy',
        'unnamed',
        'clusterClass',
        'mass',
        'logLikelihood',
        'responsibilities',
      ]),
    )
  })

  it('reports the naming through the fit channels, one value per step', () => {
    const f = clusterThenLabelClassifier()
      .withObservables({ fit: 'all' })
      .fit({ x, y }, { key: key(0) })
    const accuracy = toFlat(f.observed['solver/labelledAccuracy'].values)
    expect(accuracy.at(-1)).toBe(1)
    expect(f.observed['solver/mass'].values.at(-1)?.shape).toEqual([2, 2])
    expect(toFlat(f.observed['solver/clusterClass'].values.at(-1) as never).sort()).toEqual([0, 1])
    expect(toFlat(f.observed['solver/unnamed'].values).at(-1)).toBe(0)
  })

  it('revives from its parameters and refuses missing labels, a fit with none and labels of the wrong length', () => {
    const f = clusterThenLabelClassifier().fit({ x, y }, { key: key(0) })
    const again = clusterThenLabelClassifier().revive(JSON.parse(JSON.stringify(f.params)))
    expect(toFlat(again.predict([[1], [9]]))).toEqual([0, 1])
    expect(code(() => clusterThenLabelClassifier().fit({ x }, { key: key(0) }))).toBe('value')
    expect(code(() => clusterThenLabelClassifier().fit({ x, y: x.map(() => -1) }, { key: key(0) }))).toBe('value')
    expect(code(() => clusterThenLabelClassifier().fit({ x, y: [0, 1] }, { key: key(0) }))).toBe('shape')
  })
})
