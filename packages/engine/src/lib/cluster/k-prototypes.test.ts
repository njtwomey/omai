import { describe, expect, it } from 'vitest'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal, randint, split } from '../random/index.ts'
import { add, arange, concat, equal, mod, mul, stack, toArray, toFlat, where } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { kModes, kPrototypes, kPrototypesAlgorithm, prototypeGamma } from './k-prototypes.ts'
import { lloydAlgorithm } from './kmeans.ts'

const N = 90
const truth = mod(arange(N), 3)
const [a, b, c] = split(key(3), 3) as [ReturnType<typeof key>, ReturnType<typeof key>, ReturnType<typeof key>]
// Two numeric columns that separate cluster 2 from the others, and two categorical ones that separate 0 from 1.
const numeric = add(
  stack([mul(where(equal(truth, 2), 1, 0), 6), mul(where(equal(truth, 2), 1, 0), -4)], 1),
  normal(a, [N, 2]),
)
const noisy = (seed: typeof b) => where(equal(randint(seed, [N], 0, 10), 0), randint(c, [N], 0, 3), truth)
const codes = stack([noisy(b), noisy(c)], 1)
const x = concat([numeric, codes], 1)

describe('kPrototypes', () => {
  it('recovers planted clusters that neither part separates alone', () => {
    const model = kPrototypes
      .with({ nClusters: 3, categorical: [2, 3], nInit: 8, gamma: 4 })
      .fit({ x }, { key: key(1) })
    expect(adjustedRandScore(truth, model.params.labels).estimate.value).toBeGreaterThan(0.75)
    const alone = kModes.with({ nClusters: 3, nInit: 8 }).fit({ x: codes }, { key: key(1) })
    expect(adjustedRandScore(truth, alone.params.labels).estimate.value).toBeGreaterThan(0.6)
  })

  it('never raises the cost, and ends with every row at its nearest prototype', () => {
    const run = runAlgorithm(kPrototypesAlgorithm(x, { nClusters: 3, categorical: [2, 3] }), { maxSteps: 100 })
    expect(run.status).toBe('converged')
    const model = kPrototypes.with({ nClusters: 3, categorical: [2, 3] }).fit({ x }, { key: key(4) })
    const q = model.withObservables({ predict: 'all' }).query(x)
    expect(toFlat(q.predicted)).toEqual(model.params.labels)
    const d = toArray(q.observed['query/distances']) as number[][]
    const least = d.reduce((s, row) => s + Math.min(...row), 0)
    expect(least).toBeCloseTo(model.params.inertia, 8)
    const parts = add(q.observed['query/numeric'], mul(q.observed['query/mismatches'], model.params.gamma))
    expect(toFlat(parts)).toEqual(toFlat(q.observed['query/distances']))
  })

  it('records a falling cost at every half step', () => {
    const model = kPrototypes
      .with({ nClusters: 3, categorical: [2, 3], init: [0, 3, 6] })
      .withObservables({ fit: { 'solver/cost': true, 'solver/prototypes': true } })
      .fit({ x })
    const cost = toFlat(model.observed['solver/cost'].values)
    expect(cost.length).toBeGreaterThan(2)
    for (let i = 1; i < cost.length; i++) expect(cost[i] as number).toBeLessThanOrEqual((cost[i - 1] as number) + 1e-9)
    expect(model.observed['solver/prototypes'].values.at(-1)?.shape).toEqual([3, 4])
  })

  it('with numeric columns only is Lloyd from the same rows', () => {
    const start = [0, 1, 2]
    const rows = toArray(numeric) as number[][]
    const lloyd = runAlgorithm(
      lloydAlgorithm(
        numeric,
        start.map((i) => rows[i] as number[]),
        { tol: 0 },
      ),
      {
        maxSteps: 100,
      },
    ).state
    const model = kPrototypes.with({ nClusters: 3, init: start }).fit({ x: numeric })
    expect(model.params.labels).toEqual(lloyd.labels)
    expect(model.params.inertia).toBeCloseTo(lloyd.inertia, 8)
  })

  it('takes the smallest of equally frequent levels as the mode', () => {
    const model = kModes.with({ nClusters: 1, init: [0] }).fit({
      x: [
        [2, 5],
        [1, 5],
        [2, 7],
        [1, 7],
      ],
    })
    expect(model.params.centres).toEqual([[1, 5]])
    expect(model.params.inertia).toBe(4)
  })

  it('weighs a mismatch by half the numeric spread unless told', () => {
    expect(
      prototypeGamma(
        [
          [0, 0],
          [2, 1],
        ],
        [1],
      ),
    ).toBeCloseTo(0.5)
    expect(
      prototypeGamma(
        [
          [0, 0],
          [2, 1],
        ],
        [0, 1],
      ),
    ).toBe(1)
  })
})
