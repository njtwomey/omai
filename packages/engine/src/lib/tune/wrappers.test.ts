import { describe, expect, it } from 'vitest'
import { xy, xyClasses } from '../data/index.ts'
import { defineEstimator, isEstimator, NOTHING_TO_OBSERVE } from '../estimator/index.ts'
import { crossValScore } from '../learn/model-selection/index.ts'
import { linearModel } from '../linear/index.ts'
import { accuracyScore, meanSquaredError } from '../metrics/index.ts'
import { key } from '../random/index.ts'
import { dict, real, union } from '../space/index.ts'
import { asTensor, full, type TensorLike, tensor, toFlat } from '../tensor/index.ts'
import { recorder, runTree, startRun } from '../trace/index.ts'
import {
  estimatorObjective,
  gridSearchCv,
  halvingGridSearchCv,
  halvingRandomSearchCv,
  randomizedSearchCv,
  tune,
} from './index.ts'

/** Predicts c (plus 1 / epochs when an epoch budget is set). */
const constant = defineEstimator(
  {
    name: 'constant',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    fit: () => ({}),
    methods: (_p, h: { readonly c: number; readonly epochs?: number }) => ({
      predict: (x: TensorLike) => full([asTensor(x).shape[0] ?? 0], h.c + (h.epochs === undefined ? 0 : 1 / h.epochs)),
    }),
  },
  { c: 0 },
)

/** Classifies by a threshold t on the first feature. */
const stump = defineEstimator(
  {
    name: 'stump',
    kind: 'classifier',
    channels: NOTHING_TO_OBSERVE,
    fit: () => ({}),
    methods: (_p, h: { readonly t: number }) => ({
      predict: (rows: TensorLike) => tensor(toFlat(asTensor(rows)).map((v) => (v > h.t ? 1 : 0))),
    }),
  },
  { t: 0.5 },
)

const data = xy(
  Array.from({ length: 60 }, (_, i) => [i]),
  new Array<number>(60).fill(2),
)

describe('search wrappers', () => {
  it('a search whose every candidate fails still ends its run, and says why', () => {
    const broken = defineEstimator(
      {
        name: 'broken',
        kind: 'regressor',
        channels: NOTHING_TO_OBSERVE,
        fit: () => {
          throw new Error('no fit')
        },
        methods: () => ({}),
      },
      { c: 0 },
    )
    const rec = recorder()
    const search = gridSearchCv(broken, { c: [1, 2] }, { metric: meanSquaredError, cv: 2 })
    const parent = startRun(rec, { name: 'caller', seed: null, config: {} })
    expect(() => search.fit(data, { parent })).toThrow(/every candidate failed/)
    // The fit's own run, under the caller's, ends failed with the error.
    const fit = runTree(rec.run())[0]?.children[0]?.run.runId
    expect(rec.events.find((e) => e.type === 'end' && e.runId === fit)).toMatchObject({
      status: 'failed',
      reason: 'search: every candidate failed',
    })
  })
  it('grid search ranks every candidate and refits the best', () => {
    const fitted = gridSearchCv(constant, { c: [0, 1, 2, 3] }, { metric: meanSquaredError, cv: 3 }).fit(data)
    expect(fitted.bestParams).toEqual({ c: 2 })
    expect(fitted.cvResults.rankTestScore).toEqual([4, 2, 1, 2])
    expect(toFlat(fitted.predict?.([[0], [1]]) ?? asTensor([]))[0]).toBe(2)
    const unfitted = gridSearchCv(constant, { c: [1] }, { metric: meanSquaredError, refit: false }).fit(data)
    expect(unfitted.predict).toBeUndefined()
    expect(unfitted.best).toBeUndefined()
    expect(() => gridSearchCv(constant, [], { metric: meanSquaredError })).toThrow(/empty/)
  })
  it('grid search over a space grids it, and the estimator score is the default', () => {
    const fitted = gridSearchCv(constant, { kind: 'dict', spaces: { c: real(0, 4) } }, { cv: 2, points: 5 }).fit(
      xy(
        Array.from({ length: 6 }, (_, i) => [i]),
        [1, 2, 3, 1, 2, 3],
      ),
    )
    expect(fitted.cvResults.params.length).toBe(5)
    expect(fitted.bestParams).toEqual({ c: 2 })
    expect(fitted.studies[0]?.directions).toEqual(['maximize'])
  })
  it('random search is reproducible from its key', () => {
    const search = randomizedSearchCv(constant, { c: real(0, 4) }, { metric: meanSquaredError, cv: 2, nIter: 5 })
    expect(search.fit(data, { key: key(7) }).cvResults.params).toEqual(
      search.fit(data, { key: key(7) }).cvResults.params,
    )
  })
  it('halving with a hyperparameter as the resource', () => {
    const fitted = halvingGridSearchCv(
      constant,
      { c: [0, 1, 2, 3, 4, 5, 6, 7, 8] },
      { metric: meanSquaredError, cv: 2, resource: 'epochs', maxResources: 9 },
    ).fit(data)
    expect(fitted.nResources).toEqual([1, 3, 9])
    expect(fitted.cvResults.params.slice(-1)).toEqual([{ c: 2, epochs: 9 }])
    expect(fitted.bestParams).toEqual({ c: 2, epochs: 9 })
    expect(() =>
      halvingGridSearchCv(constant, { c: [1] }, { metric: meanSquaredError, resource: 'epochs' }).fit(data),
    ).toThrow()
  })
  it('halving random search needs one of its two exhausts', () => {
    expect(() =>
      halvingRandomSearchCv(constant, { c: real(0, 1) }, { metric: meanSquaredError, minResources: 'exhaust' }),
    ).toThrow()
  })
  it('searches are learn estimators: they nest, revive and cross-validate', () => {
    const inner = gridSearchCv(constant, { c: [1, 2] }, { metric: meanSquaredError, cv: 2 })
    expect(isEstimator(inner)).toBe(true)
    const outer = estimatorObjective(() => inner, data, { metric: meanSquaredError, cv: 3 })
    expect(tune(outer, real(0, 1), { nTrials: 1 }).best?.values[0]).toBe(0)
    const fitted = inner.fit(data)
    const revived = inner.revive(fitted.params)
    expect(revived.bestParams).toEqual({ c: 2 })
    expect(toFlat(revived.predict?.([[0]]) ?? asTensor([]))).toEqual([2])
    expect(crossValScore(inner, data, { cv: 2, scoring: 'neg_mean_squared_error' })).toEqual([-0, -0])
  })
  it('classification searches use stratified folds and traces nest', () => {
    const x = Array.from({ length: 24 }, (_, i) => [i / 24])
    const y = x.map(([v]) => ((v ?? 0) > 0.5 ? 1 : 0))
    const rec = recorder()
    const fitted = gridSearchCv(stump, { t: [0.25, 0.5, 0.75] }, { metric: accuracyScore, cv: 4 }).fit(
      xyClasses(x, y),
      { parent: startRun(rec, { name: 'caller', seed: null, config: {} }) },
    )
    expect(fitted.bestParams).toEqual({ t: 0.5 })
    expect(fitted.kind).toBe('classifier')
    // Under the caller: the fit's run, the search under it, its study, and a run per candidate under that.
    expect(runTree(rec.run())[0]?.children[0]?.children[0]?.children[0]?.children.length).toBe(3)
  })
})

describe('a search over a space with a solver choice', () => {
  type Model = ReturnType<typeof linearModel>
  // A ridge model that notes the solver each of its fits ran ('auto' would pick cholesky here).
  const spied = (ran: string[], estimator: Model = linearModel({ alpha: 0.01 })): Model => ({
    ...estimator,
    with: (changes) => spied(ran, estimator.with(changes)),
    fit: (rows, o) => {
      const fitted = estimator.fit(rows, o)
      ran.push((fitted.params as unknown as { solver: string }).solver)
      return fitted
    },
  })
  const space = dict({ solver: union({ irls: dict({}), newton: dict({}), lbfgs: dict({}) }) })
  const x = Array.from({ length: 24 }, (_, i) => [i / 24, ((i * 7) % 24) / 24])
  const data = { x, y: x.map(([a, b]) => 2 * (a ?? 0) - (b ?? 0) + 1) }
  const options = { cv: 2, metric: meanSquaredError }

  it.each([
    ['grid', (e: Model) => gridSearchCv(e, space, options)],
    ['randomised', (e: Model) => randomizedSearchCv(e, space, { ...options, nIter: 8 })],
    ['halving grid', (e: Model) => halvingGridSearchCv(e, space, options)],
    ['halving random', (e: Model) => halvingRandomSearchCv(e, space, { ...options, nCandidates: 8 })],
  ])('%s search runs the solvers of its candidates', (_name, search) => {
    const ran: string[] = []
    const fitted = search(spied(ran)).fit(data, { key: key(3) })
    const kinds = fitted.cvResults.params.map((p) => (p as { solver: { kind: string } }).solver.kind)
    expect(new Set(kinds).size).toBeGreaterThan(1)
    expect(new Set(ran)).toEqual(new Set(kinds))
  })

  it('refuses a dotted name that no step takes', () => {
    expect(() => gridSearchCv(linearModel(), { 'solver.kind': ['newton'] }, options)).toThrow(
      /nothing reads 'solver.kind'/,
    )
  })
})
