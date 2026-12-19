import { describe, expect, it } from 'vitest'
import type { Estimator } from '../../estimator/estimator.ts'
import { linearModel } from '../../linear/index.ts'
import { key, normal } from '../../random/index.ts'
import { dict, union } from '../../space/index.ts'
import { toArray } from '../../tensor/index.ts'
import { pipeline } from '../compose.ts'
import { validationCurve } from './cross-validation.ts'
import { gridSearchCV, randomizedSearchCV } from './search.ts'

const x = toArray(normal(key(1), [20, 2])) as number[][]
const data = { x, y: x.map(([a, b]) => 2 * (a ?? 0) - (b ?? 0) + 1) }
const solvers = union({ irls: dict({}), newton: dict({}), lbfgs: dict({}) })
const options = { cv: 2, key: key(3) }
const drawn = (params: readonly Readonly<Record<string, unknown>>[], name: string): string[] =>
  params.map((p) => (p[name] as { kind: string }).kind)

/** A ridge model that notes the solver each of its fits ran ('auto' would pick cholesky here). */
function spied(ran: string[], estimator: Estimator = linearModel({ alpha: 0.01 })): Estimator {
  return {
    ...estimator,
    with: (changes) => spied(ran, estimator.with(changes)),
    fit: (rows, o) => {
      const fitted = estimator.fit(rows, o)
      ran.push((fitted.params as unknown as { solver: string }).solver)
      return fitted
    },
  }
}

describe('a search over a space with a solver choice', () => {
  it('randomised search fits each candidate, and the refit, with the solver it drew', () => {
    const ran: string[] = []
    const r = randomizedSearchCV(spied(ran), dict({ solver: solvers }), data, { ...options, nIter: 6 })
    const kinds = drawn(r.params, 'solver')
    expect(new Set(kinds).size).toBeGreaterThan(1)
    const best = (r.bestParams['solver'] as { kind: string }).kind
    expect(ran).toEqual([...kinds.flatMap((k) => [k, k]), best])
    expect(r.exposition[0]).toMatchObject({ kind: 'searchTrials', parameters: ['solver.kind'] })
  })

  it('grid search fits each candidate with its solver', () => {
    const ran: string[] = []
    const grid = { solver: [{ kind: 'newton' }, { kind: 'lbfgs' }] }
    gridSearchCV(spied(ran), grid, data, { ...options, refit: false })
    expect(ran).toEqual(['newton', 'newton', 'lbfgs', 'lbfgs'])
  })

  it('keeps the solver of a pipeline step whole', () => {
    const ran: string[] = []
    const space = dict({ model: dict({ solver: solvers }) })
    const r = randomizedSearchCV(pipeline([['model', spied(ran)]]), space, data, { ...options, nIter: 4, refit: false })
    expect(ran).toEqual(drawn(r.params, 'model.solver').flatMap((k) => [k, k]))
  })

  it('refuses a dotted name that no step takes, rather than searching nothing', () => {
    const plain = { 'solver.kind': ['newton'] }
    const nested = { 'model.solver.kind': ['newton'] }
    expect(() => gridSearchCV(linearModel(), plain, data, options)).toThrow(/nothing reads 'solver.kind'/)
    expect(() => gridSearchCV(pipeline([['model', linearModel()]]), nested, data, options)).toThrow(
      /nothing reads 'solver.kind'/,
    )
  })
})

describe('a validation curve over a name with a dot', () => {
  const kinds = [{ kind: 'newton' }, { kind: 'lbfgs' }]

  it('fits each value of a solver given whole, or through a composite to its step', () => {
    const ran: string[] = []
    validationCurve(spied(ran), data, 'solver', kinds, options)
    expect(ran).toEqual(['newton', 'newton', 'lbfgs', 'lbfgs'])
    const through: string[] = []
    validationCurve(pipeline([['model', spied(through)]]), data, 'model.solver', kinds, options)
    expect(through).toEqual(['newton', 'newton', 'lbfgs', 'lbfgs'])
  })

  it('refuses one that no step takes, rather than scoring every value alike', () => {
    for (const [estimator, name] of [
      [linearModel(), 'solver.kind'],
      [pipeline([['model', linearModel()]]), 'model.solver.kind'],
    ] as const) {
      expect(() => validationCurve(estimator, data, name, ['newton'], options)).toThrow(/nothing reads 'solver.kind'/)
    }
  })
})
