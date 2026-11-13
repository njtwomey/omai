// The report on how a program reads its discrete values: smooth uses pass, an index or a step is named with its site and
// operation, a discrete site of another family is listed, and a program that fails on a relaxed value says so.
import { describe, expect, it } from 'vitest'
import { bernoulli, categorical, normal, oneHotCategorical, poisson } from '../../../dists/index.ts'
import { cast, greater, mul, oneHot, sum, take, tensor, where } from '../../../tensor/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { relaxationReport } from './relaxation-check.ts'

const uses = (m: Model): string[] => relaxationReport(m).uses.map((u) => `${u.site}:${u.operation}:${u.kind}`)

describe('a smooth use of a discrete value', () => {
  it('passes for a Bernoulli used as a number', () => {
    const r = relaxationReport(() => {
      const z = sample('z', bernoulli({ probs: 0.3 }))
      observe('y', normal(mul(z, 2), 1), 1)
    })
    expect(r).toEqual({ sites: ['z'], unsupported: [], uses: [] })
  })

  it('passes for a one-hot categorical contracted with a vector, under a plate', () => {
    const r = relaxationReport(() => {
      plate('n', 3, () => {
        const z = sample('z', oneHotCategorical({ probs: [0.3, 0.7] }))
        observe('y', normal(sum(mul(z, tensor([0, 2])), -1), 1), [1, 2, 3])
      })
    })
    expect(r.uses).toEqual([])
    expect(r.error).toBeUndefined()
  })
})

describe('a use that has no relaxed meaning', () => {
  it('names an index: the value gathers from a table', () => {
    expect(
      uses(() => {
        const z = sample('z', bernoulli({ probs: 0.3 }))
        observe('y', normal(take(tensor([0, 2]), z), 1), 1)
      }),
    ).toContain('z:take:index')
  })

  it('names an index through a one-hot site too', () => {
    expect(
      uses(() => {
        const z = sample('z', oneHotCategorical({ probs: [0.3, 0.7] }))
        observe('y', normal(take(tensor([0, 2]), z), 1), 1)
      }),
    ).toContain('z:take:index')
  })

  it('names a cast to an integer as an index', () => {
    expect(
      uses(() => {
        const z = sample('z', bernoulli({ probs: 0.3 }))
        observe('y', normal(sum(mul(oneHot(cast(z, 'int32'), 2), tensor([0, 2]))), 1), 1)
      }),
    ).toContain('z:cast:index')
  })

  it('names a step: a comparison', () => {
    expect(
      uses(() => {
        const z = sample('z', bernoulli({ probs: 0.3 }))
        observe('y', normal(where(greater(z, 0.5), 2, 0), 1), 1)
      }),
    ).toEqual(['z:gt:step'])
  })
})

describe('a discrete site that is not a Bernoulli or one-hot', () => {
  it('is listed with its family, an integer categorical among them', () => {
    const r = relaxationReport(() => {
      const z = sample('z', categorical({ probs: [0.3, 0.7] }))
      sample('k', poisson(3))
      observe('y', normal(z, 1), 1)
    })
    expect(r.sites).toEqual([])
    expect(r.unsupported).toEqual([
      { site: 'z', family: 'categorical' },
      { site: 'k', family: 'poisson' },
    ])
  })

  it('does not hide a Bernoulli beside it', () => {
    const r = relaxationReport(() => {
      sample('z', categorical({ probs: [0.3, 0.7] }))
      sample('b', bernoulli({ probs: 0.3 }))
    })
    expect(r.sites).toEqual(['b'])
    expect(r.unsupported).toEqual([{ site: 'z', family: 'categorical' }])
  })
})

describe('a program with no discrete site', () => {
  it('has nothing to report', () => {
    expect(relaxationReport(() => observe('y', normal(0, 1), 1))).toEqual({ sites: [], unsupported: [], uses: [] })
  })
})
