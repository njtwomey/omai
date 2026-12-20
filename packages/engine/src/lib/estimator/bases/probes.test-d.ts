// The compile-time behaviour of probes: a probe of the table takes its own arguments and returns its own type; any
// other derived path takes JSON, as before.

import { describe, expectTypeOf, it } from 'vitest'
import { quantileForest, randomForestClassifier } from '../../ensembles/index.ts'
import type { DecisionSurface, TreeRecord } from '../../exposition/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'

const data = { x: [[0], [1]], y: [0, 1] }

describe('typed probes', () => {
  it('types the kind probes and model/params of a library model', () => {
    const s = decisionTreeClassifier().session(data)
    expectTypeOf(
      s.probe(0, 'model/decision-surface', { resolution: 50, features: [0, 1] }),
    ).toEqualTypeOf<DecisionSurface>()
    expectTypeOf(s.probe(0, 'model/predictions')).toEqualTypeOf<number[]>()
    expectTypeOf(s.fork(0).probe(0, 'model/decision-surface')).toEqualTypeOf<DecisionSurface>()
    // A model's own probes are typed as the kind's are.
    expectTypeOf(s.probe(0, 'model/structure')).toEqualTypeOf<TreeRecord>()
    expectTypeOf(s.probe(0, 'model/importances')).toEqualTypeOf<number[]>()
    // and a forest's, the quantile forest's too
    const forest = randomForestClassifier().session(data)
    expectTypeOf(forest.probe(0, 'model/proximity')).toEqualTypeOf<number[][]>()
    expectTypeOf(forest.probe(0, 'model/importances')).toEqualTypeOf<number[]>()
    expectTypeOf(quantileForest().session(data).probe(0, 'model/importances')).toEqualTypeOf<number[]>()
  })

  it('refuses a misspelt argument, an argument of a probe that takes none, and a path that is not there', () => {
    const s = decisionTreeClassifier().session(data)
    // @ts-expect-error misspelt
    s.probe(0, 'model/decision-surface', { resolutoin: 50 })
    // @ts-expect-error a number, not a string
    s.probe(0, 'model/decision-surface', { resolution: 'fifty' })
    // @ts-expect-error takes no arguments
    s.probe(0, 'model/predictions', { resolution: 50 })
    // @ts-expect-error a model's own probe that takes none
    s.probe(0, 'model/structure', { any: 1 })
    // @ts-expect-error not a path of the model
    s.probe(0, 'model/decision-surfaces')
  })
})
