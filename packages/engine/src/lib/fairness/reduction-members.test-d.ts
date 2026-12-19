/**
 * The members of the two reductions read as the estimator's own fitted model, or as the constant that stands in for one.
 */

import { describe, expectTypeOf, it } from 'vitest'
import type { Fitted } from '../estimator/index.ts'
import { decisionTreeClassifier, type SplitSearchNode } from '../trees/index.ts'
import {
  type ConstantMember,
  exponentiatedGradientReduction,
  gridReduction,
  type ReductionData,
  type ReductionMember,
} from './in-processing.ts'

describe('the members of a reduction', () => {
  const data = {} as ReductionData
  const tree = decisionTreeClassifier().withObservables({ fit: { 'tree/search': true } })

  it('keep the estimator’s channels, unless they are the constant', () => {
    const [member] = exponentiatedGradientReduction(tree, data).members
    if (member === undefined) return
    expectTypeOf(member.observed?.['tree/search']).toEqualTypeOf<SplitSearchNode | undefined>()
    // @ts-expect-error not switched on
    member.observed?.['tree/leaves']
    const [point] = gridReduction(tree, data)
    expectTypeOf(point?.fitted.observed?.['tree/search']).toEqualTypeOf<SplitSearchNode | undefined>()
    expectTypeOf<ConstantMember>().toExtend<Fitted>()
  })

  it('are fitted models for an estimator of an unknown kind', () => {
    expectTypeOf<ReductionMember>().toExtend<Fitted>()
  })
})
