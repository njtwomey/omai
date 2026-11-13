// Constrained and unconstrained values do not mix: the brand is in the type only, and a plain tensor is neither until it is said.
import { describe, expectTypeOf, it } from 'vitest'
import type { Tensor } from '../../../tensor/index.ts'
import { type GuideParams, toRecord } from './guide-params.ts'
import { asConstrained, asUnconstrained, type Constrained, type Unconstrained } from './spec.ts'

declare const plain: Tensor
declare const constrainedParams: GuideParams<'constrained'>
declare const unconstrainedParams: GuideParams<'unconstrained'>

describe('the scales of a guide parameter in the type', () => {
  it('tags a tensor with the scale it is on, and nothing else', () => {
    expectTypeOf(asConstrained(plain)).toExtend<Constrained<Tensor>>()
    expectTypeOf(asConstrained(plain)).toExtend<Tensor>()
    expectTypeOf(asUnconstrained(plain)).toExtend<Unconstrained<Tensor>>()
    // @ts-expect-error a constrained tensor is not an unconstrained one
    const mixed: Unconstrained<Tensor> = asConstrained(plain)
    // @ts-expect-error a plain tensor is neither until it is said
    const unsaid: Constrained<Tensor> = plain
    void mixed
    void unsaid
  })

  it('keeps the scale of a whole value, so a constrained one is not given where an unconstrained one is wanted', () => {
    const take = (_p: GuideParams<'unconstrained'>): void => undefined
    take(unconstrainedParams)
    // @ts-expect-error constrained parameters where unconstrained ones are wanted
    take(constrainedParams)
    expectTypeOf(toRecord(constrainedParams)).toEqualTypeOf<Record<string, Constrained<Tensor>>>()
  })
})
