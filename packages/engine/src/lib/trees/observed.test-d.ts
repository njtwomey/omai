/**
 * What a grower run by `observedRun` gives back, `tree/search` (written once, as the run ends) included.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { type Algorithm, observedRun } from '../trace/index.ts'
import { TREE_GROW } from './channels.ts'
import type { growTreeAlgorithm } from './grow.ts'
import type { SplitSearchNode } from './search.ts'

describe('the split search of a plain grower', () => {
  it('has its type', () => {
    const grower = {} as ReturnType<typeof growTreeAlgorithm>
    const out = observedRun(grower, TREE_GROW, { 'tree/search': true }, { maxSteps: 1 })
    expectTypeOf(out.observed['tree/search']).toEqualTypeOf<SplitSearchNode>()
    // @ts-expect-error not switched on
    out.observed['tree/leaves']
    expectTypeOf(grower).toExtend<Algorithm<unknown>>()
  })
})
