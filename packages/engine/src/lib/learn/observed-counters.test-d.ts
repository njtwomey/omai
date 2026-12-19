/**
 * The progress counters of the two plain algorithms the reductions and the memory learners are built on.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { type CountSteps, observedRun } from '../trace/index.ts'
import { rowsAlgorithm } from './_classify.ts'
import type { stagedAlgorithm } from './_staged.ts'
import { problemCounterChannels, rowsCounterChannels } from './channels.ts'

describe('the progress counters', () => {
  it('are typed by observedRun', () => {
    const rows = observedRun(rowsAlgorithm('rows', 2), rowsCounterChannels, { rows: true }, { maxSteps: 1 })
    expectTypeOf(rows.observed.rows).toEqualTypeOf<CountSteps>()
    const staged = {} as ReturnType<typeof stagedAlgorithm<null>>
    const problems = observedRun(staged, problemCounterChannels, 'all', { maxSteps: 1 })
    expectTypeOf(problems.observed.problems).toEqualTypeOf<CountSteps>()
    // @ts-expect-error not a counter of it
    observedRun(staged, rowsCounterChannels, 'all', { maxSteps: 1 })
  })
})
