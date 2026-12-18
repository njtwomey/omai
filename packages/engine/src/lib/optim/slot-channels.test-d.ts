/**
 * A slotted model with a table names its channels in its type; one with a plain schema declares any name.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { type Algorithm, type ChannelTable, observedRun, type RealSteps } from '../trace/index.ts'
import { type SlotSpec, type SlotState, type SlottedSpec, slotAlgorithm, slotChannels, slotted } from './slot.ts'

interface Chosen {
  readonly loss: RealSteps
}

describe('a slotted model', () => {
  const table = {} as ChannelTable<Chosen>
  const run = { maxSteps: 1 }

  it('names its channels and the solver’s', () => {
    const algorithm = slotAlgorithm<SlotState, unknown, Chosen>({} as SlotSpec<SlotState, unknown, Chosen>)
    const out = observedRun(algorithm, slotChannels(table), 'all', run)
    expectTypeOf(out.observed.loss).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed.gradNorm).toEqualTypeOf<RealSteps>()
    // @ts-expect-error not a channel of it
    out.observed.accuracy
    // @ts-expect-error the table without the solver's channels is not its table
    observedRun(algorithm, table, 'all', run)
  })

  it('refuses an observe that reports a number it has no channel for', () => {
    const spec = {} as SlottedSpec<SlotState, Chosen>
    slotted<SlotState, Chosen>({
      ...spec,
      // @ts-expect-error `accuracy` is not in the table
      observe: () => ({ metrics: { accuracy: 1 } }),
    })
  })

  it('declares any name without a table, as before', () => {
    expectTypeOf(slotAlgorithm<SlotState>({} as SlotSpec<SlotState>)).toEqualTypeOf<Algorithm<SlotState>>()
  })
})
