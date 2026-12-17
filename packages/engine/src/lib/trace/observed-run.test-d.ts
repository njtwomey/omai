/**
 * What `observedRun` accepts: a table of exactly the names an algorithm declares, a name ending in `*` standing for the
 * paths under it.
 */

import { describe, expectTypeOf, it } from 'vitest'
import type { Tensor } from '../tensor/index.ts'
import type { Algorithm } from './algorithm.ts'
import { observedRun } from './observed-run.ts'
import { type ChannelTable, type RealSteps, type Stepped, stepChannel, stepChannels, valueTypes } from './shapes.ts'

interface Fit {
  readonly loss: RealSteps
  readonly 'params.*': Stepped<readonly Readonly<Record<string, Tensor<'float64'>>>[]>
}

const table: ChannelTable<Fit> = {
  loss: stepChannels.real('the loss'),
  'params.*': stepChannel('each leaf', valueTypes.map(valueTypes.float64(['...']))),
}

const run = { maxSteps: 1 }

describe('the names of a table and of an algorithm', () => {
  it('match a family of paths by its template', () => {
    const fit = {} as Algorithm<number, 'loss' | `params.${string}`>
    const starred = {} as Algorithm<number, 'loss' | 'params.*'>
    const out = observedRun(fit, table, { loss: true, 'params.*': true }, run)
    expectTypeOf(out.observed.loss).toEqualTypeOf<RealSteps>()
    observedRun(starred, table, { loss: true }, run)
    // @ts-expect-error not a channel of it
    observedRun(fit, table, { los: true }, run)
  })

  it('differ when a family or a name is missing', () => {
    const some = {} as Algorithm<number, 'loss' | 'params.w'>
    const more = {} as Algorithm<number, 'loss' | 'params.*' | 'step'>
    // @ts-expect-error the algorithm declares one leaf, not the family
    observedRun(some, table, { loss: true }, run)
    // @ts-expect-error the table lacks `step`
    observedRun(more, table, { loss: true }, run)
  })

  it('never match an algorithm that declares no names', () => {
    const any = {} as Algorithm<number>
    // @ts-expect-error any path may be written
    observedRun(any, table, { loss: true }, run)
  })
})
