/**
 * What `observedRun` accepts: a table of exactly the names an algorithm declares, a name ending in `*` standing for the
 * paths under it.
 */

import { describe, expectTypeOf, it } from 'vitest'
import type { Tensor } from '../tensor/index.ts'
import type { Algorithm, Observation } from './algorithm.ts'
import { type ObservationOf, observedRun } from './observed-run.ts'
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

describe('what an annotated observe may report', () => {
  type Edge = { readonly id: number }
  interface Seen {
    readonly loss: RealSteps
    readonly 'params.*': Fit['params.*']
    readonly message: Stepped<readonly Edge[]>
  }
  const w = {} as Tensor<'float64'>
  const see = (_: ObservationOf<Seen>): void => {}

  it('takes a member of a family, an edge of a message and a frame', () => {
    see({ metrics: { loss: 1 }, tensors: { 'params.w': { role: 'param', value: w } } })
    see({ messages: [{ kind: 'message', from: 'f', to: 'x', payload: { id: 1 } }], frame: { any: true } })
  })

  it('is an observation an algorithm can report, families and all', () => {
    expectTypeOf<ObservationOf<Seen>>().toExtend<Observation>()
  })

  it('refuses a name, a kind or a payload the table does not have', () => {
    // @ts-expect-error not a channel
    see({ metrics: { los: 1 } })
    // @ts-expect-error a number channel reported as a tensor
    see({ tensors: { loss: { role: 'state', value: w } } })
    // @ts-expect-error the payload of another shape
    see({ messages: [{ kind: 'message', payload: { id: 'one' } }] })
  })
})
