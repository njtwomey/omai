/**
 * The mandate of typed channels for inference methods, as the compiler holds it: a method is declared with the table of
 * what a run can report, and a name the table does not have cannot be asked for.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { dict } from '../../space/index.ts'
import { type ChannelTable, type RealSteps, scalar, stepChannels } from '../../trace/index.ts'
import { defineInferenceMethod, type InferenceMethod } from './method.ts'

const counting: InferenceMethod<number, Record<string, never>, 'n'> = {
  name: 'count',
  family: 'exact',
  description: 'counts steps',
  config: dict({}),
  make: () => ({ name: 'count', config: {}, init: () => 0, step: (s: number) => s + 1 }),
  contract: { n: scalar() },
}

const counted: ChannelTable<{ readonly n: RealSteps }> = { n: stepChannels.real('the step counted') }

describe('an inference method', () => {
  it('cannot be declared without its channels', () => {
    // @ts-expect-error the channel table is required
    defineInferenceMethod(counting)
    expectTypeOf(defineInferenceMethod(counting, counted).channels.fit).toHaveProperty('n')
  })

  it('takes only the names it lists', () => {
    const method = defineInferenceMethod(counting, counted)
    method.withObservables({ fit: { n: true } })
    // @ts-expect-error not a channel of the method
    method.withObservables({ fit: { m: true } })
  })
})
