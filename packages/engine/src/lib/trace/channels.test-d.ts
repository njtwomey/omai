import { describe, expectTypeOf, it } from 'vitest'
import { type Tensor, tensor } from '../tensor/index.ts'
import { type ChannelChoices, type ChannelWriter, type Chosen, readChannel } from './channels.ts'
import type { Run } from './events.ts'
import {
  type ChannelTable,
  type FlagSteps,
  onceChannel,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
  type Written,
} from './shapes.ts'

type Split =
  | { readonly node: number; readonly leaf: true }
  | { readonly node: number; readonly leaf: false; readonly feature: number }

interface Node {
  readonly rows: Tensor<'int32'>
  readonly scores: Tensor<'float64'> | null
  readonly chosen: { readonly feature: number } | null
  readonly left: Node | null
}

interface Values {
  'm/neighbours': { readonly indices: Tensor<'int32'>; readonly distances: Tensor<'float64'>; readonly note?: number }
  'm/split': Stepped<readonly Split[]>
  'm/leaves': Stepped<Tensor<'int32'>>
  'm/tree': Node
}

const neighbours = valueTypes.record({
  indices: valueTypes.int32(['queries', 'k']),
  distances: valueTypes.float64(['queries', 'k']),
  note: valueTypes.optional(valueTypes.integer()),
})
const split = valueTypes.either(
  'leaf',
  valueTypes.record({ node: valueTypes.integer(), leaf: valueTypes.flag() }),
  valueTypes.record({ node: valueTypes.integer(), leaf: valueTypes.flag(), feature: valueTypes.integer() }),
)
const node = valueTypes.record({
  rows: valueTypes.int32(['n']),
  scores: valueTypes.nullable(valueTypes.float64(['n', 'features'])),
  chosen: valueTypes.nullable(valueTypes.record({ feature: valueTypes.integer() })),
  left: valueTypes.nullable(valueTypes.self()),
})

const table: ChannelTable<Values> = {
  'm/neighbours': onceChannel('the nearest', neighbours),
  'm/split': stepChannel('the node decided', split),
  'm/leaves': stepChannel('leaves so far', valueTypes.integer()),
  'm/tree': onceChannel('the search', node),
}

describe('channel declarations', () => {
  it('rejects a description that does not fit its type', () => {
    const bad: ChannelTable<{ 'a/x': Tensor<'int32'> }> = {
      // @ts-expect-error a float tensor declared for an int32 channel
      'a/x': onceChannel('x', valueTypes.float64(['n'])),
    }
    const missing: ChannelTable<{ 'a/r': { readonly i: number; readonly j: number } }> = {
      // @ts-expect-error the field j is not declared
      'a/r': onceChannel('r', valueTypes.record({ i: valueTypes.integer() })),
    }
    const series: ChannelTable<{ 'a/n': Stepped<Tensor<'int32'>> }> = {
      // @ts-expect-error a series is not written once
      'a/n': onceChannel('n', valueTypes.integer()),
    }
    const extra: ChannelTable<{ 'a/r': { readonly i: number } }> = {
      // @ts-expect-error the field j is not in the type
      'a/r': onceChannel('r', valueTypes.record({ i: valueTypes.integer(), j: valueTypes.integer() })),
    }
    // @ts-expect-error a channel is missing
    const absent: ChannelTable<{ 'a/x': number; 'a/y': number }> = { 'a/x': onceChannel('x', valueTypes.real()) }
    void [bad, missing, extra, series, absent]
  })

  it('checks what a writer writes', () => {
    const write = (() => undefined) as ChannelWriter<Values>
    write('m/leaves', () => 3)
    write('m/split', () => ({ node: 0, leaf: false, feature: 1 }))
    write('m/neighbours', () => ({ indices: tensor([1], { dtype: 'int32' }), distances: tensor([1]) }))
    // @ts-expect-error no such channel
    write('m/leave', () => 3)
    // @ts-expect-error floats where indices go
    write('m/neighbours', () => ({ indices: tensor([0.5]), distances: tensor([1]) }))
    // @ts-expect-error a field is missing
    write('m/split', () => ({ node: 0, leaf: false }))
    expectTypeOf<Written<Values['m/leaves']>>().toEqualTypeOf<number>()
    expectTypeOf<Written<Values['m/split']>>().toEqualTypeOf<Split>()
  })

  it('gives the channels chosen, with their types', () => {
    expectTypeOf<keyof Chosen<Values, Record<never, never>>>().toEqualTypeOf<never>()
    expectTypeOf<Chosen<Values, 'all'>>().toEqualTypeOf<Values>()
    const on = {} as Chosen<Values, { 'm/tree': true; 'm/leaves': false }>
    expectTypeOf(on['m/tree']).toEqualTypeOf<Node>()
    // @ts-expect-error switched off
    on['m/leaves']
    // @ts-expect-error not switched on
    on['m/split']
    const maybe = {} as Chosen<Values, { 'm/tree': boolean }>
    expectTypeOf(maybe['m/tree']).toEqualTypeOf<Node | undefined>()
    const wide = {} as Chosen<Values, Exclude<ChannelChoices<Values>, 'all'>>
    expectTypeOf(wide['m/tree']).toEqualTypeOf<Node | undefined>()
  })

  it('types a flag per step as the boolean tensor it is read back as', () => {
    expectTypeOf<Written<FlagSteps>>().toEqualTypeOf<boolean>()
    const flags: ChannelTable<{ 'm/ok': FlagSteps }> = { 'm/ok': stepChannels.flag('accepted') }
    expectTypeOf(() => readChannel({} as Run, flags, 'm/ok').values).returns.toEqualTypeOf<Tensor<'bool'>>()
    const list: ChannelTable<{ 'm/ok': Stepped<readonly boolean[]> }> = {
      // @ts-expect-error a flag per step is read back as a tensor, so no description fits a list of booleans
      'm/ok': stepChannel('accepted', valueTypes.flag()),
    }
    void list
  })

  it('reads a channel back with its type', () => {
    const run = {} as Run
    expectTypeOf(() => readChannel(run, table, 'm/tree')).returns.toEqualTypeOf<Node>()
    expectTypeOf(() => readChannel(run, table, 'm/leaves')).returns.toEqualTypeOf<Stepped<Tensor<'int32'>>>()
    // @ts-expect-error no such channel
    void (() => readChannel(run, table, 'm/nothing'))
  })
})
