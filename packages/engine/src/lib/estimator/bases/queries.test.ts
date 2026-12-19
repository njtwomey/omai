import { describe, expect, it } from 'vitest'
import { type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import { type ChannelTable, onceChannel, readChannel, valueTypes } from '../../trace/index.ts'
import { modelQuery } from './observed.ts'

// A query's tape is written through the table's writer, as a fit's is (finding F4 of the December 2026 review): a
// family is one path per name, so every channel reads back as the query observed it.

type Q = {
  readonly 'q/out': Tensor
  readonly 'q/named/*': Readonly<Record<string, Tensor>>
  readonly 'q/pair': { readonly a: Tensor; readonly b: Tensor }
}

const table = {
  'q/out': onceChannel('a tensor', valueTypes.float64(['n'])),
  'q/named/*': onceChannel('named tensors', valueTypes.map(valueTypes.float64(['n']))),
  'q/pair': onceChannel(
    'a record of tensors',
    valueTypes.record({ a: valueTypes.float64(['n']), b: valueTypes.float64(['n']) }),
  ),
} as unknown as ChannelTable<Q>

const values = {
  'q/out': tensor([1, 2]),
  'q/named/*': { first: tensor([1, 2]), second: tensor([3, 4]) },
  'q/pair': { a: tensor([5]), b: tensor([6]) },
}

const chain = () => ({
  channels: Object.fromEntries(Object.entries(values).map(([k, v]) => [k, () => v])),
  answers: {},
})

describe('the tape of a query', () => {
  it('reads back every channel, a family one name at a time', () => {
    const query = modelQuery('probe', table as never, 'all' as never, chain as never)(tensor([[0]]))
    const named = readChannel(query.run, table, 'q/named/*') as Readonly<Record<string, Tensor>>
    expect(Object.keys(named).sort()).toEqual(['first', 'second'])
    expect(toFlat(named['second'] as Tensor)).toEqual([3, 4])
    expect(toFlat(readChannel(query.run, table, 'q/out') as Tensor)).toEqual([1, 2])
    const pair = readChannel(query.run, table, 'q/pair') as { readonly a: Tensor; readonly b: Tensor }
    expect(toFlat(pair.b)).toEqual([6])
    expect(query.run.events.at(-1)).toMatchObject({ type: 'end', status: 'completed' })
  })
})
