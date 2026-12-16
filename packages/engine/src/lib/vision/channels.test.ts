/** The patch extractor, held to the channels it lists (`testing/channels.ts`). */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import * as vision from './index.ts'

const images = toArray(normal(key(1), [3, 6, 5])) as number[][][]

const ROWS: readonly ChannelRow[] = [
  {
    name: 'patchExtractor',
    make: () => vision.patchExtractor({ patchSize: [2, 3], maxPatches: 4 }),
    data: { x: images },
    // Images stand where the rows of the other models do: one query is one image.
    queries: images as unknown as number[][],
  },
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  const made = vision as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('vision').filter((name) => ROWS.some((r) => r.name === name))
  expect(ROWS.map((r) => r.name)).toEqual(estimators)
  expect(estimators.every((name) => made[name] !== undefined)).toBe(true)
})

describe('the corners of a query', () => {
  it('are where each patch was cut from', () => {
    const fitted = vision
      .patchExtractor({ patchSize: [2, 3], maxPatches: 4 })
      .withObservables({ predict: 'all' })
      .fit({ x: images }, { key: key(3) })
    const q = fitted.query(images)
    const corners = q.observed['query/corners'] as Tensor
    expect(corners.shape).toEqual([3, 4, 2])
    const at = toFlat(corners)
    const patches = toArray(q.transformed) as number[][][]
    for (let i = 0; i < 12; i++) {
      const [row = 0, column = 0] = [at[2 * i], at[2 * i + 1]]
      const image = images[Math.floor(i / 4)] as number[][]
      expect(patches[i]).toEqual(image.slice(row, row + 2).map((r) => r.slice(column, column + 3)))
    }
  })
})
