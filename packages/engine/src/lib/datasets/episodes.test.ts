import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { arange, reshape, toFlat, type Value } from '../tensor/index.ts'
import { episodeSampler, fewShotEpisode, fewShotEpisodes } from './episodes.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
// 5 classes labelled 10, 20, ..., 50 with 6 rows each; the input of a row is its index, so a row's class is recoverable.
const labels = [10, 20, 30, 40, 50].flatMap((c) => [c, c, c, c, c, c])
const data = { x: reshape(arange(30), [30, 1]), y: labels }
const classOf = (row: number): number => labels[row] ?? Number.NaN

describe('fewShotEpisode', () => {
  const e = fewShotEpisode(data, { ways: 3, shots: 2, queries: 3, key: key(1) })

  it('has ways * shots support rows and ways * queries query rows, ordered by class', () => {
    expect(e.support.x.shape).toEqual([6, 1])
    expect(e.query.x.shape).toEqual([9, 1])
    expect(flat(e.support.y)).toEqual([0, 0, 1, 1, 2, 2])
    expect(flat(e.query.y)).toEqual([0, 0, 0, 1, 1, 1, 2, 2, 2])
  })

  it('draws distinct classes and every row at most once, each with its own class', () => {
    expect(new Set(e.classes).size).toBe(3)
    const rows = [...flat(e.support.x), ...flat(e.query.x)]
    expect(new Set(rows).size).toBe(15)
    const episodeLabels = [...flat(e.support.y), ...flat(e.query.y)]
    for (const [i, row] of rows.entries()) expect(classOf(row)).toBe(e.classes[episodeLabels[i] ?? 0])
  })

  it('is determined by the key and varies with it', () => {
    const again = fewShotEpisode(data, { ways: 3, shots: 2, queries: 3, key: key(1) })
    expect(flat(again.support.x)).toEqual(flat(e.support.x))
    const classes = new Set(
      Array.from({ length: 8 }, (_, i) => fewShotEpisode(data, { ways: 3, shots: 2, key: key(i) }).classes.join()),
    )
    expect(classes.size).toBeGreaterThan(1)
  })

  it('uses as many queries as shots by default and refuses what the data cannot give', () => {
    expect(fewShotEpisode(data, { ways: 2, shots: 2, key: key(0) }).query.x.shape).toEqual([4, 1])
    expect(() => fewShotEpisode(data, { ways: 6, shots: 1, key: key(0) })).toThrow(/6 ways from 5 classes/)
    expect(() => fewShotEpisode(data, { ways: 2, shots: 4, queries: 4, key: key(0) })).toThrow(/fewer than/)
  })
})

describe('fewShotEpisodes and episodeSampler', () => {
  it('make a list of different episodes and a key-to-episode sampler', () => {
    const list = fewShotEpisodes(data, { ways: 2, shots: 1, queries: 1, count: 4, key: key(0) })
    expect(list).toHaveLength(4)
    expect(new Set(list.map((e) => flat(e.support.x).join())).size).toBeGreaterThan(1)
    const sample = episodeSampler(data, { ways: 2, shots: 1, queries: 1 })
    expect(flat(sample(key(3)).support.x)).toEqual(flat(sample(key(3)).support.x))
  })
})
