import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { toArray } from '../tensor/index.ts'
import { replyPreferences } from './replies.ts'

describe('replyPreferences', () => {
  const made = generate(replyPreferences, { knobs: { prompts: 16, replies: 5, pairs: 2000 } })
  const { data } = made
  const reward = (made.truth as { extra: { reward: number[][] } }).extra.reward.flat()
  const pairs = toArray(data.participants) as [number, number][]

  it('pairs two different replies to the same request', () => {
    expect(data.participants.shape).toEqual([32_000, 2])
    expect(pairs.every(([w, l]) => w !== l && Math.floor(w / 5) === Math.floor(l / 5))).toBe(true)
    expect(data.playerNames).toHaveLength(80)
    expect(data.replies.every((list) => new Set(list).size === 5)).toBe(true)
  })

  it('judges by the Bradley-Terry model: the reply ahead by a margin wins that share of its meetings', () => {
    // Over the pairs of each reward margin, the share won by the better reply is sigmoid(margin / temperature).
    for (const margin of [0.5, 1, 2]) {
      const met = pairs.filter(([w, l]) => Math.abs((reward[w] as number) - (reward[l] as number)) === margin)
      const better = met.filter(([w, l]) => (reward[w] as number) > (reward[l] as number))
      expect(met.length).toBeGreaterThan(1000)
      expect(Math.abs(better.length / met.length - 1 / (1 + Math.exp(-margin / 0.5)))).toBeLessThan(0.02)
    }
  })

  it('has a reference that leans towards rambling and away from being right', () => {
    const reference = (toArray(data.reference) as number[][]).flat()
    const features = (toArray(data.features) as number[][][]).flat()
    const share = (column: number): number =>
      features.reduce((s, f, i) => s + (f[column] as number) * Math.exp(reference[i] as number), 0) / 16
    const offered = (column: number): number => features.reduce((s, f) => s + (f[column] as number), 0) / 80
    expect(share(3)).toBeGreaterThan(offered(3) + 0.1)
    expect(share(1)).toBeLessThan(offered(1) - 0.1)
  })

  it('asks other requests in the test part', () => {
    const test = generate(replyPreferences, { knobs: { prompts: 16, part: 'test' } }).data
    expect(test.prompts.filter((p) => data.prompts.includes(p))).toEqual([])
    expect(generate(replyPreferences, { knobs: { prompts: 16, replies: 5, pairs: 2000 } }).data.replies).toEqual(
      data.replies,
    )
  })
})
