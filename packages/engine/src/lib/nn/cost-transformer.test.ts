import { describe, expect, it } from 'vitest'
import { attentionCost, layerLinearCost } from './cost-transformer.ts'

/** Pairs of positions (i, j) that a pattern lets attend, counted one at a time from its rule. */
function count(n: number, allowed: (i: number, j: number) => boolean): number {
  let pairs = 0
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (allowed(i, j)) pairs++
  return pairs
}

describe('attentionCost', () => {
  it('counts the pairs of each pattern as brute force over the allowed positions does', () => {
    const n = 23
    expect(attentionCost('full', n).pairs).toBe(count(n, () => true))
    // A causal window of w sees the w latest positions, itself included.
    for (const w of [1, 4, 23, 40])
      expect(attentionCost('window', n, { window: w }).pairs).toBe(count(n, (i, j) => j <= i && i - j < w))
    for (const b of [1, 5, 8, 23])
      expect(attentionCost('block', n, { blockSize: b }).pairs).toBe(
        count(n, (i, j) => Math.floor(i / b) === Math.floor(j / b)),
      )
  })

  it('counts a factorised space-time layer as its two layers of pairs, spatial then temporal', () => {
    const [frames, perFrame] = [4, 6]
    const n = frames * perFrame
    const spatial = count(n, (i, j) => Math.floor(i / perFrame) === Math.floor(j / perFrame))
    const temporal = count(n, (i, j) => i % perFrame === j % perFrame)
    const got = attentionCost('factorised', n, { frames, perFrame })
    expect(got.pairs).toBe(spatial + temporal)
    expect(got.pairs).toBe(frames * perFrame ** 2 + perFrame * frames ** 2)
    // The saving over full attention grows with the video: 16 frames of 256 tokens.
    expect(
      attentionCost('factorised', 4096, { frames: 16, perFrame: 256 }).pairs / attentionCost('full', 4096).pairs,
    ).toBeCloseTo(1114112 / 16777216, 12)
  })

  it('costs two multiply-adds per pair and unit of width', () => {
    const c = attentionCost('full', 10, { width: 64 })
    expect(c.multiplyAdds).toBe(2 * 100 * 64)
    expect(c.scoreMemory).toBe(100)
  })

  it('has the same multiply-adds under flash as under full attention, in far less score memory', () => {
    const full = attentionCost('full', 1024, { width: 128 })
    const flash = attentionCost('flash', 1024, { width: 128, blockSize: 64 })
    expect(flash.multiplyAdds).toBe(full.multiplyAdds)
    expect(flash.scoreMemory).toBe(64 * 64 + 1024)
    expect(flash.scoreMemory).toBeLessThan(full.scoreMemory)
  })

  it('is linear in the length for linformer, linear attention and bucketed attention at a fixed budget', () => {
    expect(attentionCost('linformer', 1000, { rank: 64 }).pairs).toBe(64000)
    expect(attentionCost('linformer', 32, { rank: 64 }).pairs).toBe(32 * 32)
    expect(attentionCost('linear', 1000, { features: 16, width: 8 })).toEqual({
      pairs: 16000,
      multiplyAdds: 2 * 16000 * 8,
      scoreMemory: 128,
    })
    expect(attentionCost('lsh', 1000, { buckets: 10, rounds: 2 }).pairs).toBe(200000)
  })

  it('refuses a missing parameter, a frame count that is not the length, and an unknown pattern', () => {
    expect(() => attentionCost('window', 10)).toThrow(/window/)
    expect(() => attentionCost('factorised', 10, { frames: 3, perFrame: 3 })).toThrow(/not 10 tokens/)
    expect(() => attentionCost('ring' as never, 10)).toThrow(/unknown pattern/)
    expect(() => attentionCost('full', 0)).toThrow(/n must be/)
  })
})

describe('layerLinearCost', () => {
  it('is 12 n d^2 for the usual feed-forward ratio of four, which is what the DiT paper counts', () => {
    expect(layerLinearCost(10, 8)).toBe(12 * 10 * 64)
    // DiT-XL/2 at 256 tokens, 28 blocks: 4 d^2 for the projections and 8 d^2 for the feed-forward layer.
    expect(28 * layerLinearCost(256, 1152)).toBe(28 * (4 * 256 * 1152 ** 2 + 8 * 256 * 1152 ** 2))
  })

  it('splits as four projections plus two feed-forward matrices', () => {
    expect(layerLinearCost(7, 5, 2)).toBe(7 * (4 * 25 + 2 * 2 * 25))
    expect(layerLinearCost(7, 5, 0)).toBe(4 * 7 * 25)
  })
})
