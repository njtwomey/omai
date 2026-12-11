import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { TransformerLM } from './blocks/transformer.ts'
import { decodeAttentionIntensity, kvCacheBytes, kvCacheValuesPerToken } from './kv-cache.ts'

const llama7b = { width: 4096, layers: 32, heads: 32 }
const deepseek = { width: 5120, layers: 60, heads: 128, headDim: 128 }
const MiB = 2 ** 20
const GiB = 2 ** 30

describe('kvCacheBytes', () => {
  it('is 0.5 MiB per token for a 7B model with 32 layers of 32 heads of 128 in 16 bits', () => {
    // 2 (keys and values) x 32 heads x 128 x 32 layers x 2 bytes.
    expect(kvCacheBytes(llama7b, { tokens: 1 })).toBe(MiB / 2)
    expect(kvCacheBytes(llama7b, { tokens: 4096 })).toBe(2 * GiB)
    expect(kvCacheBytes(llama7b, { tokens: 4096, batch: 8 })).toBe(16 * GiB)
    expect(kvCacheBytes(llama7b, { tokens: 4096, bytesPerValue: 1 })).toBe(GiB)
    expect(kvCacheBytes(llama7b, { tokens: 0 })).toBe(0)
  })

  it('shrinks by g / h with g key-value heads, down to 1 / h for multi-query attention', () => {
    const full = kvCacheBytes(llama7b, { tokens: 1000 })
    for (const g of [1, 2, 4, 8, 16, 32]) {
      expect(kvCacheBytes(llama7b, { tokens: 1000, attention: { kind: 'gqa', kvHeads: g } })).toBe((full * g) / 32)
      expect(kvCacheBytes({ ...llama7b, kvHeads: g }, { tokens: 1000 })).toBe((full * g) / 32)
    }
  })

  it('caches the latent and the rotary key for latent attention, whatever the number of heads', () => {
    const mla = { kind: 'mla', latent: 512, ropeWidth: 64 } as const
    expect(kvCacheValuesPerToken(deepseek, mla)).toBe(60 * 576)
    const plain = kvCacheValuesPerToken(deepseek)
    expect(plain).toBe(60 * 2 * 128 * 128)
    // 2 h d_h / (d_c + d_R) = 32768 / 576 times smaller than multi-head attention.
    expect(plain / kvCacheValuesPerToken(deepseek, mla)).toBeCloseTo(32768 / 576, 12)
    expect(kvCacheValuesPerToken({ ...deepseek, heads: 8 }, mla)).toBe(60 * 576)
    expect(kvCacheBytes(deepseek, { tokens: 1000, attention: mla })).toBe(60 * 576 * 1000 * 2)
  })

  it('counts the numbers a real grouped-query decoder caches, layer by layer', () => {
    const vocab = 11
    const width = 16
    const layers = 3
    const heads = 4
    for (const kvHeads of [4, 2, 1]) {
      const lm = new TransformerLM(vocab, width, layers, heads, { numKvHeads: kvHeads, key: key(0) })
      const out = lm.forward([
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
      ])
      const held = out.caches.reduce((n, c) => n + toFlat(c.keys).length + toFlat(c.values).length, 0)
      expect(held).toBe(kvCacheBytes({ width, layers, heads, kvHeads }, { tokens: 5, batch: 2, bytesPerValue: 1 }))
    }
  })

  it('rejects sizes that make no model', () => {
    expect(() => kvCacheBytes(llama7b, { tokens: -1 })).toThrow(/tokens/)
    expect(() => kvCacheBytes(llama7b, { tokens: 1, batch: 0 })).toThrow(/batch/)
    expect(() => kvCacheBytes({ ...llama7b, layers: 0 }, { tokens: 1 })).toThrow(/layers/)
    expect(() => kvCacheBytes(llama7b, { tokens: 1, attention: { kind: 'gqa', kvHeads: 5 } })).toThrow(/do not divide/)
    expect(() => kvCacheBytes({ ...llama7b, width: 4100 }, { tokens: 1 })).toThrow(/does not divide into 32 heads/)
    expect(() => kvCacheBytes(llama7b, { tokens: 1, attention: { kind: 'mla', latent: 0, ropeWidth: 64 } })).toThrow(
      /latent/,
    )
  })
})

describe('decodeAttentionIntensity', () => {
  it('is 2 h / (g b): 1 for multi-head in 16 bits, h / g times that for grouped heads', () => {
    expect(decodeAttentionIntensity(llama7b)).toBe(1)
    expect(decodeAttentionIntensity(llama7b, undefined, 1)).toBe(2)
    for (const g of [1, 2, 4, 8, 16, 32])
      expect(decodeAttentionIntensity(llama7b, { kind: 'gqa', kvHeads: g })).toBe(32 / g)
  })

  it('follows from counting the operations and the bytes of one cached token', () => {
    // Per cached token each head does a score and a weighted sum of width d_h (4 d_h operations) and the cache reads
    // 2 g d_h numbers of b bytes.
    for (const [heads, kvHeads, headDim, bytes] of [
      [32, 8, 128, 2],
      [16, 2, 64, 1],
      [8, 8, 32, 4],
    ] as const) {
      const operations = heads * 4 * headDim
      const read = 2 * kvHeads * headDim * bytes
      expect(
        decodeAttentionIntensity({ width: heads * headDim, layers: 1, heads }, { kind: 'gqa', kvHeads }, bytes),
      ).toBeCloseTo(operations / read, 12)
    }
  })

  it('is 2 h (2 d_c + d_R) / ((d_c + d_R) b) for absorbed latent attention, far above grouped-query attention', () => {
    const mla = decodeAttentionIntensity(deepseek, { kind: 'mla', latent: 512, ropeWidth: 64 })
    expect(mla).toBeCloseTo((2 * 128 * (2 * 512 + 64)) / (576 * 2), 12)
    expect(mla).toBeGreaterThan(240)
    expect(mla).toBeLessThan(242)
    expect(mla).toBeGreaterThan(decodeAttentionIntensity(deepseek, { kind: 'gqa', kvHeads: 8 }))
    expect(() => decodeAttentionIntensity(llama7b, { kind: 'gqa', kvHeads: 5 })).toThrow(/do not divide/)
    expect(() => decodeAttentionIntensity(llama7b, undefined, 0)).toThrow(/bytesPerValue/)
  })
})
