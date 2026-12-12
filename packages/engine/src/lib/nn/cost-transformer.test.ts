import { describe, expect, it } from 'vitest'
import {
  attentionCost,
  attentionScores,
  layerLinearCost,
  roofline,
  transformerCost,
  transformerFlops,
} from './cost-transformer.ts'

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

describe('attentionScores', () => {
  it('counts n squared per layer for self-attention and M n per read plus M squared per latent layer for a Perceiver', () => {
    expect(attentionScores({ kind: 'self', n: 1000, layers: 3 }).total).toBe(3_000_000)
    expect(attentionScores({ kind: 'cross', n: 1000, latents: 64, crossAttends: 2 }).total).toBe(128_000)
    const p = attentionScores({ kind: 'perceiver', n: 50_000, latents: 512, crossAttends: 2, latentLayers: 6 })
    expect(p.cross).toBe(2 * 512 * 50_000)
    expect(p.latent).toBe(2 * 6 * 512 * 512)
    expect(p.total).toBe(p.cross + p.latent)
    expect(p.self).toBe(0)
  })

  it('breaks even with a transformer of the same depth at n = M, and grows linearly beyond it', () => {
    const [latents, crossAttends, latentLayers] = [128, 3, 4]
    const full = (n: number): number =>
      attentionScores({ kind: 'self', n, layers: crossAttends * (1 + latentLayers) }).total
    const perceiver = (n: number): number =>
      attentionScores({ kind: 'perceiver', n, latents, crossAttends, latentLayers }).total
    expect(perceiver(latents)).toBe(full(latents))
    expect(perceiver(latents - 1)).toBeGreaterThan(full(latents - 1))
    expect(perceiver(latents + 1)).toBeLessThan(full(latents + 1))
    expect(perceiver(2000) - perceiver(1000)).toBe(crossAttends * latents * 1000)
  })

  it('takes the depth of the matching Perceiver for self-attention when no layers are given, and refuses a missing size', () => {
    expect(attentionScores({ kind: 'self', n: 10, crossAttends: 2, latentLayers: 3 }).total).toBe(8 * 100)
    expect(() => attentionScores({ kind: 'perceiver', n: 10 })).toThrow(/latents/)
    expect(() => attentionScores({ kind: 'self', n: 0 })).toThrow(/n must/)
  })
})

describe('transformerCost', () => {
  const llama2 = { width: 4096, layers: 32, heads: 32, ffnWidth: 11008, gated: true, vocabulary: 32000, tied: false }
  const llama3 = {
    width: 4096,
    layers: 32,
    heads: 32,
    kvHeads: 8,
    ffnWidth: 14336,
    gated: true,
    vocabulary: 128256,
    tied: false,
  }
  const gpt2 = { width: 768, layers: 12, heads: 12, ffnWidth: 3072, gated: false, vocabulary: 50257, tied: true }
  const gpt3 = { width: 12288, layers: 96, heads: 96, ffnWidth: 49152, gated: false, vocabulary: 50257, tied: true }

  it('reproduces the published sizes: Llama 2 7B and Llama 3 8B exactly, GPT-2 once positions and biases are added', () => {
    expect(transformerCost(llama2).total).toBe(6_738_415_616)
    expect(transformerCost(llama3).total).toBe(8_030_261_248)
    // GPT-2 small adds 1024 learned positions and the biases of attention (4 d), feed-forward (f + d) and two layer norms.
    const positions = 1024 * 768
    const biases = 12 * (4 * 768 + 3072 + 768) + 25 * 768
    expect(transformerCost(gpt2).total + positions + biases).toBe(124_439_808)
    expect(Math.abs(transformerCost(gpt3).total / 175e9 - 1)).toBeLessThan(0.005)
  })

  it('adds up: total is every component, the non-embedding count leaves out the embedding and the head, tied has no head', () => {
    for (const shape of [llama2, llama3, gpt2]) {
      const c = transformerCost(shape)
      expect(c.total).toBe(c.embedding + c.attention + c.feedForward + c.norms + c.head)
      expect(c.nonEmbedding).toBe(c.attention + c.feedForward + c.norms)
    }
    expect(transformerCost(gpt2).head).toBe(0)
    expect(transformerCost(llama2).head).toBe(32000 * 4096)
    expect(transformerCost({ ...gpt2, tied: false }).head).toBe(50257 * 768)
  })

  it('differs by one matrix per layer when gated, and by the key-value projections of the dropped heads when grouped', () => {
    const plain = transformerCost({ ...llama2, gated: false })
    expect(transformerCost(llama2).feedForward - plain.feedForward).toBe(32 * 4096 * 11008)
    const grouped = transformerCost({ ...llama2, kvHeads: 8 })
    // Each layer drops 2 (h - g) d_h d key and value parameters.
    expect(transformerCost(llama2).attention - grouped.attention).toBe(32 * 2 * (32 - 8) * 128 * 4096)
    expect(transformerCost({ ...llama2, kvHeads: 1 }).attention).toBe(32 * (2 * 4096 * 4096 + 2 * 4096 * 128))
  })

  it('counts the parameters of the distinct blocks of a weight-tied model and the FLOPs of every application', () => {
    const tied = { ...gpt2, distinctBlocks: 1 }
    const c = transformerCost(tied)
    const one = transformerCost({ ...gpt2, layers: 1 })
    expect(c.total).toBe(one.total)
    expect(c.nonEmbedding).toBe(one.nonEmbedding)
    // Groups of two blocks looped six times: two blocks' parameters, twelve blocks' arithmetic.
    expect(transformerCost({ ...gpt2, distinctBlocks: 2 }).total).toBe(transformerCost({ ...gpt2, layers: 2 }).total)
    expect(transformerFlops(tied, { keys: 64 }).total).toBe(transformerFlops(gpt2, { keys: 64 }).total)
    expect(() => transformerCost({ ...gpt2, distinctBlocks: 13 })).toThrow(/distinct blocks/)
  })

  it('takes the head width from headDim when it is not width / heads', () => {
    const wide = transformerCost({ ...llama2, headDim: 256 })
    expect(wide.attention).toBe(32 * (4096 * 32 * 256 * 2 + 2 * 4096 * 32 * 256))
  })

  it('refuses sizes that are not positive integers, heads that do not divide the width, and key-value heads that do not divide the heads', () => {
    expect(() => transformerCost({ ...llama2, width: 0 })).toThrow(/width/)
    expect(() => transformerCost({ ...llama2, layers: 2.5 })).toThrow(/layers/)
    expect(() => transformerCost({ ...llama2, heads: 7 })).toThrow(/headDim/)
    expect(() => transformerCost({ ...llama2, kvHeads: 5 })).toThrow(/key-value heads/)
  })
})

describe('transformerFlops', () => {
  const llama2 = { width: 4096, layers: 32, heads: 32, ffnWidth: 11008, gated: true, vocabulary: 32000, tied: false }
  const plain = { width: 64, layers: 3, heads: 4, ffnWidth: 256, gated: false, vocabulary: 100, tied: false }

  it('is two FLOPs per weight of the matrices with no keys: 2 (parameters - embedding - norms) for an untied model', () => {
    const c = transformerCost(llama2)
    expect(transformerFlops(llama2, { keys: 0 }).total).toBe(2 * (c.total - c.embedding - c.norms))
    // Tied: the head still multiplies by the shared matrix.
    const tied = { ...llama2, tied: true }
    const t = transformerCost(tied)
    expect(transformerFlops(tied, { keys: 0 }).total).toBe(
      2 * (t.nonEmbedding - t.norms + tied.vocabulary * tied.width),
    )
  })

  it('grows linearly in the keys by 4 L keys h d_h in the scores alone', () => {
    const base = transformerFlops(plain, { keys: 0 })
    expect(base.scores).toBe(0)
    for (const keys of [1, 17, 100.5]) {
      const f = transformerFlops(plain, { keys })
      expect(f.scores).toBeCloseTo(4 * 3 * keys * 4 * 16, 9)
      expect(f.total - base.total).toBeCloseTo(f.scores, 9)
      expect(f.projections).toBe(base.projections)
    }
  })

  it('agrees with attentionCost: the scores summed over a causal sequence are 2 L the multiply-adds of a window of n', () => {
    const n = 12
    let summed = 0
    for (let k = 1; k <= n; k++) summed += transformerFlops(plain, { keys: k }).scores
    const macs = attentionCost('window', n, { window: n, width: 4 * 16 }).multiplyAdds
    expect(summed).toBe(2 * 3 * macs)
  })

  it('agrees with layerLinearCost: projections and feed-forward per layer are 2 (4 + 2 r) d^2 for a plain block of ratio r', () => {
    const f = transformerFlops(plain, { keys: 0 })
    expect(f.projections + f.feedForward).toBe(2 * 3 * layerLinearCost(1, 64, 4))
  })

  it('counts the grouped-query projections: dropping key-value heads only reduces the projections', () => {
    const a = transformerFlops(plain, { keys: 5 })
    const b = transformerFlops({ ...plain, kvHeads: 1 }, { keys: 5 })
    expect(a.projections - b.projections).toBe(2 * 3 * 2 * (4 - 1) * 16 * 64)
    expect(b.scores).toBe(a.scores)
    expect(b.feedForward).toBe(a.feedForward)
  })

  it('refuses a negative or infinite number of keys', () => {
    expect(() => transformerFlops(plain, { keys: -1 })).toThrow(/keys/)
    expect(() => transformerFlops(plain, { keys: Number.POSITIVE_INFINITY })).toThrow(/keys/)
  })
})

describe('roofline', () => {
  const h100 = { peakFlops: 989e12, bandwidth: 3.35e12 }

  it('takes the longer of the compute time and the memory time, and names the resource', () => {
    const memory = roofline({ flops: 1e9, bytes: 1e9 }, h100)
    expect(memory.bound).toBe('memory')
    expect(memory.time).toBeCloseTo(1e9 / 3.35e12, 18)
    expect(memory.intensity).toBe(1)
    expect(memory.ridge).toBeCloseTo(989e12 / 3.35e12, 9)
    const compute = roofline({ flops: 1e15, bytes: 1e9 }, h100)
    expect(compute.bound).toBe('compute')
    expect(compute.time).toBeCloseTo(1e15 / 989e12, 9)
    expect(compute.computeTime).toBeGreaterThan(compute.memoryTime)
  })

  it('switches bound at the ridge point: intensity above peak / bandwidth is compute bound', () => {
    const ridge = h100.peakFlops / h100.bandwidth
    expect(roofline({ flops: ridge * 1.01e9, bytes: 1e9 }, h100).bound).toBe('compute')
    expect(roofline({ flops: ridge * 0.99e9, bytes: 1e9 }, h100).bound).toBe('memory')
    expect(roofline({ flops: ridge * 1e9, bytes: 1e9 }, h100).bound).toBe('memory')
  })

  it('finds decoding one token of a 7B model in 16 bits memory bound at an intensity of about 1', () => {
    const llama2 = { width: 4096, layers: 32, heads: 32, ffnWidth: 11008, gated: true, vocabulary: 32000, tied: false }
    const c = transformerCost(llama2)
    const flops = transformerFlops(llama2, { keys: 1 }).total
    // Every weight is read once (the embedding lookup reads one row), two bytes each.
    const bytes = 2 * (c.nonEmbedding + c.head)
    const r = roofline({ flops, bytes }, h100)
    expect(r.bound).toBe('memory')
    expect(r.intensity).toBeCloseTo(1, 1)
    expect(r.time).toBeCloseTo(bytes / 3.35e12, 12)
  })

  it('refuses negative work and a device with a non-positive rate', () => {
    expect(() => roofline({ flops: -1, bytes: 1 }, h100)).toThrow(/non-negative/)
    expect(() => roofline({ flops: 1, bytes: 1 }, { peakFlops: 0, bandwidth: 1 })).toThrow(/positive/)
    expect(() => roofline({ flops: 1, bytes: 1 }, { peakFlops: 1, bandwidth: -1 })).toThrow(/positive/)
  })
})
