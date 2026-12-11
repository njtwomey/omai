import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { add, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { transformerCost } from '../cost-transformer.ts'
import type { Params } from '../module/module.ts'
import { timestepEmbedding } from './generative.ts'
import { TransformerBlock, TransformerLM, TransformerStack } from './transformer.ts'

const tokens = [[1, 4, 2, 7, 3]]
const close = (a: Value, b: Value, digits = 10): void => {
  const [x, y] = [toFlat(a), toFlat(b)]
  expect(x.length).toBe(y.length)
  x.forEach((v, i) => {
    expect(v).toBeCloseTo(y[i] as number, digits)
  })
}

/** The parameters of an untied model with the given blocks of a tied one's group copied across depth. */
const unrolled = (tied: TransformerLM, depth: number, group: number): Params => {
  const stack = tied.params['stack'] as Params
  const blocks = stack['blocks'] as Params
  const copies = Object.fromEntries(Array.from({ length: depth }, (_, i) => [String(i), blocks[String(i % group)]]))
  return { ...tied.params, stack: { ...stack, blocks: copies } }
}

describe('weight-tied and looped TransformerLM', () => {
  it('holds one block and applies it for the whole depth with tied: true', () => {
    const tied = new TransformerLM(11, 8, 4, 2, { tied: true, key: key(0) })
    const one = new TransformerLM(11, 8, 1, 2, { key: key(0) })
    const untied = new TransformerLM(11, 8, 4, 2, { key: key(0) })
    expect(tied.depth).toBe(4)
    expect(tied.parameterCount()).toBe(one.parameterCount())
    // Three more blocks, each the difference between a two-block and a one-block model.
    const two = new TransformerLM(11, 8, 2, 2, { key: key(0) })
    expect(untied.parameterCount() - tied.parameterCount()).toBe(3 * (two.parameterCount() - one.parameterCount()))
    expect(tied.apply(tied.params, tokens).output.shape).toEqual([1, 5, 11])
  })

  it('equals an untied model whose blocks are copies of the tied one', () => {
    const tied = new TransformerLM(11, 8, 4, 2, { tied: true, key: key(0) })
    const untied = new TransformerLM(11, 8, 4, 2, { key: key(1) })
    close(tied.apply(tied.params, tokens).output, untied.apply(unrolled(tied, 4, 1), tokens).output)
    // Groups of two blocks looped twice: A B A B.
    const grouped = new TransformerLM(11, 8, 4, 2, { tied: 2, key: key(2) })
    close(grouped.apply(grouped.params, tokens).output, untied.apply(unrolled(grouped, 4, 2), tokens).output)
    expect(grouped.parameterCount()).toBe(new TransformerLM(11, 8, 2, 2, { key: key(2) }).parameterCount())
  })

  it('counts its parameters as transformerCost does with the distinct blocks', () => {
    for (const [layers, group] of [
      [4, 1],
      [4, 2],
      [4, 4],
      [6, 3],
    ] as const) {
      const lm = new TransformerLM(11, 8, layers, 2, { tied: group, key: key(0) })
      const cost = transformerCost({
        width: 8,
        layers,
        distinctBlocks: group,
        heads: 2,
        ffnWidth: 21,
        gated: true,
        vocabulary: 11,
        tied: true,
      })
      expect(lm.parameterCount()).toBe(cost.total)
    }
  })

  it('changes the passes at inference: loops in the call equal a model built with that depth', () => {
    const four = new TransformerLM(11, 8, 4, 2, { tied: true, key: key(3) })
    const two = new TransformerLM(11, 8, 2, 2, { tied: true, key: key(3) })
    close(four.apply(four.params, { tokens, loops: 2 }).output, two.apply(four.params, tokens).output)
    expect(four.apply(four.params, { tokens, loops: 7 }).caches).toHaveLength(7)
    // More passes change the answer.
    const a = toFlat(four.apply(four.params, { tokens, loops: 1 }).output)
    const b = toFlat(four.apply(four.params, { tokens, loops: 6 }).output)
    expect(a.some((v, i) => Math.abs(v - (b[i] as number)) > 1e-3)).toBe(true)
  })

  it('looped passes with a step embedding add the embedding of the pass index to the state', () => {
    const block = new TransformerBlock(8, 2, { key: key(4) })
    const looped = new TransformerStack(1, () => block, { loops: 3, stepEmbedding: true })
    const x = tensor([
      [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [0, 1, 0, 1, 0, 1, 0, 1],
      ],
    ])
    let h: Value = x
    for (let pass = 0; pass < 3; pass++) h = block.apply(block.params, add(h, timestepEmbedding([pass], 8))).output
    close(looped.apply(looped.params, x).output, h, 12)
    // Without the embedding the three passes are three applications of the same block.
    const plain = new TransformerStack(1, () => block, { loops: 3 })
    let g: Value = x
    for (let pass = 0; pass < 3; pass++) g = block.apply(block.params, g).output
    close(plain.apply(plain.params, x).output, g, 12)
    expect(plain.depth).toBe(3)
  })

  it('keeps one cache per application, and decoding step by step equals the full pass', () => {
    const lm = new TransformerLM(11, 8, 4, 2, { tied: 2, key: key(5) })
    expect(lm.emptyCaches(1)).toHaveLength(4)
    expect(lm.emptyCaches(1, 6)).toHaveLength(12)
    const full = lm.apply(lm.params, tokens)
    const prefix = lm.apply(lm.params, { tokens: [[1, 4, 2, 7]], caches: lm.emptyCaches(1) })
    const last = lm.apply(lm.params, { tokens: [[3]], caches: prefix.caches })
    close(last.output, tensor([toFlat(full.output).slice(4 * 11)]), 9)
  })

  it('refuses a group that does not divide the layers, and loops or step embeddings without tied', () => {
    expect(() => new TransformerLM(11, 8, 4, 2, { tied: 3 })).toThrow(/tied/)
    expect(() => new TransformerLM(11, 8, 4, 2, { loops: 2 })).toThrow(/need tied/)
    expect(() => new TransformerLM(11, 8, 4, 2, { stepEmbedding: true })).toThrow(/need tied/)
    expect(() => new TransformerStack(1, () => new TransformerBlock(8, 2), { loops: 0 })).toThrow(/loops/)
  })
})
