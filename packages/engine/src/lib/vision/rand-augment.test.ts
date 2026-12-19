import { describe, expect, it } from 'vitest'
import { asGenerated, images } from '../data/index.ts'
import { key } from '../random/index.ts'
import { allclose, arange, mul, reshape, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { augmentOperations, trivialAugmentOperations, withRandAugment, withTrivialAugment } from './rand-augment.ts'

const batch = asGenerated(images(reshape(mul(arange(0, 6 * 8 * 8 * 3), 1 / (6 * 8 * 8 * 3)), [6, 8, 8, 3])))

describe('RandAugment and TrivialAugment', () => {
  it('repeat with the same key and stay in [0, 1]', () => {
    for (const policy of [withRandAugment, withTrivialAugment]) {
      const once = policy(batch, { key: key(3) })
      expect(allclose(once.data.images, policy(batch, { key: key(3) }).data.images)).toBe(true)
      expect(toFlat(once.data.images).every((v) => v >= 0 && v <= 1)).toBe(true)
    }
    const drawn = withRandAugment(batch, { operations: 40, magnitude: 30, key: key(1) })
    const seen = new Set(((drawn.truth.latents?.['operations'] ?? []) as string[][]).flat())
    expect(seen.size).toBe(Object.keys(augmentOperations).length)
  })

  it('gives TrivialAugment one operation per image, each at a level of its own in the wide space', () => {
    const out = withTrivialAugment(batch, { choices: ['rotate'], key: key(4) })
    const operations = out.truth.latents?.['operations'] as string[][]
    expect(operations.every((o) => o.length === 1 && o[0] === 'rotate')).toBe(true)
    const turns = (toArray(out.truth.latents?.['magnitudes'] as Tensor) as number[][]).map((m) => Math.abs(m[0] ?? 0))
    // Levels of the wide space: multiples of 135/30 degrees, not all the same.
    for (const t of turns) expect((t / 4.5) % 1).toBeCloseTo(0, 9)
    expect(new Set(turns).size).toBeGreaterThan(1)
    expect(trivialAugmentOperations.posterize.magnitude(30, 31, [8, 8])).toBe(2)
  })

  it('leaves the images alone at level 0 except where an operation has none', () => {
    const still = withRandAugment(batch, { operations: 1, magnitude: 0, key: key(2) })
    const operations = ((still.truth.latents?.['operations'] ?? []) as string[][]).map((o) => o[0])
    const before = toArray(batch.data.images) as number[][][][]
    const after = toArray(still.data.images) as number[][][][]
    for (const [i, name] of operations.entries()) {
      // Shears, shifts, rotations and factor changes of 0, a threshold of 1 and 8 bits all leave the values.
      if (name !== 'autoContrast' && name !== 'equalize' && name !== 'posterize') {
        const was = before[i]?.flat(2) ?? []
        for (const [at, v] of (after[i]?.flat(2) ?? []).entries()) expect(v).toBeCloseTo(was[at] ?? 0, 10)
      }
    }
  })
})
