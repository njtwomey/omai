import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { cast, item, sum, type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { maskTokens, maskToPixels, patchMask, spanMask, visibleIndices } from './masking.ts'

const hiddenCount = (mask: Tensor): number => item(sum(cast(mask, 'int32')))
const rowsOf = (mask: Tensor): boolean[][] => (toArray(mask) as number[][]).map((row) => row.map(Boolean))
const flags = (mask: Tensor): boolean[] => Array.from(toFlat(mask), Boolean)

/** The number of neighbouring (right or below) pairs of hidden patches: high for blocks, low for scattered patches. */
function hiddenPairs(mask: Tensor): number {
  const m = rowsOf(mask)
  let pairs = 0
  for (const [r, row] of m.entries())
    for (const [c, v] of row.entries()) {
      if (v && row[c + 1]) pairs++
      if (v && m[r + 1]?.[c]) pairs++
    }
  return pairs
}

describe('patchMask', () => {
  it('hides exactly round(ratio N) patches for the random and block strategies', () => {
    for (const strategy of ['random', 'block'] as const)
      for (const [grid, ratio] of [
        [14, 0.75],
        [8, 0.4],
        [[6, 10], 0.5],
        [5, 0.33],
        [7, 0],
        [7, 1],
      ] as const) {
        const mask = patchMask(key(3), { grid, ratio, strategy })
        const [rows, cols] = typeof grid === 'number' ? [grid, grid] : grid
        expect(mask.shape).toEqual([rows, cols])
        expect(mask.dtype).toBe('bool')
        expect(hiddenCount(mask)).toBe(Math.round(ratio * rows * cols))
      }
  })

  it('is a function of the key: the same key repeats, others differ', () => {
    for (const strategy of ['random', 'block', 'grid'] as const) {
      const make = (seed: number) => toArray(patchMask(key(seed), { grid: 8, ratio: 0.5, strategy }))
      expect(make(5)).toEqual(make(5))
      const distinct = new Set([0, 1, 2, 3, 4, 5, 6, 7].map((seed) => JSON.stringify(make(seed))))
      expect(distinct.size).toBeGreaterThan(1)
    }
  })

  it('block masks are clumped: more neighbouring hidden pairs than random masks of the same size', () => {
    const pairs = (strategy: 'random' | 'block'): number => {
      let total = 0
      for (let seed = 0; seed < 10; seed++)
        total += hiddenPairs(patchMask(key(seed), { grid: 14, ratio: 0.4, strategy }))
      return total
    }
    expect(pairs('block')).toBeGreaterThan(1.5 * pairs('random'))
  })

  it('keeps a regular lattice on a grid: one visible patch in every 2 by 2 cell at ratio 0.75', () => {
    for (let seed = 0; seed < 4; seed++) {
      const mask = rowsOf(patchMask(key(seed), { grid: 8, ratio: 0.75, strategy: 'grid' }))
      expect(mask.flat().filter(Boolean).length).toBe(48)
      for (let r = 0; r < 8; r += 2)
        for (let c = 0; c < 8; c += 2) {
          const visible = [mask[r]?.[c], mask[r]?.[c + 1], mask[r + 1]?.[c], mask[r + 1]?.[c + 1]].filter((v) => !v)
          expect(visible.length).toBe(1)
        }
    }
  })

  it('hides a multiple of 1/16 of a grid on grid masks, and nothing or everything at the extremes', () => {
    expect(hiddenCount(patchMask(key(0), { grid: 8, ratio: 0.5, strategy: 'grid' }))).toBe(32)
    expect(hiddenCount(patchMask(key(0), { grid: 8, ratio: 0, strategy: 'grid' }))).toBe(0)
    expect(hiddenCount(patchMask(key(0), { grid: 8, ratio: 1, strategy: 'grid' }))).toBe(64)
  })

  it('makes blocks of at least minBlock patches when they fit', () => {
    // 6 by 6 with 12 hidden at minBlock 12: one rectangle of 12 patches is the only way to place a block.
    const mask = rowsOf(patchMask(key(2), { grid: 6, ratio: 12 / 36, strategy: 'block', minBlock: 12, aspect: [1, 1] }))
    const cells = mask.flatMap((row, r) => row.map((v, c) => (v ? [r, c] : undefined))).filter((v) => v !== undefined)
    expect(cells.length).toBe(12)
  })

  it('rejects a ratio outside [0, 1], a bad grid and an unknown strategy', () => {
    expect(() => patchMask(key(0), { grid: 4, ratio: 1.5 })).toThrow(/ratio/)
    expect(() => patchMask(key(0), { grid: 0, ratio: 0.5 })).toThrow(/grid/)
    expect(() => patchMask(key(0), { grid: 4, ratio: 0.5, strategy: 'spiral' as 'grid' })).toThrow(/strategy/)
  })
})

describe('maskToPixels and visibleIndices', () => {
  it('expands each patch to a patch by patch square', () => {
    const mask = tensor(
      [
        [true, false],
        [false, true],
      ],
      { dtype: 'bool' },
    )
    expect(rowsOf(maskToPixels(mask, 2))).toEqual([
      [true, true, false, false],
      [true, true, false, false],
      [false, false, true, true],
      [false, false, true, true],
    ])
    const random = patchMask(key(1), { grid: 5, ratio: 0.4 })
    expect(hiddenCount(maskToPixels(random, 3))).toBe(9 * hiddenCount(random))
  })

  it('lists the visible patches in row-major order', () => {
    const mask = tensor(
      [
        [true, false, false],
        [false, true, false],
      ],
      { dtype: 'bool' },
    )
    expect(Array.from(toFlat(visibleIndices(mask)))).toEqual([1, 2, 3, 5])
    const random = patchMask(key(1), { grid: 6, ratio: 0.75 })
    const visible = Array.from(toFlat(visibleIndices(random)))
    expect(visible.length).toBe(9)
    const flat = rowsOf(random).flat()
    expect(visible.every((i) => flat[i] === false)).toBe(true)
  })
})

describe('maskTokens', () => {
  const ids = tensor(
    Array.from({ length: 200 }, (_, b) => Array.from({ length: 100 }, (_, i) => 1 + ((b + i) % 9))),
    { dtype: 'int32' },
  )
  const options = { rate: 0.15, maskId: 0, vocabulary: 10 }

  it('keeps targets at the selected positions and ignoreIndex elsewhere, and the input elsewhere unchanged', () => {
    const { input, targets, positions } = maskTokens(ids, options, key(1))
    const [x, inp, tgt] = [toFlat(ids), toFlat(input), toFlat(targets)]
    const selected = tgt.flatMap((v, i) => (v !== -1 ? [i] : []))
    expect(positions).toEqual(selected)
    tgt.forEach((v, i) => {
      if (v === -1) expect(inp[i]).toBe(x[i])
      else expect(v).toBe(x[i])
    })
    expect(input.shape).toEqual([200, 100])
  })

  it('selects the requested share and splits it 80, 10 and 10', () => {
    const { input, positions } = maskTokens(ids, options, key(2))
    expect(positions.length / 20000).toBeGreaterThan(0.14)
    expect(positions.length / 20000).toBeLessThan(0.16)
    const inp = toFlat(input)
    const x = toFlat(ids)
    const masked = positions.filter((i) => inp[i] === 0).length
    const kept = positions.filter((i) => inp[i] === x[i]).length
    const changed = positions.length - masked - kept
    expect(masked / positions.length).toBeGreaterThan(0.77)
    expect(masked / positions.length).toBeLessThan(0.83)
    // A random token equals the original one tenth of the time, so about 9 of every 100 selected positions change.
    expect(changed / positions.length).toBeGreaterThan(0.07)
    expect(changed / positions.length).toBeLessThan(0.11)
  })

  it('selects at least one position in every row, even at a tiny rate', () => {
    const { targets } = maskTokens(ids, { ...options, rate: 0.0001 }, key(3))
    const rows = toArray(targets) as number[][]
    expect(rows.every((row) => row.some((v) => v !== -1))).toBe(true)
  })

  it('selects exactly perSequence positions per row when asked', () => {
    const { targets } = maskTokens(ids, { ...options, perSequence: 7 }, key(4))
    expect((toArray(targets) as number[][]).every((row) => row.filter((v) => v !== -1).length === 7)).toBe(true)
  })

  it('honours keep and random: all masked, all kept, or only random tokens', () => {
    const small = tensor([[1, 2, 3, 4, 5, 6, 7, 8]], { dtype: 'int32' })
    const all = { rate: 1, maskId: 0, vocabulary: 10 }
    expect(Array.from(toFlat(maskTokens(small, { ...all, keep: 0, random: 0 }, key(1)).input))).toEqual([
      0, 0, 0, 0, 0, 0, 0, 0,
    ])
    expect(Array.from(toFlat(maskTokens(small, { ...all, keep: 1, random: 0 }, key(1)).input))).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8,
    ])
    const randomOnly = Array.from(toFlat(maskTokens(small, { ...all, keep: 0, random: 1 }, key(1)).input))
    expect(randomOnly.every((v) => v >= 0 && v < 10)).toBe(true)
    expect(randomOnly).not.toEqual([1, 2, 3, 4, 5, 6, 7, 8])
  })

  it('never replaces a token by an excluded id (the mask id by default) and is uniform over the others', () => {
    const wide = tensor(
      Array.from({ length: 100 }, () => Array.from({ length: 200 }, (_, i) => 1 + (i % 9))),
      { dtype: 'int32' },
    )
    const randomOnly = { rate: 1, maskId: 0, vocabulary: 10, keep: 0, random: 1 }
    const counts = (exclude?: readonly number[]): number[] => {
      const input = toFlat(
        maskTokens(wide, exclude === undefined ? randomOnly : { ...randomOnly, exclude }, key(5)).input,
      )
      return Array.from({ length: 10 }, (_, id) => input.filter((v) => v === id).length)
    }
    const draws = 100 * 200
    // By default the mask id 0 is excluded; the other nine ids are about equally likely (draws / 9 each, sd about 45).
    const byDefault = counts()
    expect(byDefault[0]).toBe(0)
    for (const id of [1, 2, 3, 4, 5, 6, 7, 8, 9])
      expect(Math.abs((byDefault[id] as number) - draws / 9)).toBeLessThan(5 * 45)
    // Several excluded ids: none appears, the rest are uniform over 7 ids (sd about 41).
    const several = counts([0, 3, 9])
    for (const id of [0, 3, 9]) expect(several[id]).toBe(0)
    for (const id of [1, 2, 4, 5, 6, 7, 8]) expect(Math.abs((several[id] as number) - draws / 7)).toBeLessThan(5 * 50)
    // An empty list keeps the old behaviour: the mask id is drawn about one time in ten.
    expect(Math.abs((counts([])[0] as number) - draws / 10)).toBeLessThan(5 * 42)
    // An excluded id outside the vocabulary changes nothing.
    expect(counts([0, 40, -2])).toEqual(byDefault)
  })

  it('keeps every draw that is not an excluded id as the whole vocabulary would have drawn it', () => {
    const small = tensor(
      Array.from({ length: 30 }, () => Array.from({ length: 50 }, (_, i) => 1 + (i % 9))),
      { dtype: 'int32' },
    )
    const options = { rate: 1, maskId: 0, vocabulary: 10, keep: 0, random: 1 }
    const whole = toFlat(maskTokens(small, { ...options, exclude: [] }, key(6)).input)
    const excluding = toFlat(maskTokens(small, { ...options, exclude: [0, 7] }, key(6)).input)
    let redrawn = 0
    for (const [i, id] of whole.entries()) {
      if (id === 0 || id === 7) {
        redrawn++
        expect(excluding[i]).not.toBe(0)
        expect(excluding[i]).not.toBe(7)
      } else expect(excluding[i]).toBe(id)
    }
    expect(redrawn).toBeGreaterThan(100)
  })

  it('refuses a vocabulary that is entirely excluded and non-integer ids, unless no random token is drawn', () => {
    const one = tensor([[1, 1]], { dtype: 'int32' })
    expect(() => maskTokens(one, { rate: 1, maskId: 0, vocabulary: 2, exclude: [0, 1] }, key(0))).toThrow(/excluded/)
    expect(() => maskTokens(one, { rate: 1, maskId: 0, vocabulary: 2, exclude: [0.5] }, key(0))).toThrow(/integer/)
    expect(() => maskTokens(one, { rate: 1, maskId: 0, vocabulary: 1, keep: 0, random: 0 }, key(0))).not.toThrow()
  })

  it('takes a single sequence and a custom ignoreIndex, and repeats for the same key', () => {
    const one = tensor([5, 6, 7, 8], { dtype: 'int32' })
    const a = maskTokens(one, { rate: 0.5, maskId: 0, vocabulary: 10, ignoreIndex: -100 }, key(9))
    const b = maskTokens(one, { rate: 0.5, maskId: 0, vocabulary: 10, ignoreIndex: -100 }, key(9))
    expect(a.input.shape).toEqual([4])
    expect(toArray(a.targets)).toEqual(toArray(b.targets))
    expect(Array.from(toFlat(a.targets)).filter((v) => v === -100).length).toBe(4 - a.positions.length)
  })

  it('rejects rates and probabilities it cannot use', () => {
    expect(() => maskTokens(ids, { ...options, rate: 2 }, key(0))).toThrow(/rate/)
    expect(() => maskTokens(ids, { ...options, keep: 0.6, random: 0.6 }, key(0))).toThrow(/sum/)
    expect(() => maskTokens(ids, { ...options, perSequence: 101 }, key(0))).toThrow(/perSequence/)
  })
})

describe('spanMask', () => {
  /** The lengths of the maximal runs of true, with whether each touches the end of the sequence. */
  function runs(mask: boolean[]): { length: number; atEnd: boolean }[] {
    const out: { length: number; atEnd: boolean }[] = []
    let start = -1
    mask.forEach((v, i) => {
      if (v && start < 0) start = i
      if (!v && start >= 0) {
        out.push({ length: i - start, atEnd: false })
        start = -1
      }
    })
    if (start >= 0) out.push({ length: mask.length - start, atEnd: true })
    return out
  }

  it('hides everything at start rate 1 and nothing at 0', () => {
    expect(flags(spanMask(6, { startRate: 1, span: 6 }, key(0)))).toEqual([true, true, true, true, true, true])
    expect(flags(spanMask(6, { startRate: 0, span: 3 }, key(0)))).toEqual([false, false, false, false, false, false])
  })

  it('makes contiguous spans of at least the span length, with the wav2vec 2.0 masked share', () => {
    const length = 20000
    const mask = flags(spanMask(length, { startRate: 0.065, span: 10 }, key(1)))
    for (const run of runs(mask)) if (!run.atEnd) expect(run.length).toBeGreaterThanOrEqual(10)
    const share = mask.filter(Boolean).length / length
    expect(share).toBeGreaterThan(1 - 0.935 ** 10 - 0.04)
    expect(share).toBeLessThan(1 - 0.935 ** 10 + 0.04)
  })

  it('places one span at a single start, clipped at the end of the sequence', () => {
    // One start somewhere: the hidden positions are one run of span positions, or fewer where it reaches the end.
    const mask = flags(spanMask(30, { startRate: 0.04, span: 5 }, key(11)))
    for (const run of runs(mask)) expect(run.length >= 5 || run.atEnd).toBe(true)
  })

  it('makes geometric runs with the requested rate and mean run length (Zerveas et al.)', () => {
    const length = 100000
    const mask = flags(spanMask(length, { rate: 0.15, meanSpan: 3 }, key(2)))
    const share = mask.filter(Boolean).length / length
    expect(Math.abs(share - 0.15)).toBeLessThan(0.01)
    const lengths = runs(mask).map((r) => r.length)
    const mean = lengths.reduce((a, b) => a + b, 0) / lengths.length
    expect(Math.abs(mean - 3)).toBeLessThan(0.15)
  })

  it('is a function of the key and rejects rates and spans it cannot use', () => {
    const make = (seed: number) => toArray(spanMask(50, { rate: 0.3, meanSpan: 4 }, key(seed)))
    expect(make(3)).toEqual(make(3))
    expect(new Set([0, 1, 2, 3].map((s) => JSON.stringify(make(s)))).size).toBeGreaterThan(1)
    expect(() => spanMask(0, { startRate: 0.1, span: 2 }, key(0))).toThrow(/length/)
    expect(() => spanMask(10, { startRate: 2, span: 2 }, key(0))).toThrow(/startRate/)
    expect(() => spanMask(10, { rate: 0.9, meanSpan: 3 }, key(0))).toThrow(/too short/)
    expect(() => spanMask(10, { rate: 0.5, meanSpan: 0.5 }, key(0))).toThrow(/meanSpan/)
  })
})
