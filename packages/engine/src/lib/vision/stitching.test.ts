import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { add, stack, type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { encodeState, observedRun, runAlgorithm } from '../trace/index.ts'
import { reconstructFromPatches2d } from './patches.ts'
import {
  cutTiles,
  stitchAlgorithm,
  stitchChannels,
  stitchTiles,
  type TileBlend,
  tileCoverage,
  tileWindow,
} from './stitching.ts'

const BLENDS: readonly TileBlend[] = ['linear', 'hann', 'mean']
const flat = (x: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(x) as ArrayLike<number>)
const largestGap = (a: readonly number[], b: readonly number[]): number =>
  a.reduce((worst, v, i) => Math.max(worst, Math.abs(v - (b[i] as number))), 0)

describe('cutting and stitching tiles', () => {
  it.each([
    { shape: [37, 53], size: [16, 16], overlap: [4, 6] },
    { shape: [20, 9], size: [8, 12], overlap: [0, 0] },
    { shape: [24, 24, 3], size: [10, 10], overlap: [3, 3] },
    { shape: [5, 7], size: [8, 8], overlap: [2, 2] },
    { shape: [16, 16], size: [16, 16], overlap: [8, 8] },
  ])('gives back $shape from tiles of $size overlapping $overlap with every window', ({ shape, size, overlap }) => {
    const image = uniform(key(1), shape)
    const cut = cutTiles(image, { size: size as [number, number], overlap: overlap as [number, number] })
    for (const blend of BLENDS) {
      const back = stitchTiles(cut.tiles, cut.offsets, cut.size, { blend })
      expect(back.shape).toEqual(shape)
      expect(largestGap(flat(back), flat(image))).toBeLessThan(1e-12)
    }
  })

  it('ends the last tile of a row at the edge and leaves no pixel out', () => {
    const cut = cutTiles(uniform(key(2), [10, 25]), { size: [10, 10], overlap: [0, 2] })
    expect(cut.offsets.map((o) => o[1])).toEqual([0, 8, 15])
    expect(cut.tiles.shape).toEqual([3, 10, 10])
  })

  it('keeps the stride with edge pad, pads past the edge and stitches the picture back', () => {
    const image = uniform(key(3), [10, 25])
    const cut = cutTiles(image, { size: [10, 10], overlap: [0, 2], edge: 'pad', fill: -1 })
    // starts every 8 pixels: 0, 8, 16 (16 + 10 passes 25 by one column, which is the fill)
    expect(cut.offsets.map((o) => o[1])).toEqual([0, 8, 16])
    const last = (toArray(cut.tiles) as number[][][])[2] ?? []
    expect(last.every((row) => row[9] === -1)).toBe(true)
    const back = stitchTiles(cut.tiles, cut.offsets, cut.size, { blend: 'mean' })
    expect(largestGap(flat(back), flat(image))).toBeLessThan(1e-12)
    expect(() => cutTiles(image, { size: 4, edge: 'wrap' as never })).toThrow(/edge/)
  })

  it('counts the tiles over each pixel', () => {
    const shifted = cutTiles(uniform(key(4), [1, 25]), { size: [1, 10], overlap: [0, 2] })
    // tiles at 0, 8 and 15: columns 8 and 9 are in two, 15 to 17 in two
    const count = flat(tileCoverage(shifted))
    expect(count.map((v, i) => (v === 2 ? i : -1)).filter((i) => i >= 0)).toEqual([8, 9, 15, 16, 17])
    expect(count.every((v) => v === 1 || v === 2)).toBe(true)
    const padded = cutTiles(uniform(key(4), [1, 25]), { size: [1, 10], overlap: [0, 2], edge: 'pad' })
    expect(flat(tileCoverage(padded)).filter((v) => v === 2)).toHaveLength(4)
  })

  it('averages as the mean of all patches does when the tiles advance by one pixel', () => {
    // Tiles that disagree: every window of the picture, each with its own noise.
    const cut = cutTiles(uniform(key(3), [9, 11]), { size: [4, 4], overlap: [3, 3] })
    const noisy = add(cut.tiles, uniform(key(4), cut.tiles.shape))
    const ours = stitchTiles(noisy, cut.offsets, cut.size, { blend: 'mean' })
    const theirs = reconstructFromPatches2d(noisy, [9, 11])
    expect(largestGap(flat(ours), flat(theirs))).toBeLessThan(1e-12)
  })

  it('fades across an overlap where the tiles disagree, leaving a smaller step than a plain mean', () => {
    // A result of 0 on the left tile and 1 on the right one, sharing 8 columns.
    const tiles = stack(
      [tensor([Array.from({ length: 16 }, () => 0)]), tensor([Array.from({ length: 16 }, () => 1)])],
      0,
    )
    const offsets: [number, number][] = [
      [0, 0],
      [0, 8],
    ]
    const step = (blend: TileBlend): number => {
      const row = flat(stitchTiles(tiles, offsets, [1, 24], { blend }))
      return Math.max(...row.slice(1).map((v, i) => v - (row[i] as number)))
    }
    expect(step('linear')).toBeCloseTo(1 / 9, 12)
    expect(step('hann')).toBeLessThan(0.2)
    expect(step('mean')).toBeCloseTo(0.5, 12)
  })

  it('records each tile as it is added, with the weights and the picture so far', () => {
    const cut = cutTiles(uniform(key(5), [12, 20]), { size: [8, 8], overlap: [4, 2] })
    const algorithm = stitchAlgorithm(cut)
    const n = cut.offsets.length
    const run = observedRun(algorithm, stitchChannels, 'all', { maxSteps: n + 1 })
    const seen = run.observed
    expect(toArray(seen['stitch/tile'].values)).toEqual(Array.from({ length: n }, (_, i) => i))
    expect(seen['stitch/offset'].values.map((offset) => toArray(offset))).toEqual(cut.offsets.map((o) => [...o]))
    const weights = seen['stitch/weight'].values
    const pictures = seen['stitch/image'].values
    expect(weights).toHaveLength(n)
    expect(pictures.at(-1)?.shape).toEqual([12, 20, 1])
    const covered = (k: number): number => flat(weights[k] as Tensor).filter((v) => v > 0).length
    expect(covered(0)).toBe(64)
    expect(covered(n - 1)).toBe(240)
    expect(flat(pictures.at(-1) as Tensor)).toEqual(flat(stitchTiles(cut.tiles, cut.offsets, cut.size)))
    expect(algorithm.reason?.(run.state, {} as never, run.status)).toBe(`all ${n} tiles were added`)
  })

  it('goes on from a serialised state', () => {
    const cut = cutTiles(uniform(key(6), [10, 18]), { size: [8, 8], overlap: [2, 2] })
    const algorithm = stitchAlgorithm(cut)
    const whole = runAlgorithm(algorithm, { maxSteps: 20 })
    const half = runAlgorithm(algorithm, { maxSteps: 2 })
    const rest = runAlgorithm(algorithm, {
      maxSteps: 20,
      start: { step: 2, state: encodeState(algorithm, half.state), serialised: true },
    })
    expect(rest.state.step).toBe(cut.offsets.length)
    expect(toArray(rest.state.total)).toEqual(toArray(whole.state.total))
  })

  it('says which pixels no tile covers', () => {
    const tiles = uniform(key(7), [1, 4, 4])
    const algorithm = stitchAlgorithm({ tiles, offsets: [[0, 0]], size: [4, 6] })
    const run = runAlgorithm(algorithm, { maxSteps: 2 })
    expect(algorithm.reason?.(run.state, {} as never, run.status)).toBe('1 tiles leave 8 pixels uncovered')
    expect(() => stitchTiles(tiles, [[0, 0]], [4, 6])).toThrow(/8 pixels are in no tile/)
  })

  it('rejects what cannot be cut or stitched', () => {
    const image = uniform(key(8), [8, 8])
    expect(() => cutTiles(image, { size: 4, overlap: 4 })).toThrow(/less than the tile/)
    expect(() => cutTiles(image, { size: 0 })).toThrow(/positive whole numbers/)
    expect(() => cutTiles(uniform(key(8), [8]), { size: 4 })).toThrow(/images are/)
    const cut = cutTiles(image, { size: 4 })
    expect(() => stitchTiles(cut.tiles, cut.offsets.slice(1), cut.size)).toThrow(/4 tiles and 3 offsets/)
    expect(() =>
      stitchTiles(
        cut.tiles,
        [
          [0, 0],
          [0, 4],
          [4, 0],
          [8, 4],
        ],
        cut.size,
      ),
    ).toThrow(/outside the picture/)
    expect(() => tileWindow([4, 4], 'cosine' as TileBlend)).toThrow(/no blend/)
  })
})
