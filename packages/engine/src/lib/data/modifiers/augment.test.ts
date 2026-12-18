import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { add, mul, type Tensor, tensor, toArray, toFlat } from '../../tensor/index.ts'
import { asGenerated } from '../generator.ts'
import { readTable } from '../read-table.ts'
import { builtinModifiers } from '../recipes.ts'
import { xy } from '../tensors.ts'
import { withJitter, withPointAugmentation, withSwapNoise } from './augment.ts'

/** Columns of standard deviations 1 and 50. */
const wide = (n: number) =>
  asGenerated(
    xy(
      mul(normal(key(1), [n, 2]), tensor([1, 50])),
      Array.from({ length: n }, (_, i) => i),
    ),
  )
const csv = 'age,city,flag,y\n30,Cork,true,1\n,Bray,false,2\n52,Cork,true,3\n41,Naas,false,4\n60,Bray,true,5\n'

const sdOf = (v: readonly number[]): number => {
  const mean = v.reduce((a, b) => a + b, 0) / v.length
  return Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1))
}

describe('jitter', () => {
  it('shakes each column by the same share of its own spread', () => {
    const out = withJitter(wide(4000), { scale: 0.2, key: key(2) })
    const noise = toArray(out.truth.latents?.['jitterNoise'] as Tensor) as number[][]
    expect(sdOf(noise.map((r) => r[0] as number))).toBeCloseTo(0.2, 1)
    expect(sdOf(noise.map((r) => r[1] as number)) / 50).toBeCloseTo(0.2, 1)
    const before = toFlat((wide(4000).data as { x: Tensor }).x) as number[]
    const added = toFlat(out.truth.latents?.['jitterNoise'] as Tensor) as number[]
    expect(toFlat(out.data.x)).toEqual(before.map((v, i) => v + (added[i] as number)))
  })

  it('changes only the numbers of a table, and leaves gaps as gaps', () => {
    const table = asGenerated(readTable(csv, { target: 'y' }))
    const out = withJitter(table, { key: key(3) }).data
    const column = (name: string) => out.columns[name] as { values?: Tensor; codes?: Tensor }
    const age = toFlat(column('age').values as Tensor) as number[]
    expect(age[1]).toBeNaN()
    expect(age[0]).not.toBe(30)
    expect(Math.abs((age[0] as number) - 30)).toBeLessThan(10)
    expect(column('city')).toEqual(table.data.columns['city'])
    expect(column('y')).toEqual(table.data.columns['y'])
  })
})

describe('swap noise', () => {
  it('takes each replaced cell from the donor row of the same column, at about the rate asked', () => {
    const data = wide(2000)
    const out = withSwapNoise(data, { rate: 0.3, key: key(4) })
    const x = toFlat((data.data as { x: Tensor }).x) as number[]
    const got = toFlat(out.data.x) as number[]
    const swapped = toFlat(out.truth.latents?.['swapped'] as Tensor) as number[]
    const donors = toFlat(out.truth.latents?.['swapDonors'] as Tensor) as number[]
    expect(got).toEqual(x.map((v, i) => (swapped[i] ? (x[2 * (donors[i] as number) + (i % 2)] as number) : v)))
    expect(swapped.filter(Boolean).length / 4000).toBeCloseTo(0.3, 1)
    expect(toFlat(out.data.y)).toEqual(toFlat((data.data as { y: Tensor }).y))
  })

  it('keeps categories among those of the column and never touches the target', () => {
    const table = asGenerated(readTable(csv, { target: 'y' }))
    const out = withSwapNoise(table, { rate: 1, key: key(5) }).data
    const city = out.columns['city'] as { codes: Tensor; levels: readonly string[] }
    expect((toFlat(city.codes) as number[]).every((c) => c >= 0 && c < city.levels.length)).toBe(true)
    expect(out.columns['y']).toEqual(table.data.columns['y'])
  })

  it('is a recipe modifier beside jitter', () => {
    for (const name of ['jitter', 'swapNoise']) {
      const modifier = builtinModifiers[name]
      expect(modifier?.apply(key(0), wide(10), {}).data).toBeDefined()
    }
    expect(() => withSwapNoise(wide(3), { rate: 2, key: key(0) })).toThrow(/rate/)
    expect(() => withJitter(wide(3), { scale: -1, key: key(0) })).toThrow(/scale/)
  })
})

describe('point clouds', () => {
  const cloud = () =>
    asGenerated(
      xy(
        add(normal(key(6), [200, 3]), tensor([5, -2, 1])),
        Array.from({ length: 200 }, (_, i) => i),
      ),
    )
  const rows = (x: Tensor) => toArray(x) as number[][]
  const distance = (a: number[], b: number[]) => Math.hypot(...a.map((v, i) => v - (b[i] as number)))

  it('turns, scales and shifts the cloud as one body', () => {
    const data = cloud()
    const out = withPointAugmentation(data, { rotation: 180, scale: [0.5, 1.5], shift: 2, key: key(7) })
    const scale = out.truth.latents?.['scale'] as number
    const [a, b] = [rows((data.data as { x: Tensor }).x), rows(out.data.x)]
    for (let i = 1; i < 20; i++)
      expect(distance(b[0] as number[], b[i] as number[])).toBeCloseTo(
        scale * distance(a[0] as number[], a[i] as number[]),
        10,
      )
    // Turning about z leaves the height, up to the scale about the centre and the shift.
    const lift = (i: number) => (b[i]?.[2] as number) - (b[0]?.[2] as number)
    expect(lift(1)).toBeCloseTo(scale * ((a[1]?.[2] as number) - (a[0]?.[2] as number)), 10)
  })

  it('records enough to rebuild every point, and drops points with their targets', () => {
    const data = cloud()
    const out = withPointAugmentation(data, { rotation: 90, jitter: 0.01, dropout: 0.5, key: key(8) })
    const kept = toFlat(out.truth.latents?.['kept'] as Tensor) as number[]
    expect(kept.length).toBeLessThan(200)
    expect(kept.length).toBeGreaterThanOrEqual(100)
    expect(toFlat(out.data.y)).toEqual(kept)
    const noise = rows(out.truth.latents?.['noise'] as Tensor)
    expect(Math.max(...noise.flat().map(Math.abs))).toBeLessThanOrEqual(0.05)
    const x = rows((data.data as { x: Tensor }).x)
    const turn = rows(out.truth.latents?.['rotation'] as Tensor)
    const centre = [0, 1, 2].map((j) => x.reduce((s, r) => s + (r[j] as number), 0) / 200)
    const want = kept.map((i) =>
      centre.map(
        (c, j) =>
          c +
          (turn[j] as number[]).reduce((s, t, k) => s + t * ((x[i]?.[k] as number) - (centre[k] as number)), 0) +
          (noise[i]?.[j] as number),
      ),
    )
    rows(out.data.x).forEach((r, at) => {
      r.forEach((v, j) => {
        expect(v).toBeCloseTo(want[at]?.[j] as number, 10)
      })
    })
  })

  it('refuses points that are not in the plane or space', () => {
    expect(() => withPointAugmentation(asGenerated(xy([[1]], [0])), { key: key(0) })).toThrow(/points/)
    expect(() => withPointAugmentation(cloud(), { scale: [0, 1], key: key(0) })).toThrow(/range/)
  })
})
