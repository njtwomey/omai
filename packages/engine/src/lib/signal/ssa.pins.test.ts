// Singular spectrum analysis pinned bit for bit: the diagonal averaging of each component read the left vectors with a stride, kept a
// running sum and a count for every sample and counted the cells of each anti-diagonal again for every component; it now adds each
// anti-diagonal in a register, in the same order, and divides by the one count of the anti-diagonal. Each pin is a hash of the
// components and singular values (the sign of a zero and the non-finite numbers kept) for one signal and window.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin } from '../../testing/pins.ts'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { ssa } from './index.ts'

const PINS: Record<string, string> = {
  'noise/default': '1c0e42c8ec3eb316',
  'noise/2': '234b509e09353268',
  'noise/3': 'e5166825fbcb0935',
  'noise/40': '39c712b93484c551',
  'noise/119': 'ff0cea08823adc3e',
  'trend/default': '1c9f4bdc7e3f31fa',
  'trend/2': 'e7c709433f9f53ff',
  'trend/3': '7de9ff1ce15b8572',
  'trend/40': '2a69c2fa0ea598f6',
  'trend/119': 'ad1c0bf44ce35efa',
  'flat/default': '6f7d033c67e95608',
  'flat/2': '4291f2f4aceffd3c',
  'flat/3': 'dbb21c1b7a9334d7',
  'flat/40': '9f3a3e9b3123b9a3',
  'flat/119': '9230c7d93f6754bf',
  'grid/default': '296d6d3e7454612e',
  'grid/2': '32af201a8022dbcc',
  'grid/3': '00608074096840de',
  'grid/40': '6eb5bdb814b2b2e4',
  'grid/119': 'e915630728b7cd77',
  'short/default': '920358435199f6e7',
  'short/2': 'e1003b882df6954c',
  'short/3': '9ab7334569f9f839',
  'short/3': '9ab7334569f9f839',
  'short/8': 'f97d536db5b0c693',
  'ramp/default': 'abba861627ef621a',
  'ramp/2': '3a5b46629102d15e',
  'ramp/3': 'abba861627ef621a',
  'ramp/2': '3a5b46629102d15e',
  'ramp/5': '171f40e74a301f5d',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

const NOISE = Array.from(toFlat(normal(key(41), [120])))
const TREND = NOISE.map((v, i) => 0.05 * i + Math.sin(i / 4) + 0.2 * v)
const FLAT = NOISE.map(() => 3)
const GRID = NOISE.map((v) => Math.round(2 * v) / 2)

describe('ssa, bit for bit', () => {
  for (const [name, x] of Object.entries({
    noise: NOISE,
    trend: TREND,
    flat: FLAT,
    grid: GRID,
    short: NOISE.slice(0, 9),
    ramp: [1, 2, 3, 4, 5, 6],
  })) {
    it(`${name}: several windows`, () => {
      const n = x.length
      for (const window of [undefined, 2, 3, Math.floor(n / 3), n - 1].filter(
        (w) => w === undefined || (w >= 2 && w <= n - 1),
      )) {
        const r = ssa(x, window)
        pin(`${name}/${window ?? 'default'}`, bitsPin([r.components, r.singularValues]))
      }
    })
  }

  it('the components sum to the signal, and a window outside 2 .. n - 1 is refused', () => {
    const r = ssa(TREND, 30)
    const [rows, n] = r.components.shape as [number, number]
    const all = toFlat(r.components)
    for (let t = 0; t < n; t += 17) {
      let s = 0
      for (let c = 0; c < rows; c++) s += all[c * n + t] as number
      expect(s).toBeCloseTo(TREND[t] as number, 9)
    }
    expect(() => ssa(TREND, 1)).toThrow(/window/)
    expect(() => ssa(TREND, TREND.length)).toThrow(/window/)
  })
})
