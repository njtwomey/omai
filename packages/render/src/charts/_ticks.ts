/**
 * Tick arithmetic shared by the chart builders and the figure spec (internal): ECharts' own rounding of a tick interval
 * and the multiples of a step inside a range, so a spec drawn by any backend puts its ticks where ECharts would.
 */

import type { Range } from '../figure/aspect.ts'

// ECharts' own rounding of a tick interval (numberUtil.nice with round): 1, 2, 3, 5 or 10 times a power of ten.
export function echartsNice(x: number): number {
  if (!(x > 0) || !Number.isFinite(x)) return 1
  const e = Math.floor(Math.log10(x))
  const f = x / 10 ** e
  const n = f < 1.5 ? 1 : f < 2.5 ? 2 : f < 4 ? 3 : f < 7 ? 5 : 10
  return n * 10 ** e
}

// The ticks of a value axis with a given step: the multiples of the step inside the range, not the range's low end plus
// multiples of it (ECharts' reading of `interval`). Undefined when the step would make more ticks than can be drawn.
export function stepTicks(r: Range, step: number): number[] | undefined {
  if (!(step > 0)) return undefined
  const first = Math.ceil(r[0] / step - 1e-9)
  const count = Math.floor(r[1] / step + 1e-9) - first + 1
  if (!(count >= 1 && count <= 1000)) return undefined
  return Array.from({ length: count }, (_, i) => Number(((first + i) * step).toPrecision(12)))
}

// How many ticks a linear axis asks for: about one per 70 px across and 50 px up, more room per tick for bigger type
// (the spacing is for the default 11 px), between 2 and 10.
export function tickCount(pixels: number, dim: 'x' | 'y', fontSize: number): number {
  const room = Math.max(1, fontSize / 11)
  return Math.max(2, Math.min(10, Math.round(pixels / ((dim === 'x' ? 70 : 50) * room))))
}
