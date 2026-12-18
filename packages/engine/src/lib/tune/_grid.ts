/**
 * The candidate points of the Bayesian optimisation loops over a box: a regular grid when one of a reasonable size
 * exists, scrambled Sobol' points when not, and the check of the box itself.
 */

import { OmaiError } from '../base/index.ts'
import { key as makeKey, scrambledSobol } from '../random/index.ts'
import { add, asTensor, linspace, meshgrid, mul, reshape, stack, sub, toArray } from '../tensor/index.ts'

/** A box: the lower and upper bound of every coordinate. */
export interface SearchBox {
  readonly lo: readonly number[]
  readonly hi: readonly number[]
}

/** About how many points the default grid has above two dimensions, and the Sobol' points where no grid fits. */
export const DEFAULT_POINTS = 4096

/** side^d by integer multiplication, or Infinity as soon as it passes `limit`. */
export function gridSize(side: number, d: number, limit: number): number {
  let points = 1
  for (let j = 0; j < d; j++) {
    points *= side
    if (points > limit) return Number.POSITIVE_INFINITY
  }
  return points
}

/**
 * The default points per side: 201 in one dimension, 41 in two, about 4096 points above (at least 3 a side); when that
 * grid has more points than `limit`, the largest side whose grid is within it; undefined when not even 3 a side fit.
 */
export function defaultSide(d: number, limit: number): number | undefined {
  const side = d === 1 ? 201 : d === 2 ? 41 : Math.max(3, Math.floor(DEFAULT_POINTS ** (1 / d)))
  for (let s = side; s >= 3; s--) if (gridSize(s, d, limit) <= limit) return s
  return undefined
}

/** `count` scrambled Sobol' points over the box, from a fixed key: the default candidates where no regular grid fits. */
export function sobolCandidates(box: SearchBox, count: number): number[][] {
  const lo = asTensor(box.lo)
  const width = sub(asTensor(box.hi), lo)
  return toArray(add(lo, mul(scrambledSobol(makeKey(0), count, box.lo.length), width))) as number[][]
}

/** A regular grid over the box with `side` points per coordinate, the first coordinate varying slowest. */
export function regularGrid(box: SearchBox, side: number): number[][] {
  const axes = box.lo.map((lo, j) => linspace(lo, box.hi[j] as number, side))
  const mesh = meshgrid(axes, 'ij').map((g) => reshape(g, [-1]))
  return toArray(stack(mesh, 1)) as number[][]
}

export function checkBox(box: SearchBox, who: string): void {
  if (box.lo.length === 0 || box.lo.length !== box.hi.length)
    throw new OmaiError('shape', `${who}: lo and hi need one bound per coordinate`)
  for (const [j, lo] of box.lo.entries()) {
    const hi = box.hi[j] as number
    if (!(Number.isFinite(lo) && Number.isFinite(hi) && hi > lo))
      throw new OmaiError('value', `${who}: coordinate ${j} needs finite lo < hi`)
  }
}
