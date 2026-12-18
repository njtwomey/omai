/**
 * A histogram read as a probability distribution: constant density inside each bin, in one dimension or two. It answers
 * what every distribution of the library answers, so a histogram can stand wherever a fitted density is wanted, and it
 * keeps its edges and bin masses to be drawn.
 */

import { OmaiError } from '../base/index.ts'
import { type Distribution, type DistributionSpec, defineDistribution, unavailable } from '../dists/index.ts'
import { categorical, foldIn, type Key, uniform } from '../random/index.ts'
import {
  add,
  argmax,
  asTensor,
  clip,
  cumsum,
  div,
  floorDiv,
  greater,
  greaterEqual,
  item,
  less,
  lessEqual,
  log,
  logicalAnd,
  logicalOr,
  min,
  mod,
  mul,
  outer,
  reshape,
  searchsorted,
  slice,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  unstack,
  type Value,
  where,
} from '../tensor/index.ts'
import { type Bins, histogram, histogram2d, histogramBinEdges } from './histograms.ts'

/** The options of {@link histogramDistribution}. */
export interface HistogramDistributionOptions {
  /** A count, a rule or explicit edges (default 10); in two dimensions a count or rule for both, or a pair. */
  readonly bins?: Bins | readonly [Bins, Bins]
  /** The lower and upper ends of the bins, per axis in two dimensions (default the data's own). */
  readonly range?: readonly [number, number] | readonly [readonly [number, number], readonly [number, number]]
  /** A count added to every bin, so that no bin the data missed has probability zero (default 0). */
  readonly pseudocount?: number
}

/** A {@link Distribution} with the bins it is made of. */
export interface HistogramDistribution extends Distribution {
  /** The bin edges, one vector per dimension. */
  readonly edges: readonly Tensor[]
  /** The probability of each bin: `[nx]`, or `[nx, ny]` in two dimensions. */
  readonly mass: Tensor
}

const WHO = 'histogramDistribution'

/**
 * The distribution of a histogram of the data: the density in a bin is its share of the rows over its width (or area),
 * and zero outside the range.
 *
 * @param x - The data `[n]`, or `[n, 2]` for two variables.
 * @param options - `bins`, `range` and `pseudocount`.
 * @returns The distribution, with `edges` and `mass`. One variable has `cdf` and `ppf`; two have density, sampling and
 * moments (the mean and variance of each).
 * @throws OmaiError with code `value` for data with no row in the range or bins of zero width.
 * @index distribution A histogram as a piecewise-constant density, one or two dimensions.
 * @example
 * ```ts
 * import { histogramDistribution } from 'omai-engine/stats'
 * import { item } from 'omai-engine/tensor'
 * const d = histogramDistribution([0, 0.5, 1.5], { bins: [0, 1, 2] })
 * Number(item(d.prob(0.2)).toFixed(4)) // => 0.6667
 * Number(item(d.cdf(1)).toFixed(4)) // => 0.6667
 * ```
 */
export function histogramDistribution(
  x: TensorLike,
  options: HistogramDistributionOptions = {},
): HistogramDistribution {
  const data = asTensor(x) as Tensor
  const two = data.shape.length === 2
  if (data.shape.length > 2 || (two && data.shape[1] !== 2))
    throw new OmaiError('shape', `${WHO}: the data must be [n] or [n, 2]`)
  const pseudocount = options.pseudocount ?? 0
  if (!(pseudocount >= 0)) throw new OmaiError('value', `${WHO}: pseudocount must not be negative`)
  const bins = options.bins ?? 10
  // In two variables an array of two is a choice for each axis.
  const perAxis =
    two && Array.isArray(bins) && bins.length === 2 ? (bins as unknown as readonly [Bins, Bins]) : undefined
  const columns = two ? (unstack(data, 1) as Tensor[]) : [data]
  const edges = columns.map((column, k) => {
    const range = (two ? options.range?.[k] : options.range) as readonly [number, number] | undefined
    const chosen = perAxis === undefined ? (bins as Bins) : (perAxis[k] as Bins)
    return histogramBinEdges(column, { bins: chosen, ...(range === undefined ? {} : { range }) })
  })
  const axes = edges.map((e) => {
    const low = slice(e, [0], [-1]) as Tensor
    const high = slice(e, [1]) as Tensor
    return {
      edges: e,
      width: sub(high, low) as Tensor,
      mid: mul(add(low, high), 0.5) as Tensor,
      first: item(take(e, 0)) as number,
      last: item(take(e, -1)) as number,
      bins: (e.shape[0] as number) - 1,
    }
  })
  if (!axes.every((a) => (item(min(a.width)) as number) > 0))
    throw new OmaiError('value', `${WHO}: every bin needs a positive width`)
  const [one, other] = axes as [(typeof axes)[number], (typeof axes)[number] | undefined]
  const counts =
    other === undefined
      ? histogram(data, { bins: one.edges }).counts
      : histogram2d(columns[0] as Tensor, columns[1] as Tensor, { bins: [one.edges, other.edges] }).counts
  if (!((item(sum(counts)) as number) > 0)) throw new OmaiError('value', `${WHO}: no row falls in the bins`)
  const raised = add(counts, pseudocount) as Tensor
  const mass = div(raised, sum(raised)) as Tensor
  const density = div(mass, other === undefined ? one.width : outer(one.width, other.width)) as Tensor
  const flatMass = reshape(mass, [-1]) as Tensor
  const logDensity = reshape(log(density), [-1]) as Tensor
  const upTo = cumsum(flatMass) as Tensor
  const below = sub(upTo, flatMass) as Tensor
  const columnsOfBins = other?.bins ?? 1

  /** The bin of each value on one axis (clamped to a bin) and whether it lies inside the range. */
  const locate = (axis: (typeof axes)[number], v: Tensor): { readonly bin: Tensor; readonly inside: Value } => ({
    bin: clip(sub(searchsorted(axis.edges, v, 'right'), 1), 0, axis.bins - 1) as Tensor,
    inside: logicalAnd(greaterEqual(v, axis.first), lessEqual(v, axis.last)),
  })
  const cdf = (v: Tensor): Value => {
    const { bin } = locate(one, v)
    const share = div(sub(v, take(one.edges, bin)), take(one.width, bin))
    const within = add(take(below, bin), mul(take(flatMass, bin), share))
    return where(less(v, one.first), 0, where(greater(v, one.last), 1, within))
  }
  // Linear between the cdf at the edges; where empty bins leave the cdf flat, the far end of the flat stretch (as
  // scipy's rv_histogram).
  const quantile = (q: Tensor): Value => {
    const bin = clip(searchsorted(upTo, add(q, 1e-12), 'right'), 0, one.bins - 1) as Tensor
    const m = take(flatMass, bin)
    const share = where(greater(m, 0), div(sub(q, take(below, bin)), m), 0)
    const inside = add(take(one.edges, bin), mul(clip(share, 0, 1), take(one.width, bin)))
    const ends = where(lessEqual(q, 0), one.first, where(greaterEqual(q, 1), one.last, inside))
    return where(logicalOr(less(q, 0), greater(q, 1)), Number.NaN, ends)
  }
  /** A statistic of each variable from its marginal masses: a number for one, a pair for two. */
  const perVariable = (f: (axis: (typeof axes)[number], marginal: Tensor, k: number) => Value): Value => {
    if (other === undefined) return f(one, mass, 0)
    return stack([f(one, sum(mass, 1) as Tensor, 0), f(other, sum(mass, 0) as Tensor, 1)], 0)
  }
  const meanOf = (axis: (typeof axes)[number], marginal: Tensor): Value => sum(mul(marginal, axis.mid))
  const points = (q: Value): Tensor => {
    const t = asTensor(q) as Tensor
    if (two && t.shape[t.shape.length - 1] !== 2) throw new OmaiError('shape', `${WHO}: points must end in 2`)
    return t
  }
  const spec: DistributionSpec = {
    name: 'histogram',
    params: { mass },
    support: { kind: 'real' },
    batchShape: [],
    eventShape: two ? [2] : [],
    logProb: (q) => {
      const t = points(q)
      const [u, v] = (two ? unstack(t, t.shape.length - 1) : [t]) as [Tensor, Tensor | undefined]
      const a = locate(one, u)
      if (other === undefined || v === undefined)
        return where(a.inside, take(logDensity, a.bin), Number.NEGATIVE_INFINITY)
      const b = locate(other, v)
      const at = add(mul(a.bin, columnsOfBins), b.bin)
      return where(logicalAnd(a.inside, b.inside), take(logDensity, at), Number.NEGATIVE_INFINITY)
    },
    cdf: (q) => (two ? unavailable('histogram', 'cdf (one variable only)') : cdf(points(q))),
    ppf: (q) => (two ? unavailable('histogram', 'ppf (one variable only)') : quantile(points(q))),
    sample: (key: Key, shape: readonly number[]) => {
      if (other === undefined) return quantile(uniform(foldIn(key, 0), [...shape]) as Tensor)
      const size = shape.reduce((s, v) => s * v, 1)
      const [u, v] = unstack(uniform(foldIn(key, 0), [size, 2]), 1) as [Tensor, Tensor]
      const at = categorical(foldIn(key, 1), flatMass, [size])
      const r = floorDiv(at, columnsOfBins) as Tensor
      const c = mod(at, columnsOfBins) as Tensor
      const first = add(take(one.edges, r), mul(u, take(one.width, r)))
      const second = add(take(other.edges, c), mul(v, take(other.width, c)))
      return reshape(stack([first, second], 1), [...shape, 2])
    },
    mean: () => perVariable(meanOf),
    // A uniform piece has its own variance, a twelfth of the width squared.
    variance: () =>
      perVariable((axis, marginal) => {
        const second = sum(mul(marginal, add(square(axis.mid), div(square(axis.width), 12))))
        return sub(second, square(meanOf(axis, marginal)))
      }),
    mode: () => {
      const best = argmax(density) as Tensor
      return perVariable((axis, _, k) =>
        take(axis.mid, two ? ((k === 0 ? floorDiv(best, columnsOfBins) : mod(best, columnsOfBins)) as Tensor) : best),
      )
    },
    entropy: () => sub(0, sum(where(greater(flatMass, 0), mul(flatMass, logDensity), 0))),
  }
  return { ...defineDistribution(spec), edges, mass }
}
