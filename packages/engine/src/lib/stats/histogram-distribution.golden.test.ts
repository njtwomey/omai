import { learnGolden, num } from '../../testing/learn.ts'
import { type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { histogramDistribution } from './histogram-distribution.ts'

learnGolden('a histogram as a distribution against scipy and numpy', 'stats/histogram_distribution', {
  one: ([x, at, q], p) => {
    const d = histogramDistribution(x as TensorLike, { bins: num(p, 'bins') })
    return {
      pdf: Array.from(toFlat(d.prob(at as TensorLike))),
      cdf: Array.from(toFlat(d.cdf(at as TensorLike))),
      ppf: Array.from(toFlat(d.ppf(q as TensorLike))),
      moments: [d.mean(), d.variance(), d.entropy()].map((v) => toFlat(v)[0] as number),
    }
  },
  two: ([x], p) => {
    const d = histogramDistribution(x as TensorLike, { bins: num(p, 'bins') })
    const [ex, ey] = d.edges.map((e) => toArray(e) as number[]) as [number[], number[]]
    const mass = toArray(d.mass) as number[][]
    return {
      density: mass.map((row, i) =>
        row.map(
          (m, j) => m / (((ex[i + 1] as number) - (ex[i] as number)) * ((ey[j + 1] as number) - (ey[j] as number))),
        ),
      ),
    }
  },
})
