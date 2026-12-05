/**
 * The workloads of scores and codes: Harrell's concordance index of 8,000 survival times, the silhouette score of 4,000 points and
 * the adaptive range coder over 20,000 symbols of an alphabet of 256.
 */
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'measures'

export const measureWorkloads: readonly Workload[] = [
  {
    id: 'measures/concordance-8000',
    group: g,
    title: 'concordanceIndex of 8,000 survival times with censoring and a noisy risk score',
    setup: async (use) => {
      const { concordanceIndex } = await use('survival')
      const { add, cast, greater, log, neg } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const time = neg(log(uniform(key(1), [8000], { low: 0.001, high: 1 })))
      const event = cast(greater(uniform(key(2), [8000]), 0.3), 'float64')
      const score = add(neg(time), normal(key(3), [8000], { scale: 0.5 }))
      return () => concordanceIndex(time, event, score)
    },
  },
  {
    id: 'measures/silhouette-4000',
    group: g,
    title: 'silhouetteScore of 4,000 points in the plane in 4 groups',
    setup: async (use) => {
      const { silhouetteScore } = await use('metrics')
      const { add, div, floor, mod, mul, stack } = await use('tensor')
      const { key, normal, uniform } = await use('random')
      const labels = floor(mul(uniform(key(1), [4000]), 4))
      const centre = stack([mul(mod(labels, 2), 4), mul(floor(div(labels, 2)), 4)], 1)
      const x = add(normal(key(2), [4000, 2], { scale: 1.2 }), centre)
      return () => silhouetteScore(x, labels).estimate.value
    },
  },
  {
    id: 'measures/range-encode-20000',
    group: g,
    title: 'rangeEncode of 20,000 symbols of an alphabet of 256 with the adaptive model, x 3',
    setup: async (use) => {
      const { rangeEncode } = await use('information')
      const { floor, mul, square, toFlat } = await use('tensor')
      const { key, uniform } = await use('random')
      const symbols = toFlat(floor(mul(square(uniform(key(1), [20000])), 256)))
      return () => repeat(3, () => rangeEncode(symbols, { kind: 'adaptive', alphabetSize: 256 }))
    },
  },
]
