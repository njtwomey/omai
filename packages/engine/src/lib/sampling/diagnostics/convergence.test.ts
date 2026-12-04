import { describe, expect, it } from 'vitest'
import { quantileOf } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { ess, mcse, rhat } from './convergence.ts'
import { eti } from './intervals.ts'

const draws = Array.from(toFlat(normal(key(11), [2, 120])))
const chains = [draws.slice(0, 120), draws.slice(120)]

describe('the quantiles the diagnostics read from the draws', () => {
  it('the tail ESS is the smaller ESS of the indicators below the two quantiles, each read as quantile does', () => {
    for (const prob of [0.05, 0.2] as const) {
      const lower = ess(chains, { method: 'quantile', prob })
      const upper = ess(chains, { method: 'quantile', prob: 1 - prob })
      expect(ess(chains, { method: 'tail', prob })).toBe(Math.min(lower, upper))
    }
    // A pair of probabilities gives the ESS at the two quantiles in the order of the pair.
    const pair = ess(chains, { method: 'tail', prob: [0.1, 0.7] })
    expect(pair).toBe(
      Math.min(ess(chains, { method: 'quantile', prob: 0.1 }), ess(chains, { method: 'quantile', prob: 0.7 })),
    )
  })
  it('the local ESS has the indicator between the numpy quantiles', () => {
    const flat = draws.slice(0, 120)
    const lo = quantileOf(flat, 0.2)
    const hi = quantileOf(flat, 0.6)
    const indicator = flat.map((v) => (lo <= v && v <= hi ? 1 : 0))
    expect(ess(flat, { method: 'local', prob: [0.2, 0.6] })).toBe(ess(indicator, { method: 'mean' }))
  })
  it('the equal-tailed interval is the two numpy quantiles', () => {
    const [low, high] = eti(chains, 0.9)
    expect(low).toBe(quantileOf(draws, 0.05))
    expect(high).toBe(quantileOf(draws, 0.95))
  })
})

// The values below were read from the code before the ranks went onto the library's own sort and the rank-normalised split draws
// were shared (comparator sorts of index arrays, median by a full sort): the rewrite changes no bit, ties and zeros included.
const tiedDraws = [
  [0.25, -1.25, -1, 1.75, -0.75, -0.25, -0.25, -0, -0.25, -0.5, -2, 1, -0, 0.25, -0.75, 1.75, -1.75, -1.25, -2, 0.75],
  [-0.25, 1.25, 1.25, 0, 0, 0.75, 2.25, -0.25, 0.5, -0.5, -1.25, 1.25, -0.5, -0.75, 0.75, -0.5, -0.25, 1.5, 0, -1],
  [
    0.75, -0.5, 0.5, 0.5, -1.25, -1.25, -1.75, -1.25, -0.5, 0.5, 0.75, -1, -0.5, 0.5, 0.75, 0.25, 0.25, -0.75, -1.25,
    0.75,
  ],
  [1, 0.5, -1, -0.25, -1.75, 0.75, 1.75, 0.25, 2, 0, -0, 0.75, -0.25, -1.75, -0.25, -0, -0.75, 1.75, -0.25, -1],
]
const plainDraws = [
  [0.5, -0.87, 1.47, -0.49, -3.49, 2.62, -0.22, -1.34, 4.26, 2.8000000000000003, 1.6, 0.77, -2.15, -1.82, -2.24],
  [
    -1.48, 1.02, -3.68, 1.58, 0.77, 2.57, -1.6, 3.16, 1.57, -0.63, -0.6900000000000001, -0.8200000000000001, -5.93,
    -0.73, -4.3500000000000005,
  ],
  [
    -1.27, 1.84, 1.75, 0.14, 2.05, 0.78, -1.61, -0.13, -2.04, 3.0500000000000003, 1.3, 2.95, 0.05, 2.0100000000000002,
    -0.59,
  ],
]

function diagnostics(d: number[][]): Record<string, number> {
  const r: [string, number][] = []
  for (const method of ['rank', 'split', 'folded', 'zScale', 'identity'] as const) {
    r.push([`rhat_${method}`, rhat(d, { method })])
  }
  for (const method of ['bulk', 'tail', 'mean', 'sd', 'median', 'mad', 'folded', 'zScale', 'identity'] as const) {
    r.push([`ess_${method}`, ess(d, { method, prob: 0.1 })])
  }
  r.push(['ess_quantile', ess(d, { method: 'quantile', prob: 0.3 })])
  r.push(['ess_local', ess(d, { method: 'local', prob: [0.1, 0.8] })])
  for (const method of ['mean', 'sd', 'median'] as const) r.push([`mcse_${method}`, mcse(d, { method })])
  r.push(['mcse_quantile', mcse(d, { method: 'quantile', prob: 0.3 })])
  return Object.fromEntries(r)
}

describe('R-hat, ESS and MCSE of draws with ties keep their values to the last bit', () => {
  it('draws on a grid of 0.25 (many ties)', () => {
    expect(diagnostics(tiedDraws)).toEqual({
      rhat_rank: 1.0109436767769409,
      rhat_split: 1.0047560700509668,
      rhat_folded: 1.0031844200553361,
      rhat_zScale: 1.0109436767769409,
      rhat_identity: 1.0061616483178932,
      ess_bulk: 95.09899325143321,
      ess_tail: 55.65092989985696,
      ess_mean: 99.14826895763926,
      ess_sd: 111.36907011815575,
      ess_median: 92.59609096853885,
      ess_mad: 89.48119942884341,
      ess_folded: 103.0966428589608,
      ess_zScale: 95.09899325143321,
      ess_identity: 84.66742101516719,
      ess_quantile: 99.41535016793131,
      ess_local: 107.19282511210763,
      mcse_mean: 0.09991082607152092,
      mcse_sd: 0.05751449499306976,
      mcse_median: 0.125,
      mcse_quantile: 0.125,
    })
  })
  it('draws without ties', () => {
    expect(diagnostics(plainDraws)).toEqual({
      rhat_rank: 1.0139661361218624,
      rhat_split: 1.018300840271633,
      rhat_folded: 0.9718680218547464,
      rhat_zScale: 1.0139661361218624,
      rhat_identity: 1.0123279993223804,
      ess_bulk: 39.558614130459944,
      ess_tail: 28.013474494706475,
      ess_mean: 39.4993357052996,
      ess_sd: 68.17647019671182,
      ess_median: 50.936580882352935,
      ess_mad: 57.07324568891923,
      ess_folded: 68.17647019671182,
      ess_zScale: 39.558614130459944,
      ess_identity: 29.73161438082935,
      ess_quantile: 67.68191721132895,
      ess_local: 68.17647019671182,
      mcse_mean: 0.3456552540478684,
      mcse_sd: 0.1849096802540019,
      mcse_median: 0.6799999999999999,
      mcse_quantile: 0.39499999999999996,
    })
  })
})
