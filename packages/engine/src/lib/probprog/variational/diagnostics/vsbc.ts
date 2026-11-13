/**
 * Variational simulation-based calibration, after Yao et al. (2018): draw parameters from the prior and data from the model,
 * fit the guide on each simulated data set, and record the posterior probability under the guide of each marginal being below its
 * true value (the rank of the truth among draws of the guide). Averaged over data sets, an unbiased guide gives a symmetric
 * distribution of these probabilities, and a calibrated one a uniform distribution; a skew means a biased marginal, a U shape a
 * guide that is too narrow and a hump one that is too wide. The ranks and their uniformity tests are those of the SBC campaigns
 * of `probprog/validation` (`sbc`); this file adds the symmetry test of Yao et al. and reads the result per marginal.
 */

import { foldIn, type Key, key as makeKey, randint } from '../../../random/index.ts'
import {
  abs,
  add,
  arange,
  div,
  expandDims,
  greater,
  lessEqual,
  max,
  mean,
  reshape,
  sub,
  type Tensor,
  take,
  tensor,
  toFlat,
  where,
} from '../../../tensor/index.ts'
import type { Posterior } from '../../posterior.ts'
import { type SbcQuantity, type SbcResult, type SbcSimulation, sbc } from '../../validation/sbc.ts'

/** Options of {@link variationalSbc}. */
export interface VariationalSbcOptions<D> {
  /** Draw the parameters from the prior and the data from the model: the truth is by coordinate name (`site`, or `site[j]` for a vector). */
  readonly simulate: (key: Key) => SbcSimulation<D>
  /** Fit the guide to a simulated data set and return its posterior (a variational one, with a sampler). */
  readonly fit: (data: D, key: Key) => Posterior
  /** The number of simulated data sets (at least 10; the fits dominate the cost, so keep it small). */
  readonly replications: number
  /** The number of draws L of the guide each rank is taken among (default 99; ranks are in 0..L). */
  readonly numDraws?: number
  readonly key: Key
  /** The level of the tests together, Bonferroni-adjusted over the coordinates (default 0.01). */
  readonly alpha?: number
  /** Simulations of the null distribution of the ECDF statistic and of the symmetry statistic (default 500). */
  readonly nullSimulations?: number
}

/** How a marginal's rank distribution reads: `calibrated`, `biased` (asymmetric), `too narrow` (U-shaped) or `too wide` (hump). */
export type VsbcVerdict = 'calibrated' | 'biased' | 'too narrow' | 'too wide'

/** What the data-averaged calibration says about one marginal of the guide. */
export interface VsbcQuantity {
  /** The coordinate: the site's name for a scalar, `site[j]` otherwise. */
  readonly name: string
  /** The ranks, their histogram and the uniformity tests (chi-square and ECDF), as the SBC campaigns report them. */
  readonly calibration: SbcQuantity
  /** The symmetry test of Yao et al.: the largest difference of the ECDF of the ranks from the ECDF of their mirror image, and its p-value. */
  readonly symmetry: { readonly statistic: number; readonly pValue: number }
  /** The mean of the posterior probabilities of the truth: 0.5 for an unbiased marginal, above it the guide sits too high. */
  readonly meanProbability: number
  readonly verdict: VsbcVerdict
  readonly passes: boolean
}

/** The result of {@link variationalSbc}. */
export interface VariationalSbcResult {
  readonly replications: number
  readonly numDraws: number
  readonly alpha: number
  readonly quantities: readonly VsbcQuantity[]
  /** Every marginal is calibrated and symmetric. */
  readonly passes: boolean
  /** One line: calibrated, or which marginals are biased, too narrow or too wide. */
  readonly verdict: string
  /** The campaign's own result (the uniformity tests on their own). */
  readonly sbc: SbcResult
}

/** The coordinates of a posterior draw `[L, ...shape]` by name (`site`, or `site[j]`), each as `L` numbers. */
function coordinates(draws: Readonly<Record<string, Tensor>>): Record<string, number[]> {
  const out: Record<string, number[]> = {}
  for (const [site, x] of Object.entries(draws)) {
    const n = x.shape[0] ?? 0
    const cols = reshape(x, [n, -1])
    const size = cols.shape[1] ?? 1
    for (const j of toFlat(arange(size))) out[size === 1 ? site : `${site}[${j}]`] = toFlat(take(cols, j, 1))
  }
  return out
}

/** max |F(j) - G(j)| over j in 0..L, with F the ECDF of the ranks and G the ECDF of their mirror image L - r. */
function symmetryStatistic(ranks: Tensor, numDraws: number): number {
  const grid = expandDims(arange(numDraws + 1), 1)
  const below = (r: Tensor): Tensor => mean(where(lessEqual(expandDims(r, 0), grid), 1, 0), 1) as Tensor
  return toFlat(max(abs(sub(below(ranks), below(sub(numDraws, ranks) as Tensor)))))[0] ?? Number.NaN
}

/**
 * The p-value of the symmetry statistic by a randomisation test: under a rank distribution symmetric about L / 2, replacing
 * each rank by its mirror image with probability one half leaves the distribution unchanged, so the statistic of the ranks
 * is compared with its values over random flips (fixed key).
 */
function symmetryPValue(ranks: Tensor, numDraws: number, simulations: number): { statistic: number; pValue: number } {
  const statistic = symmetryStatistic(ranks, numDraws)
  const root = makeKey(20_250_113)
  const n = toFlat(ranks).length
  let atLeast = 0
  for (const s of toFlat(arange(simulations))) {
    const flip = greater(randint(foldIn(root, s), [n], 0, 2), 0)
    const flipped = where(flip, sub(numDraws, ranks), ranks) as Tensor
    if (symmetryStatistic(flipped, numDraws) >= statistic - 1e-12) atLeast += 1
  }
  return { statistic, pValue: (1 + atLeast) / (1 + simulations) }
}

function verdictOf(calibration: SbcQuantity, symmetric: boolean): VsbcVerdict {
  if (calibration.passes && symmetric) return 'calibrated'
  if (!symmetric || calibration.diagnosis.startsWith('truth ranks')) return 'biased'
  return calibration.diagnosis.startsWith('U-shaped') ? 'too narrow' : 'too wide'
}

/**
 * Variational simulation-based calibration (Yao et al. 2018) of a guide: for each of `replications` simulated data sets, fit the
 * guide and rank each coordinate's true value among `numDraws` draws of the fitted guide; then test the ranks of each marginal for
 * uniformity (the chi-square and ECDF tests of `sbc`) and for symmetry about the middle (Yao et al.'s check of an unbiased
 * guide, by a randomisation test). Each fit is a full run of the method, so keep `replications` small (30 to 100); the tests then
 * detect only gross miscalibration, and the result says so in its `replications`.
 *
 * @param options - The simulator (prior and data), the fit (a posterior), the replications, the draws and the key.
 * @returns Per marginal the ranks, the tests, the mean probability and the verdict, and a verdict for the guide.
 * @throws OmaiError with code `value` for fewer than 10 replications, or a posterior that lacks a coordinate the simulator names.
 * @concept variational-inference
 * @reference Y. Yao, A. Vehtari, D. Simpson and A. Gelman, Yes, but did it work? Evaluating variational inference (ICML 2018).
 * @index function Variational SBC: calibration and symmetry of a guide's marginals over simulated data sets.
 * @example
 * ```ts
 * import { variationalSbc } from 'omai-engine/probprog/variational'
 * import { definePosterior } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { foldIn, key, normal as draw } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * // m ~ N(0, 1), y ~ N(m, 1): the posterior is N(y / 2, 1 / 2). A fit that returns exactly that is calibrated.
 * const result = variationalSbc({
 *   key: key(1), replications: 40, numDraws: 19, nullSimulations: 100,
 *   simulate: (k) => { const m = item(draw(foldIn(k, 0), [])); return { data: m + item(draw(foldIn(k, 1), [])), truth: { m } } },
 *   fit: (y) => definePosterior({ form: 'variational', engine: 'exact', sites: ['m'], marginals: { m: normal(y / 2, Math.SQRT1_2) } }),
 * })
 * [result.passes, result.quantities[0]?.verdict] // => [true, 'calibrated']
 * ```
 */
export function variationalSbc<D>(options: VariationalSbcOptions<D>): VariationalSbcResult {
  const numDraws = options.numDraws ?? 99
  const nullSimulations = options.nullSimulations ?? 500
  const campaign = sbc<D>({
    simulate: options.simulate,
    fit: (data, k) => coordinates(options.fit(data, foldIn(k, 0)).sample(foldIn(k, 1), numDraws)),
    replications: options.replications,
    numRanks: numDraws,
    key: options.key,
    nullSimulations,
    ...(options.alpha === undefined ? {} : { alpha: options.alpha }),
  })
  const count = campaign.quantities.length
  const quantities = campaign.quantities.map((calibration): VsbcQuantity => {
    const ranks = tensor([...calibration.ranks])
    const symmetry = symmetryPValue(ranks, numDraws, nullSimulations)
    const symmetric = symmetry.pValue >= campaign.alpha / count
    const verdict = verdictOf(calibration, symmetric)
    return {
      name: calibration.name,
      calibration,
      symmetry,
      meanProbability: toFlat(div(add(mean(ranks), 0.5), numDraws + 1))[0] ?? Number.NaN,
      verdict,
      passes: verdict === 'calibrated',
    }
  })
  const bad = quantities.filter((q) => !q.passes)
  return {
    replications: campaign.replications,
    numDraws,
    alpha: campaign.alpha,
    quantities,
    passes: bad.length === 0,
    verdict:
      bad.length === 0
        ? `The marginals are calibrated and symmetric over ${campaign.replications} simulated data sets.`
        : `Miscalibrated over ${campaign.replications} simulated data sets: ${bad.map((q) => `${q.name} is ${q.verdict}`).join(', ')}.`,
    sbc: campaign,
  }
}
